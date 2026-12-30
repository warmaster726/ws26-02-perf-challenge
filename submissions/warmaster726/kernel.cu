// LegacyFlow: hand-written CUDA C++ solver for one Volta GPU (sm_70).
//
// Pipeline (all arithmetic in FP64, same math as legacy_sim.py):
//   project    T = P * M                                     (one thread per output element)
//   attention  small N: one block per particle row, scores in shared memory
//              large N: cuBLAS DGEMM + cached global N×N score/weight matrix
//                block max / exp / block sum                    stable softmax
//                U_i  = (sum_j e_ij P_j) / l                    partitioned over threads
//                energy_i = ||U_i||^2
//   scatter    grid[r_i, c_i] += energy_i                     warp-aggregated atomicAdd for large N
//   stencil    periodic 5-point reaction-diffusion, one kernel per step, ping-pong buffers
//              (host-precomputed dt coefficients and 32x8 tiles)
//
// Host API (extern "C", loaded by solution.py through ctypes):
//   int  lf_solve(P, M, grid, coords, out_grid, out_energy, N, D, H, W, steps, dt)
//   const char* lf_last_error(void)
//
// Limits: 1 <= D <= 256, 1 <= N <= 16384. Small/medium workloads use the fused
// shared-memory path; large-N or high-arithmetic workloads use cached global
// score storage and cuBLAS. Other shapes use solution.py's NumPy fallback.

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int kBlock = 256;      // threads per particle row (multiple of 32, >= D)
constexpr int kFusedN = 4096;    // fused path ceiling for shared-score storage
constexpr int kMaxN = 16384;     // large path uses cached global score storage
constexpr int kMaxD = 256;
constexpr size_t kGlobalWork = 131072;  // N*D threshold for high-arithmetic cases

char g_err[512] = "";
cublasHandle_t g_cublas = nullptr;

// ---------------------------------------------------------------------------
// Device-side helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ double warp_sum(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ double warp_max(double v) {
    for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_down_sync(0xffffffffu, v, o));
    return v;
}

// Block-wide reduction. `red` needs 32 doubles of shared memory. Every thread
// must call it; every thread receives the result.
template <bool kMax>
__device__ double block_reduce(double v, double* red) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    // Barrier: every thread has read the previous result from red[0] before
    // warp 0 overwrites the scratch below.
    __syncthreads();
    v = kMax ? warp_max(v) : warp_sum(v);
    if (lane == 0) red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        double x = (lane < nwarps) ? red[lane] : (kMax ? -INFINITY : 0.0);
        x = kMax ? warp_max(x) : warp_sum(x);
        if (lane == 0) red[0] = x;
    }
    __syncthreads();
    return red[0];
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// T[i, b] = sum_a P[i, a] * M[a, b]
__global__ void k_project(const double* __restrict__ P, const double* __restrict__ M,
                          double* __restrict__ T, int N, int D) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || b >= D) return;
    double acc = 0.0;
    #pragma unroll 4
    for (int a = 0; a < D; ++a) {
        acc += __ldg(P + (size_t)i * D + a) * __ldg(M + (size_t)a * D + b);
    }
    T[(size_t)i * D + b] = acc;
}

// One block per particle i. Writes energy[i] = || softmax_row(S_i) P ||^2.
// Dynamic shared memory layout (doubles):
//   s[N] | t[D] | part[blockDim.x] | red[32]
__global__ void __launch_bounds__(kBlock)
k_attention_row(const double* __restrict__ P, const double* __restrict__ T,
                double* __restrict__ energy, int N, int D, double inv_sqrt_d) {
    extern __shared__ double smem[];
    double* s = smem;                      // scores, then exp(scores - max)
    double* t = s + N;                     // T_i
    double* part = t + D;                  // partial U sums
    double* red = part + blockDim.x;       // reduction scratch

    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;

    for (int d = tid; d < D; d += bd) t[d] = __ldg(T + (size_t)i * D + d);
    __syncthreads();

    // Scores s_j = (T_i . P_j) / sqrt(D) and their row maximum.
    double lmax = -INFINITY;
    for (int j = tid; j < N; j += bd) {
        const double* pj = P + (size_t)j * D;
        double dot = 0.0;
#pragma unroll 4
        for (int d = 0; d < D; ++d) dot += t[d] * __ldg(pj + d);
        const double sc = dot * inv_sqrt_d;
        s[j] = sc;
        lmax = fmax(lmax, sc);
    }
    const double m = block_reduce<true>(lmax, red);

    // e_j = exp(s_j - m) and the row sum l.
    double lsum = 0.0;
    for (int j = tid; j < N; j += bd) {
        const double e = exp(s[j] - m);
        s[j] = e;
        lsum += e;
    }
    const double l = block_reduce<false>(lsum, red);

    // U_d = (sum_j e_j P[j, d]) / l. Thread t handles column d = t % D and
    // the j-stripe g = t / D, then the G partial sums are combined.
    const int G = bd / D;                  // >= 1 because D <= blockDim.x
    const int g = tid / D;
    const int d = tid % D;
    if (tid < G * D) {
        double acc = 0.0;
        #pragma unroll 4
        for (int j = g; j < N; j += G) {
            acc += s[j] * __ldg(P + (size_t)j * D + d);
        }
        part[tid] = acc;
    }
    __syncthreads();

    double u2 = 0.0;
    if (tid < D) {
        double u = 0.0;
        for (int gg = 0; gg < G; ++gg) u += part[gg * D + tid];
        u /= l;
        u2 = u * u;
    }
    const double en = block_reduce<false>(u2, red);
    if (tid == 0) energy[i] = en;
}

// Large-N attention uses a cached global N×N score/weight matrix. The matrix is
// reused for softmax weights, avoiding the shared-memory limit of the fused path.
// row_sum receives the unnormalized softmax denominator for each row.
__global__ void k_softmax_rows(double* __restrict__ S, double* __restrict__ row_sum,
                               int N) {
    extern __shared__ double red[];
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    double* row = S + (size_t)i * N;

    double lmax = -INFINITY;
    for (int j = tid; j < N; j += bd) lmax = fmax(lmax, row[j]);
    const double m = block_reduce<true>(lmax, red);

    double lsum = 0.0;
    for (int j = tid; j < N; j += bd) {
        const double e = exp(row[j] - m);
        row[j] = e;
        lsum += e;
    }
    const double l = block_reduce<false>(lsum, red);
    if (tid == 0) row_sum[i] = l;
}

// V = exp(S) P has already been computed. Divide each row by its softmax
// denominator and reduce ||U_i||² without materializing another N×D array.
__global__ void k_finish_energy(const double* __restrict__ V,
                                const double* __restrict__ row_sum,
                                double* __restrict__ energy, int D) {
    extern __shared__ double red[];
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const double* row = V + (size_t)i * D;
    const double l = row_sum[i];

    double u2 = 0.0;
    for (int d = tid; d < D; d += bd) {
        const double u = row[d] / l;
        u2 += u * u;
    }
    const double en = block_reduce<false>(u2, red);
    if (tid == 0) energy[i] = en;
}

// grid[r_i, c_i] += energy[i]. atomicAdd keeps duplicate coordinates correct.
// This scalar version is retained for grids whose flat indices do not fit in
// the 32-bit warp-match key used by the optimized path below.
__global__ void k_scatter(double* __restrict__ grid, const int64_t* __restrict__ coords,
                          const double* __restrict__ energy, int N, int W) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int64_t r = coords[2 * i];
    const int64_t c = coords[2 * i + 1];
    atomicAdd(&grid[r * W + c], energy[i]);
}

// Warp-aggregate equal cell indices before issuing a double atomicAdd. Singleton
// cells take the original one-atomic path; hotspot warps perform one atomic per
// distinct cell instead of one per particle. All lanes remain active so the
// warp-match and shuffle operations have a full mask, including the last warp.
__global__ void k_scatter_warp(double* __restrict__ grid,
                               const int64_t* __restrict__ coords,
                               const double* __restrict__ energy, int N, int W) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const bool valid = i < N;
    unsigned int cell = 0xffffffffu;
    double e = 0.0;
    if (valid) {
        const int64_t r = coords[2 * i];
        const int64_t c = coords[2 * i + 1];
        cell = (unsigned int)(r * (int64_t)W + c);
        e = energy[i];
    }

    const unsigned int mask = 0xffffffffu;
    const unsigned int peers = __match_any_sync(mask, cell);
    const unsigned int self = 1u << lane;
    const bool singleton = peers == self;
    const unsigned int duplicate_mask = __ballot_sync(mask, !singleton);

    // The ballot is warp-uniform, so either every lane enters this loop or no
    // lane does. Thus mixed singleton/duplicate warps never diverge at a shuffle.
    double sum = e;
    if (duplicate_mask) {
        sum = 0.0;
        #pragma unroll
        for (int src = 0; src < 32; ++src) {
            const double v = __shfl_sync(mask, e, src);
            if (peers & (1u << src)) sum += v;
        }
    }
    const int leader = __ffs(peers) - 1;
    if (valid && (singleton || lane == leader)) {
        atomicAdd(&grid[cell], singleton ? e : sum);
    }
}

// One explicit step with host-precomputed coefficients:
// next = center + a*lap + b*tanh(center) + c*sin(center), periodic 5-point lap.
__global__ void k_stencil(const double* __restrict__ in, double* __restrict__ out,
                          int H, int W, double coef_a, double coef_b, double coef_c) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= H || c >= W) return;
    const int ru = (r == 0) ? H - 1 : r - 1;
    const int rd = (r == H - 1) ? 0 : r + 1;
    const int cl = (c == 0) ? W - 1 : c - 1;
    const int cr = (c == W - 1) ? 0 : c + 1;
    const double center = in[r * W + c];
    const double lap = in[ru * W + c] + in[rd * W + c] + in[r * W + cl] + in[r * W + cr]
                       - 4.0 * center;
    const double rhs = coef_a * lap + coef_b * tanh(center) + coef_c * sin(center);
    out[r * W + c] = center + rhs;
}

// ---------------------------------------------------------------------------
// Device buffers, cached across calls (allocation is not free).
// ---------------------------------------------------------------------------
struct Buffers {
    double* P = nullptr;      size_t capP = 0;
    double* M = nullptr;      size_t capM = 0;
    double* T = nullptr;      size_t capT = 0;
    double* energy = nullptr; size_t capE = 0;
    double* gridA = nullptr;  size_t capA = 0;
    double* gridB = nullptr;  size_t capB = 0;
    int64_t* coords = nullptr; size_t capC = 0;
    double* row_sum = nullptr; size_t capR = 0;
    double* S = nullptr;      size_t capS = 0;
};
Buffers g_buf;

template <typename T>
cudaError_t ensure(T** ptr, size_t* cap, size_t n) {
    if (*cap >= n && *ptr != nullptr) return cudaSuccess;
    if (*ptr) cudaFree(*ptr);
    *ptr = nullptr;
    *cap = 0;
    const size_t want = n ? n : 1;
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(ptr), want * sizeof(T));
    if (e == cudaSuccess) *cap = want;
    return e;
}

int fail(const char* what, cudaError_t e) {
    std::snprintf(g_err, sizeof(g_err), "%s: %s", what, cudaGetErrorString(e));
    return 1;
}

int fail_cublas(const char* what, cublasStatus_t status) {
    std::snprintf(g_err, sizeof(g_err), "%s: cuBLAS status %d", what, (int)status);
    return 1;
}

#define LF_TRY(what, expr)                          \
    do {                                            \
        cudaError_t _e = (expr);                    \
        if (_e != cudaSuccess) return fail(what, _e); \
    } while (0)

#define LF_CUBLAS_TRY(what, expr)                   \
    do {                                            \
        cublasStatus_t _s = (expr);                 \
        if (_s != CUBLAS_STATUS_SUCCESS) return fail_cublas(what, _s); \
    } while (0)

}  // namespace

extern "C" {

const char* lf_last_error(void) { return g_err; }

int lf_solve(const double* P, const double* M, const double* grid, const int64_t* coords,
             double* out_grid, double* out_energy,
             int N, int D, int H, int W, int steps, double dt) {
    if (N < 1 || N > kMaxN || D < 1 || D > kMaxD || H < 1 || W < 1 || steps < 0) {
        std::snprintf(g_err, sizeof(g_err), "unsupported shape N=%d D=%d H=%d W=%d", N, D, H, W);
        return 2;
    }
    const size_t nP = (size_t)N * D;
    const size_t nM = (size_t)D * D;
    const size_t nG = (size_t)H * W;
    const bool large_attention = N > kFusedN ||
        ((size_t)N * (size_t)D >= kGlobalWork && D >= 32);

    LF_TRY("alloc P", ensure(&g_buf.P, &g_buf.capP, nP));
    LF_TRY("alloc M", ensure(&g_buf.M, &g_buf.capM, nM));
    LF_TRY("alloc T", ensure(&g_buf.T, &g_buf.capT, nP));
    LF_TRY("alloc energy", ensure(&g_buf.energy, &g_buf.capE, (size_t)N));
    LF_TRY("alloc gridA", ensure(&g_buf.gridA, &g_buf.capA, nG));
    LF_TRY("alloc gridB", ensure(&g_buf.gridB, &g_buf.capB, nG));
    LF_TRY("alloc coords", ensure(&g_buf.coords, &g_buf.capC, (size_t)2 * N));
    if (large_attention) {
        LF_TRY("alloc row sums", ensure(&g_buf.row_sum, &g_buf.capR, (size_t)N));
        LF_TRY("alloc scores", ensure(&g_buf.S, &g_buf.capS, (size_t)N * (size_t)N));
    }

    // Inputs to device (synchronous copies on the default stream).
    LF_TRY("h2d P", cudaMemcpy(g_buf.P, P, nP * sizeof(double), cudaMemcpyHostToDevice));
    LF_TRY("h2d M", cudaMemcpy(g_buf.M, M, nM * sizeof(double), cudaMemcpyHostToDevice));
    LF_TRY("h2d grid", cudaMemcpy(g_buf.gridA, grid, nG * sizeof(double), cudaMemcpyHostToDevice));
    LF_TRY("h2d coords", cudaMemcpy(g_buf.coords, coords, (size_t)2 * N * sizeof(int64_t),
                                    cudaMemcpyHostToDevice));

    // Stage 1: attention energy.
    if (large_attention) {
        if (g_cublas == nullptr) {
            LF_CUBLAS_TRY("cublasCreate", cublasCreate(&g_cublas));
        }
        // Keep cuBLAS and the custom kernels on the legacy default stream so
        // their execution is ordered with the surrounding CUDA copies/kernels.
        LF_CUBLAS_TRY("cublasSetStream", cublasSetStream(g_cublas, nullptr));
        const double alpha = 1.0;
        const double beta = 0.0;
        const double inv_sqrt_d = 1.0 / std::sqrt((double)D);

        // Row-major T = P M becomes column-major T^T = M^T P^T.
        LF_CUBLAS_TRY("gemm project", cublasDgemm(
            g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, D, N, D,
            &alpha, g_buf.M, D, g_buf.P, D, &beta, g_buf.T, D));

        // Row-major S = T P^T / sqrt(D) becomes column-major S^T = P T^T.
        LF_CUBLAS_TRY("gemm scores", cublasDgemm(
            g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, N, D,
            &inv_sqrt_d, g_buf.P, D, g_buf.T, D, &beta, g_buf.S, N));

        const size_t red_bytes = 32 * sizeof(double);
        k_softmax_rows<<<N, kBlock, red_bytes>>>(g_buf.S, g_buf.row_sum, N);
        LF_TRY("kernel softmax", cudaGetLastError());

        // Reuse T as V = exp(S) P. Column-major V^T = P^T S^T.
        LF_CUBLAS_TRY("gemm weighted", cublasDgemm(
            g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, D, N, N,
            &alpha, g_buf.P, D, g_buf.S, N, &beta, g_buf.T, D));
        k_finish_energy<<<N, kBlock, red_bytes>>>(g_buf.T, g_buf.row_sum,
                                                   g_buf.energy, D);
        LF_TRY("kernel energy", cudaGetLastError());
    } else {
        const dim3 tb(32, 8);
        const dim3 tg((D + 31) / 32, (N + 7) / 8);
        k_project<<<tg, tb>>>(g_buf.P, g_buf.M, g_buf.T, N, D);
        const size_t smem = ((size_t)N + D + kBlock + 32) * sizeof(double);
        k_attention_row<<<N, kBlock, smem>>>(g_buf.P, g_buf.T, g_buf.energy, N, D,
                                             1.0 / std::sqrt((double)D));
        LF_TRY("kernel attention", cudaGetLastError());
    }

    // Stage 2: scatter-add particle energies onto the grid.
    {
        const int threads = 128;
        const int blocks = (N + threads - 1) / threads;
        // Small cases retain the scalar path: less warp overhead and the same
        // particle-order atomic sequence as the baseline implementation.
        if (nG < 0xffffffffULL && N >= 512) {
            k_scatter_warp<<<blocks, threads>>>(g_buf.gridA, g_buf.coords,
                                                g_buf.energy, N, W);
        } else {
            k_scatter<<<blocks, threads>>>(g_buf.gridA, g_buf.coords,
                                           g_buf.energy, N, W);
        }
        LF_TRY("kernel scatter", cudaGetLastError());
    }

    // Stage 3: periodic reaction-diffusion, ping-pong between gridA and gridB.
    double* cur = g_buf.gridA;
    double* nxt = g_buf.gridB;
    {
        const dim3 tb(32, 8);
        const dim3 tg((W + 31) / 32, (H + 7) / 8);
        const double a = 0.2 * dt;
        const double b = -0.1 * dt;
        const double c = 0.05 * dt;
        for (int s = 0; s < steps; ++s) {
            k_stencil<<<tg, tb>>>(cur, nxt, H, W, a, b, c);
            double* tmp = cur;
            cur = nxt;
            nxt = tmp;
        }
        LF_TRY("kernel stencil", cudaGetLastError());
    }

    // Outputs back to host (synchronising copies).
    LF_TRY("d2h grid", cudaMemcpy(out_grid, cur, nG * sizeof(double), cudaMemcpyDeviceToHost));
    LF_TRY("d2h energy", cudaMemcpy(out_energy, g_buf.energy, (size_t)N * sizeof(double),
                                    cudaMemcpyDeviceToHost));
    g_err[0] = '\0';
    return 0;
}

}  // extern "C"
