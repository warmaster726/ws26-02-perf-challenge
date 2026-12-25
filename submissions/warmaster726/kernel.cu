// LegacyFlow: hand-written CUDA C++ solver for one Volta GPU (sm_70).
//
// Pipeline (all arithmetic in FP64, same math as legacy_sim.py):
//   project    T = P * M                                     (one thread per output element)
//   attention  per particle row i (one block each):
//                s_ij = (T_i . P_j) / sqrt(D)                  stored in shared memory
//                block max / exp / block sum                    stable softmax
//                U_i  = (sum_j e_ij P_j) / l                    partitioned over threads
//                energy_i = ||U_i||^2
//   scatter    grid[r_i, c_i] += energy_i                     atomicAdd (duplicates accumulate)
//   stencil    periodic 5-point reaction-diffusion, one kernel per step, ping-pong buffers
//
// Host API (extern "C", loaded by solution.py through ctypes):
//   int  lf_solve(P, M, grid, coords, out_grid, out_energy, N, D, H, W, steps, dt)
//   const char* lf_last_error(void)
//
// Limits of this version: 1 <= D <= 256, 1 <= N <= MAX_N (scores live in shared memory).
// solution.py falls back to a NumPy path for anything outside these limits.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int kBlock = 256;      // threads per particle row (multiple of 32, >= D)
constexpr int kMaxN = 4096;      // N doubles of shared memory for scores: 32 KiB
constexpr int kMaxD = 256;

char g_err[512] = "";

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
    for (int a = 0; a < D; ++a) acc += P[(size_t)i * D + a] * M[(size_t)a * D + b];
    T[(size_t)i * D + b] = acc;
}

// One block per particle i. Writes energy[i] = || softmax_row(S_i) P ||^2.
// Dynamic shared memory layout (doubles):
//   s[N] | t[D] | part[blockDim.x] | red[32]
__global__ void __launch_bounds__(kBlock)
k_attention_row(const double* __restrict__ P, const double* __restrict__ T,
                double* __restrict__ energy, int N, int D, double sqrt_d) {
    extern __shared__ double smem[];
    double* s = smem;                      // scores, then exp(scores - max)
    double* t = s + N;                     // T_i
    double* part = t + D;                  // partial U sums
    double* red = part + blockDim.x;       // reduction scratch

    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;

    for (int d = tid; d < D; d += bd) t[d] = T[(size_t)i * D + d];
    __syncthreads();

    // Scores s_j = (T_i . P_j) / sqrt(D) and their row maximum.
    double lmax = -INFINITY;
    for (int j = tid; j < N; j += bd) {
        const double* pj = P + (size_t)j * D;
        double dot = 0.0;
        for (int d = 0; d < D; ++d) dot += t[d] * pj[d];
        const double sc = dot / sqrt_d;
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
        for (int j = g; j < N; j += G) acc += s[j] * P[(size_t)j * D + d];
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

// grid[r_i, c_i] += energy[i]. atomicAdd keeps duplicate coordinates correct.
__global__ void k_scatter(double* __restrict__ grid, const int64_t* __restrict__ coords,
                          const double* __restrict__ energy, int N, int W) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int64_t r = coords[2 * i];
    const int64_t c = coords[2 * i + 1];
    atomicAdd(&grid[r * W + c], energy[i]);
}

// One explicit step: next = c + dt * (0.2 lap - 0.1 tanh(c) + 0.05 sin(c)), periodic 5-point lap.
__global__ void k_stencil(const double* __restrict__ in, double* __restrict__ out,
                          int H, int W, double dt) {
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
    const double rhs = 0.2 * lap - 0.1 * tanh(center) + 0.05 * sin(center);
    out[r * W + c] = center + dt * rhs;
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

#define LF_TRY(what, expr)                          \
    do {                                            \
        cudaError_t _e = (expr);                    \
        if (_e != cudaSuccess) return fail(what, _e); \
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

    LF_TRY("alloc P", ensure(&g_buf.P, &g_buf.capP, nP));
    LF_TRY("alloc M", ensure(&g_buf.M, &g_buf.capM, nM));
    LF_TRY("alloc T", ensure(&g_buf.T, &g_buf.capT, nP));
    LF_TRY("alloc energy", ensure(&g_buf.energy, &g_buf.capE, (size_t)N));
    LF_TRY("alloc gridA", ensure(&g_buf.gridA, &g_buf.capA, nG));
    LF_TRY("alloc gridB", ensure(&g_buf.gridB, &g_buf.capB, nG));
    LF_TRY("alloc coords", ensure(&g_buf.coords, &g_buf.capC, (size_t)2 * N));

    // Inputs to device (synchronous copies on the default stream).
    LF_TRY("h2d P", cudaMemcpy(g_buf.P, P, nP * sizeof(double), cudaMemcpyHostToDevice));
    LF_TRY("h2d M", cudaMemcpy(g_buf.M, M, nM * sizeof(double), cudaMemcpyHostToDevice));
    LF_TRY("h2d grid", cudaMemcpy(g_buf.gridA, grid, nG * sizeof(double), cudaMemcpyHostToDevice));
    LF_TRY("h2d coords", cudaMemcpy(g_buf.coords, coords, (size_t)2 * N * sizeof(int64_t),
                                    cudaMemcpyHostToDevice));

    // Stage 1: attention energy.
    {
        const dim3 tb(16, 16);
        const dim3 tg((D + 15) / 16, (N + 15) / 16);
        k_project<<<tg, tb>>>(g_buf.P, g_buf.M, g_buf.T, N, D);
        const size_t smem = ((size_t)N + D + kBlock + 32) * sizeof(double);
        k_attention_row<<<N, kBlock, smem>>>(g_buf.P, g_buf.T, g_buf.energy, N, D,
                                             std::sqrt((double)D));
        LF_TRY("kernel attention", cudaGetLastError());
    }

    // Stage 2: scatter-add particle energies onto the grid.
    {
        const int threads = 128;
        k_scatter<<<(N + threads - 1) / threads, threads>>>(g_buf.gridA, g_buf.coords,
                                                            g_buf.energy, N, W);
        LF_TRY("kernel scatter", cudaGetLastError());
    }

    // Stage 3: periodic reaction-diffusion, ping-pong between gridA and gridB.
    double* cur = g_buf.gridA;
    double* nxt = g_buf.gridB;
    {
        const dim3 tb(16, 16);
        const dim3 tg((W + 15) / 16, (H + 15) / 16);
        for (int s = 0; s < steps; ++s) {
            k_stencil<<<tg, tb>>>(cur, nxt, H, W, dt);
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
