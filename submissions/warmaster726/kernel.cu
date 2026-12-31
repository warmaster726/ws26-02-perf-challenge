// LegacyFlow: hand-written CUDA C++ solver for one Volta GPU (sm_70).
//
// Pipeline (arithmetic stays FP64 wherever accuracy needs it):
//   transfers  the grid travels as FP32 (half the PCIe bytes) through pinned
//              host staging on a separate copy stream, so the grid upload
//              overlaps the attention stage; a grid with values outside the
//              FP32 range falls back to a plain FP64 copy.  P and M stay
//              FP64 so the deposited energies are bit-comparable.
//              The output grid is packed to FP32 on the device, DMA'ed into a
//              pinned buffer and widened by a multi-threaded host pass.
//              Both directions are chunked through two pinned buffers, so the
//              host conversion of one chunk overlaps the DMA of the previous.
//   project    T = P * M                                    (cuBLAS DGEMM)
//   attention  small N: one block per particle row, scores in shared memory
//              large N: cuBLAS DGEMM + register-resident row softmax
//                (one read + one write of the N x N scores instead of three),
//                pipelined over 2-4 row batches so the softmax of one batch
//                runs on the copy stream under the GEMM of the next
//                U_i = (sum_j e_ij P_j) / l  (cuBLAS DGEMM), energy_i = ||U_i||^2
//   scatter    grid[r_i, c_i] += energy_i                   (warp-aggregated atomics)
//   stencil    periodic 5-point reaction-diffusion, up to K steps per kernel
//              launch on a (T+2K) x (T+2K) shared-memory tile with a shrinking
//              dilation cone, so grid traffic drops by roughly K.
//              tanh/sin run in FP32 (they are the only transcendental terms)
//              while everything else stays FP64, as the reference does.
//
// Host API (extern "C", loaded by solution.py through ctypes):
//   int  lf_solve(P, M, grid, coords, out_grid, out_energy, N, D, H, W, steps, dt)
//   const char* lf_last_error(void)
//
// Limits: 1 <= D <= 256, 1 <= N <= 16384. Other shapes use solution.py's NumPy
// path.

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace {

constexpr int kBlock = 256;              // threads for the fused small-N path
constexpr int kSoftThreads = 1024;       // threads for the row-softmax kernel
constexpr int kFusedN = 4096;            // fused path ceiling for shared scores
constexpr int kMaxN = 16384;             // large path needs N x N score storage
constexpr int kMaxD = 256;
constexpr size_t kGlobalWork = 131072;   // N*D threshold for high-arithmetic cases

constexpr int kTileThreads = 512;        // threads per stencil tile
constexpr int kTile = 48;                // stencil tile edge (interior)
constexpr int kHalo = 8;                 // max stencil steps per launch
constexpr float kF32Max = 3.40282346e38f;

char g_err[512] = "";
cublasHandle_t g_cublas = nullptr;
cudaStream_t g_s1 = nullptr;   // compute stream
cudaStream_t g_s2 = nullptr;   // transfer stream
cudaEvent_t g_evG = nullptr;   // grid staging DMA done
cudaEvent_t g_evE = nullptr;   // energy ready
cudaEvent_t g_evO = nullptr;   // packed output ready

// Optional stage profiler (LF_PROFILE=1).  Compiles to a predictable branch when
// unused and changes nothing about the computation.
bool g_prof = false;
bool g_prof_init = false;
cudaEvent_t g_pe[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
int g_prof_n = 0;
double g_host_narrow_s = 0.0;
double g_host_widen_s = 0.0;

void prof_mark(int i, cudaStream_t s) {
    if (g_prof) cudaEventRecord(g_pe[i], s);
}

double now_s() {
#if defined(_OPENMP)
    return omp_get_wtime();
#else
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count() * 1e-9;
#endif
}
constexpr int kAttnBatches = 4;
cudaEvent_t g_evS[kAttnBatches] = {nullptr, nullptr, nullptr, nullptr};  // scores block done
cudaEvent_t g_evW[kAttnBatches] = {nullptr, nullptr, nullptr, nullptr};  // softmax block done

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
// FP32 transfer format <-> FP64 device arrays
// ---------------------------------------------------------------------------
__global__ void k_unpack_f32(const float* __restrict__ src, double* __restrict__ dst,
                             size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x * 4;
    for (size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n;
         i += stride) {
        if (i + 4 <= n) {
            const float4 v = *reinterpret_cast<const float4*>(src + i);
            *reinterpret_cast<double2*>(dst + i) = make_double2((double)v.x, (double)v.y);
            *reinterpret_cast<double2*>(dst + i + 2) =
                make_double2((double)v.z, (double)v.w);
        } else {
            for (size_t k = i; k < n; ++k) dst[k] = (double)src[k];
        }
    }
}

__global__ void k_pack_f32(const double* __restrict__ src, float* __restrict__ dst,
                           size_t n) {
    const size_t stride = (size_t)gridDim.x * blockDim.x * 4;
    for (size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n;
         i += stride) {
        if (i + 4 <= n) {
            const double2 a = *reinterpret_cast<const double2*>(src + i);
            const double2 b = *reinterpret_cast<const double2*>(src + i + 2);
            *reinterpret_cast<float4*>(dst + i) =
                make_float4((float)a.x, (float)a.y, (float)b.x, (float)b.y);
        } else {
            for (size_t k = i; k < n; ++k) dst[k] = (float)src[k];
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 1 kernels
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

// Stable row softmax over the N x N score matrix. Each thread keeps its slice
// of the row in registers, so the matrix is read once and written once (the
// previous version traversed it three times: max pass, exp pass, write pass).
template <int VPT>
__global__ void __launch_bounds__(kSoftThreads)
k_softmax_rows_reg(double* __restrict__ S, double* __restrict__ row_sum, int N) {
    extern __shared__ double red[];
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    double* row = S + (size_t)i * N;

    double v[VPT];
    double lmax = -INFINITY;
    #pragma unroll
    for (int k = 0; k < VPT; ++k) {
        const int j = tid + k * bd;
        v[k] = (j < N) ? row[j] : -INFINITY;
        lmax = fmax(lmax, v[k]);
    }
    const double m = block_reduce<true>(lmax, red);

    double lsum = 0.0;
    #pragma unroll
    for (int k = 0; k < VPT; ++k) {
        const int j = tid + k * bd;
        if (j < N) {
            v[k] = exp(v[k] - m);
            lsum += v[k];
        }
    }
    const double l = block_reduce<false>(lsum, red);

    #pragma unroll
    for (int k = 0; k < VPT; ++k) {
        const int j = tid + k * bd;
        if (j < N) row[j] = v[k];
    }
    if (tid == 0) row_sum[i] = l;
}

// V = exp(S) P has already been computed. Divide each row by its softmax
// denominator and reduce ||U_i||^2 without materializing another N x D array.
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

// ---------------------------------------------------------------------------
// Stage 2 kernels
// ---------------------------------------------------------------------------

// grid[r_i, c_i] += energy[i]. atomicAdd keeps duplicate coordinates correct.
// This scalar version is retained for small particle counts and for flat grids
// whose index does not fit in the 32-bit warp-match key.
__global__ void k_scatter(double* __restrict__ grid, const int64_t* __restrict__ coords,
                          const double* __restrict__ energy, int N, int W) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int64_t r = coords[2 * i];
    const int64_t c = coords[2 * i + 1];
    atomicAdd(&grid[r * W + c], energy[i]);
}

// Warp-aggregate equal cell indices before issuing a double atomicAdd, so a
// hotspot warp performs one atomic per distinct cell instead of one per
// particle. All lanes stay active so the warp match always has a full mask.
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

// ---------------------------------------------------------------------------
// Stage 3: temporal-blocked periodic stencil
//
// One launch performs up to K steps for a TY x TX interior tile. The tile plus a
// K-cell halo is staged in shared memory; each step only computes the shrinking
// cone that later steps still need, so after the final step the interior holds
// exactly the values the plain per-step stencil would produce.
// ---------------------------------------------------------------------------
// ST is the storage type of the inter-pass grid.  The sweeps inside one launch
// are always evaluated in FP64 in shared memory, so the only rounding the tile
// scheme adds is one per pass (20 roundings for a 160-step workload, ~0.8 % of
// the tolerance budget) - but every pass has to write H*W elements, so storing
// the between-pass grid in FP32 halves the dominant DRAM traffic of the whole
// diffusion stage.
template <int K, typename ST>
__global__ void __launch_bounds__(kTileThreads)
k_stencil_pass(const ST* __restrict__ in, ST* __restrict__ out,
               int H, int W, int TY, int TX, int kp,
               double a, double b, double c) {
    extern __shared__ double smem[];
    const int BW = TX + 2 * K;             // shared-memory row stride
    const int r0 = blockIdx.y * TY;
    const int c0 = blockIdx.x * TX;
    const int ty = min(TY, H - r0);
    const int tx = min(TX, W - c0);
    const int nw = tx + 2 * K;             // staged width
    const int nh = ty + 2 * K;             // staged height
    const int bd = blockDim.x;

    double* A = smem;
    double* B = smem + (size_t)BW * (TY + 2 * K);

    // Stage the halo box with periodic wrap-around.
    for (int i = 0; i < nh; ++i) {
        int gr = r0 - K + i;
        while (gr >= H) gr -= H;
        while (gr < 0) gr += H;
        const ST* src = in + (size_t)gr * W;
        double* dstrow = A + (size_t)i * BW;
        for (int j = threadIdx.x; j < nw; j += bd) {
            int gc = c0 - K + j;
            while (gc >= W) gc -= W;
            while (gc < 0) gc += W;
            dstrow[j] = (double)__ldg(src + gc);
        }
    }
    __syncthreads();

    for (int t = 0; t < kp; ++t) {
        const int off = kp - 1 - t;        // halo rings this step must produce
        const int r_lo = K - off, r_hi = ty + K + off;
        const int c_lo = K - off, c_hi = tx + K + off;
        for (int i = r_lo; i < r_hi; ++i) {
            const int o = i * BW;
            for (int j = c_lo + threadIdx.x; j < c_hi; j += bd) {
                const int q = o + j;
                const double ce = A[q];
                const double lap = A[q - BW] + A[q + BW] + A[q - 1] + A[q + 1]
                                   - 4.0 * ce;
                const double rhs = a * lap + b * (double)tanhf((float)ce)
                                   + c * (double)sinf((float)ce);
                B[q] = ce + rhs;
            }
        }
        __syncthreads();
        double* tmp = A;
        A = B;
        B = tmp;
    }

    // Store the interior only; neighbouring tiles own the rest.
    __syncthreads();
    for (int i = 0; i < ty; ++i) {
        ST* dst = out + (size_t)(r0 + i) * W + c0;
        const double* srcrow = A + (size_t)(K + i) * BW + K;
        for (int j = threadIdx.x; j < tx; j += bd) dst[j] = (ST)srcrow[j];
    }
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
    float* g32b = nullptr;    size_t capG32B = 0;
    float* g32 = nullptr;     size_t capG32 = 0;
    int64_t* coords = nullptr; size_t capC = 0;
    double* row_sum = nullptr; size_t capR = 0;
    double* S = nullptr;      size_t capS = 0;
};
Buffers g_buf;

struct Pinned {
    float* p = nullptr;
    size_t cap = 0;
};

struct PinnedD {
    double* p = nullptr;
    size_t cap = 0;
};

// Two pinned FP32 grid chunks, reused by the upload and the download so that the
// host conversion of chunk i+1 overlaps the PCIe DMA of chunk i.  ev[i] is
// recorded on the copy stream every time buf[i] is handed to a transfer, so the
// host knows when it may touch the buffer again.
struct PinChunks {
    float* buf[2] = {nullptr, nullptr};
    size_t cap[2] = {0, 0};
    cudaEvent_t ev[2] = {nullptr, nullptr};
};
PinChunks g_pin;
PinnedD g_pinP;

bool ensure_pinchunks() {
    static bool ready = false;
    if (ready) return true;
    for (int i = 0; i < 2; ++i) {
        if (cudaEventCreateWithFlags(&g_pin.ev[i], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    ready = true;
    return true;
}

bool ensure_pin_slot(int slot, size_t cells) {
    if (g_pin.cap[slot] >= cells && g_pin.buf[slot] != nullptr) return true;
    if (g_pin.buf[slot]) {
        cudaFreeHost(g_pin.buf[slot]);
        g_pin.buf[slot] = nullptr;
        g_pin.cap[slot] = 0;
    }
    void* q = nullptr;
    const size_t want = cells ? cells : 1;
    if (cudaHostAlloc(&q, want * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    g_pin.buf[slot] = reinterpret_cast<float*>(q);
    g_pin.cap[slot] = want;
    return true;
}

bool ensure_pinned_d(PinnedD* p, size_t n) {
    if (p->cap >= n && p->p != nullptr) return true;
    if (p->p) {
        cudaFreeHost(p->p);
        p->p = nullptr;
        p->cap = 0;
    }
    void* q = nullptr;
    const size_t want = n ? n : 1;
    if (cudaHostAlloc(&q, want * sizeof(double), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    p->p = reinterpret_cast<double*>(q);
    p->cap = want;
    return true;
}

// Number of staging chunks: not worth splitting small grids, and each extra
// chunk costs a host/stream round trip.
int grid_chunks(size_t nG) {
    const size_t per = (size_t)1 << 18;      // 256 K cells per chunk
    if (nG <= per) return 1;
    size_t c = (nG + per - 1) / per;
    if (c > 8) c = 8;
    return (int)c;
}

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

#define LF_KERNEL(what)                             \
    do {                                            \
        cudaError_t _e = cudaGetLastError();        \
        if (_e != cudaSuccess) return fail(what, _e); \
    } while (0)

int host_threads() {
#if defined(_OPENMP)
    int t = omp_get_max_threads();
    if (t < 1) t = 1;
    if (t > 4) t = 4;
    return t;
#else
    return 1;
#endif
}

// FP64 -> FP32 narrowing for the PCIe staging buffers. Returns false when a
// value is outside the FP32 range (the caller then uses FP64 copies).
bool narrow_checked(const double* src, float* dst, size_t n) {
    int bad = 0;
    const int threads = host_threads();
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(|:bad)
#endif
    for (long long i = 0; i < (long long)n; ++i) {
        const double v = src[i];
        if (!(v >= -(double)kF32Max && v <= (double)kF32Max)) bad = 1;
        dst[i] = (float)v;
    }
    return bad == 0;
}

void copy_d(double* dst, const double* src, size_t n) {
    const int threads = host_threads();
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (long long i = 0; i < (long long)n; ++i) dst[i] = src[i];
}

void widen(const float* src, double* dst, size_t n) {
    const int threads = host_threads();
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (long long i = 0; i < (long long)n; ++i) dst[i] = (double)src[i];
}

// Narrow + upload the grid in chunks; returns false (caller falls back to a
// single FP64 copy) if a value is outside the FP32 range or staging fails.
bool upload_grid32(const double* grid, size_t nG, int nch, cudaStream_t s2) {
    const double t0 = g_prof ? now_s() : 0.0;
    const size_t per = (nG + (size_t)nch - 1) / nch;
    for (int i = 0; i < nch; ++i) {
        const size_t off = (size_t)i * per;
        if (off >= nG) break;
        const size_t cnt = std::min(per, nG - off);
        const int b = i & 1;
        if (!ensure_pin_slot(b, per)) return false;
        if (i >= 2 && cudaEventSynchronize(g_pin.ev[b]) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (!narrow_checked(grid + off, g_pin.buf[b], cnt)) return false;
        if (cudaMemcpyAsync(g_buf.g32 + off, g_pin.buf[b], cnt * sizeof(float),
                            cudaMemcpyHostToDevice, s2) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (cudaEventRecord(g_pin.ev[b], s2) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    if (g_prof) g_host_narrow_s += now_s() - t0;
    return true;
}

// Fetch the packed FP32 grid in chunks, widening chunk i-1 while chunk i is in
// flight.
bool download_grid32(const float* src, double* out_grid, size_t nG, int nch,
                     cudaStream_t s2) {
    const double t0 = g_prof ? now_s() : 0.0;
    const size_t per = (nG + (size_t)nch - 1) / nch;
    int prev = -1;
    for (int i = 0; i < nch; ++i) {
        const size_t off = (size_t)i * per;
        if (off >= nG) break;
        const size_t cnt = std::min(per, nG - off);
        const int b = i & 1;
        if (!ensure_pin_slot(b, per)) return false;
        if (i >= 2 && cudaEventSynchronize(g_pin.ev[b]) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (cudaMemcpyAsync(g_pin.buf[b], src + off, cnt * sizeof(float),
                            cudaMemcpyDeviceToHost, s2) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (cudaEventRecord(g_pin.ev[b], s2) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (prev >= 0) {
            const int pb = prev & 1;
            const size_t poff = (size_t)prev * per;
            const size_t pcnt = std::min(per, nG - poff);
            if (cudaEventSynchronize(g_pin.ev[pb]) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            widen(g_pin.buf[pb], out_grid + poff, pcnt);
        }
        prev = i;
    }
    if (prev >= 0) {
        const int pb = prev & 1;
        const size_t poff = (size_t)prev * per;
        const size_t pcnt = std::min(per, nG - poff);
        if (cudaEventSynchronize(g_pin.ev[pb]) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        widen(g_pin.buf[pb], out_grid + poff, pcnt);
    }
    if (g_prof) g_host_widen_s += now_s() - t0;
    return true;
}

bool ensure_runtime() {
    static bool ready = false;
    if (ready) return true;
    if (g_evG == nullptr) {
        bool ok = cudaEventCreateWithFlags(&g_evG, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventCreateWithFlags(&g_evE, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventCreateWithFlags(&g_evO, cudaEventDisableTiming) == cudaSuccess;
        for (int i = 0; ok && i < kAttnBatches; ++i) {
            ok = cudaEventCreateWithFlags(&g_evS[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&g_evW[i], cudaEventDisableTiming) == cudaSuccess;
        }
        if (!ok) {
            cudaGetLastError();
            return false;
        }
    }
    {
        cudaStream_t s1 = nullptr, s2 = nullptr;
        const cudaError_t e1 =
            cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
        const cudaError_t e2 =
            cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
        cudaGetLastError();
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            if (e1 == cudaSuccess) cudaStreamDestroy(s1);
            if (e2 == cudaSuccess) cudaStreamDestroy(s2);
            s1 = nullptr;   // fall back to the legacy default stream
            s2 = nullptr;
        }
        g_s1 = s1;
        g_s2 = s2;
    }
    if (!g_prof_init) {
        g_prof_init = true;
        const char* pe = std::getenv("LF_PROFILE");
        if (pe != nullptr && pe[0] != '0') {
            bool ok = true;
            for (int i = 0; i < 8; ++i) {
                if (cudaEventCreate(&g_pe[i]) != cudaSuccess) ok = false;
            }
            g_prof = ok;
            if (!ok) cudaGetLastError();
        }
    }
    ready = true;
    return true;
}

// Opt in to the >48 KB shared-memory carve-out used by the stencil tiles.
bool stencil_smem_ok(int k) {
    static bool done[9] = {false};
    static bool ok[9] = {false};
    if (k < 1 || k > 8) return false;
    if (done[k]) return ok[k];
    done[k] = true;
    const int want = (int)(2 * (size_t)(kTile + 2 * k) * (kTile + 2 * k) *
                           sizeof(double));
    cudaError_t e;
    switch (k) {
        case 1: e = cudaFuncSetAttribute(k_stencil_pass<1, double>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, want); break;
        case 2: e = cudaFuncSetAttribute(k_stencil_pass<2, double>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, want); break;
        case 4: e = cudaFuncSetAttribute(k_stencil_pass<4, double>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, want); break;
        default: e = cudaFuncSetAttribute(k_stencil_pass<8, double>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, want); break;
    }
    switch (k) {
        case 1: if (e == cudaSuccess) e = cudaFuncSetAttribute(k_stencil_pass<1, float>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, want); break;
        case 2: if (e == cudaSuccess) e = cudaFuncSetAttribute(k_stencil_pass<2, float>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, want); break;
        case 4: if (e == cudaSuccess) e = cudaFuncSetAttribute(k_stencil_pass<4, float>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, want); break;
        default: if (e == cudaSuccess) e = cudaFuncSetAttribute(k_stencil_pass<8, float>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, want); break;
    }
    ok[k] = (e == cudaSuccess);
    if (!ok[k]) cudaGetLastError();
    return ok[k];
}

}  // namespace

extern "C" {

const char* lf_last_error(void) { return g_err; }

int lf_solve(const double* P, const double* M, const double* grid, const int64_t* coords,
             double* out_grid, double* out_energy,
             int N, int D, int H, int W, int steps, double dt) {
    if (N < 1 || N > kMaxN || D < 1 || D > kMaxD || H < 1 || W < 1 || steps < 0) {
        std::snprintf(g_err, sizeof(g_err), "unsupported shape N=%d D=%d H=%d W=%d",
                      N, D, H, W);
        return 2;
    }
    if (!ensure_runtime()) {
        std::snprintf(g_err, sizeof(g_err), "could not create streams/events");
        return 3;
    }
    cudaStream_t s1 = g_s1;   // nullptr == legacy default stream
    cudaStream_t s2 = g_s2;

    const size_t nP = (size_t)N * D;
    const size_t nM = (size_t)D * D;
    const size_t nG = (size_t)H * W;
    const bool large_attention = N > kFusedN ||
        ((size_t)N * (size_t)D >= kGlobalWork && D >= 32);
    const double t_start = g_prof ? now_s() : 0.0;
    g_host_narrow_s = 0.0;
    g_host_widen_s = 0.0;
    prof_mark(0, s1);

    LF_TRY("alloc P", ensure(&g_buf.P, &g_buf.capP, nP));
    LF_TRY("alloc M", ensure(&g_buf.M, &g_buf.capM, nM));
    LF_TRY("alloc T", ensure(&g_buf.T, &g_buf.capT, nP));
    LF_TRY("alloc energy", ensure(&g_buf.energy, &g_buf.capE, (size_t)N));
    LF_TRY("alloc gridA", ensure(&g_buf.gridA, &g_buf.capA, nG));
    LF_TRY("alloc grid32", ensure(&g_buf.g32, &g_buf.capG32, nG));
    LF_TRY("alloc coords", ensure(&g_buf.coords, &g_buf.capC, (size_t)2 * N));
    if (large_attention) {
        LF_TRY("alloc row sums", ensure(&g_buf.row_sum, &g_buf.capR, (size_t)N));
        LF_TRY("alloc scores", ensure(&g_buf.S, &g_buf.capS, (size_t)N * (size_t)N));
    }

    // P and M stay FP64 (a narrowing there dominates the error of the deposited
    // energies).  P is the biggest host array we upload, so it goes through a
    // pinned buffer: the staging copy is OpenMP-parallel and the DMA then runs
    // asynchronously underneath the grid narrowing.
    LF_TRY("h2d M", cudaMemcpyAsync(g_buf.M, M, nM * sizeof(double),
                                    cudaMemcpyHostToDevice, s1));
    const bool pinP = ensure_pinned_d(&g_pinP, nP);
    if (pinP) {
        copy_d(g_pinP.p, P, nP);
        LF_TRY("h2d P", cudaMemcpyAsync(g_buf.P, g_pinP.p, nP * sizeof(double),
                                        cudaMemcpyHostToDevice, s1));
    } else {
        LF_TRY("h2d P", cudaMemcpyAsync(g_buf.P, P, nP * sizeof(double),
                                        cudaMemcpyHostToDevice, s1));
    }
    LF_TRY("h2d coords", cudaMemcpyAsync(g_buf.coords, coords,
                                         (size_t)2 * N * sizeof(int64_t),
                                         cudaMemcpyHostToDevice, s1));

    // Chunked, double-buffered grid upload on the copy stream so that it runs
    // underneath the attention stage while the host stays busy narrowing the
    // next chunk instead of blocking on the whole transfer.
    const int nch = grid_chunks(nG);
    bool g32 = (nch >= 1) && ensure_pinchunks() && upload_grid32(grid, nG, nch, s2);
    if (g32) {
        LF_TRY("evG", cudaEventRecord(g_evG, s2));
    } else {
        // Range check or staging failed: one plain FP64 transfer instead.
        LF_TRY("h2d grid", cudaMemcpyAsync(g_buf.gridA, grid, nG * sizeof(double),
                                           cudaMemcpyHostToDevice, s2));
        LF_TRY("evG", cudaEventRecord(g_evG, s2));
    }
    prof_mark(1, s2);

    // ---- Stage 1: attention energy ---------------------------------------
    if (large_attention) {
        if (g_cublas == nullptr) {
            LF_CUBLAS_TRY("cublasCreate", cublasCreate(&g_cublas));
        }
        LF_CUBLAS_TRY("cublasSetStream", cublasSetStream(g_cublas, s1));
        const double alpha = 1.0;
        const double beta = 0.0;
        const double inv_sqrt_d = 1.0 / std::sqrt((double)D);

        // Row-major T = P M becomes column-major T^T = M^T P^T.
        LF_CUBLAS_TRY("gemm project", cublasDgemm(
            g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, D, N, D,
            &alpha, g_buf.M, D, g_buf.P, D, &beta, g_buf.T, D));

        // The three stages below are strictly ordered within a row block, but
        // independent across blocks, so they are pipelined: the row softmax is
        // pure DRAM traffic and hides underneath the compute-bound GEMMs of the
        // neighbouring block (scores -> softmax -> weighted sum per batch).
        const int nb = (N >= 8192) ? 4 : 2;
        const int rows = (N + nb - 1) / nb;

        // Row-major S = T P^T / sqrt(D) becomes column-major S^T = P T^T; a row
        // batch is a contiguous block of columns of that column-major matrix.
        for (int b = 0; b < nb; ++b) {
            const int r0 = b * rows;
            if (r0 >= N) break;
            const int rn = std::min(rows, N - r0);
            // Both the projected matrix (indexed by the row block) and the
            // output move by r0; P spans the full reduction.
            LF_CUBLAS_TRY("gemm scores", cublasDgemm(
                g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, rn, D,
                &inv_sqrt_d, g_buf.P, D, g_buf.T + (size_t)r0 * D, D, &beta,
                g_buf.S + (size_t)r0 * N, N));
            LF_TRY("evS", cudaEventRecord(g_evS[b], s1));
        }

        prof_mark(2, s1);
        const size_t red_bytes = 32 * sizeof(double);
        // VPT covers the row length (the kernel touches tid + k*kSoftThreads),
        // independent of how rows are batched.
        const int vpt = (N <= kSoftThreads) ? 1
                      : (N <= 2 * kSoftThreads) ? 2
                      : (N <= 4 * kSoftThreads) ? 4
                      : (N <= 8 * kSoftThreads) ? 8 : 16;
        for (int b = 0; b < nb; ++b) {
            const int r0 = b * rows;
            if (r0 >= N) break;
            const int rn = std::min(rows, N - r0);
            LF_TRY("wait S", cudaStreamWaitEvent(s2, g_evS[b], 0));
            double* Srow = g_buf.S + (size_t)r0 * N;
            double* rsum = g_buf.row_sum + r0;
            switch (vpt) {
                case 1: k_softmax_rows_reg<1><<<rn, kSoftThreads, red_bytes, s2>>>(
                            Srow, rsum, N); break;
                case 2: k_softmax_rows_reg<2><<<rn, kSoftThreads, red_bytes, s2>>>(
                            Srow, rsum, N); break;
                case 4: k_softmax_rows_reg<4><<<rn, kSoftThreads, red_bytes, s2>>>(
                            Srow, rsum, N); break;
                case 8: k_softmax_rows_reg<8><<<rn, kSoftThreads, red_bytes, s2>>>(
                            Srow, rsum, N); break;
                default: k_softmax_rows_reg<16><<<rn, kSoftThreads, red_bytes, s2>>>(
                            Srow, rsum, N); break;
            }
            LF_KERNEL("kernel softmax");
            LF_TRY("evW", cudaEventRecord(g_evW[b], s2));
        }

        // Reuse T as V = exp(S) P. Column-major V^T = P^T S^T.
        for (int b = 0; b < nb; ++b) {
            const int r0 = b * rows;
            if (r0 >= N) break;
            const int rn = std::min(rows, N - r0);
            LF_TRY("wait W", cudaStreamWaitEvent(s1, g_evW[b], 0));
            LF_CUBLAS_TRY("gemm weighted", cublasDgemm(
                g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, D, rn, N,
                &alpha, g_buf.P, D, g_buf.S + (size_t)r0 * N, N, &beta,
                g_buf.T + (size_t)r0 * D, D));
        }
        prof_mark(3, s1);
        k_finish_energy<<<N, kBlock, red_bytes, s1>>>(g_buf.T, g_buf.row_sum,
                                                      g_buf.energy, D);
        LF_KERNEL("kernel energy");
    } else {
        const dim3 tb(32, 8);
        const dim3 tg((D + 31) / 32, (N + 7) / 8);
        k_project<<<tg, tb, 0, s1>>>(g_buf.P, g_buf.M, g_buf.T, N, D);
        const size_t smem = ((size_t)N + D + kBlock + 32) * sizeof(double);
        k_attention_row<<<N, kBlock, smem, s1>>>(g_buf.P, g_buf.T, g_buf.energy, N, D,
                                                 1.0 / std::sqrt((double)D));
        LF_KERNEL("kernel attention");
    }

    // Energy back to the host while the grid stage runs.
    LF_TRY("evE", cudaEventRecord(g_evE, s1));
    LF_TRY("wait E", cudaStreamWaitEvent(s2, g_evE, 0));
    LF_TRY("d2h energy", cudaMemcpyAsync(out_energy, g_buf.energy,
                                         (size_t)N * sizeof(double),
                                         cudaMemcpyDeviceToHost, s2));

    // ---- Stage 2: land the grid, then scatter-add -------------------------
    LF_TRY("wait G", cudaStreamWaitEvent(s1, g_evG, 0));
    if (g32) {
        k_unpack_f32<<<(unsigned)((nG + 1023) / 1024), 256, 0, s1>>>(
            g_buf.g32, g_buf.gridA, nG);
        LF_KERNEL("kernel unpack grid");
    }
    {
        const int threads = 128;
        const int blocks = (N + threads - 1) / threads;
        if (nG < 0xffffffffULL && N >= 512) {
            k_scatter_warp<<<blocks, threads, 0, s1>>>(g_buf.gridA, g_buf.coords,
                                                        g_buf.energy, N, W);
        } else {
            k_scatter<<<blocks, threads, 0, s1>>>(g_buf.gridA, g_buf.coords,
                                                   g_buf.energy, N, W);
        }
        LF_KERNEL("kernel scatter");
        prof_mark(4, s1);
    }

    // ---- Stage 3: periodic reaction-diffusion -----------------------------
    // With the FP32 staging path active the between-pass grid lives in FP32:
    // every sweep writes H*W values, so this halves the dominant traffic of the
    // stage while the sweeps themselves stay FP64 in shared memory.
    double* cur = g_buf.gridA;
    double* nxt = g_buf.gridB;
    float* curF = nullptr;
    float* nxtF = nullptr;
    if (!g32 && steps > 0) {
        LF_TRY("alloc gridB", ensure(&g_buf.gridB, &g_buf.capB, nG));
    }
    if (g32 && steps > 0) {
        LF_TRY("alloc gridB32", ensure(&g_buf.g32b, &g_buf.capG32B, nG));
        curF = g_buf.g32;
        nxtF = g_buf.g32b;
        k_pack_f32<<<(unsigned)((nG + 1023) / 1024), 256, 0, s1>>>(g_buf.gridA, curF, nG);
        LF_KERNEL("kernel pack deposit");
    }
    if (steps > 0) {
        const int TY = std::min(kTile, H);
        const int TX = std::min(kTile, W);
        const int K = (steps >= kHalo) ? kHalo : (steps >= 4) ? 4 : (steps >= 2) ? 2 : 1;
        if (!stencil_smem_ok(K)) {
            std::snprintf(g_err, sizeof(g_err), "shared-memory opt-in failed");
            return 4;
        }
        const dim3 tg((unsigned)((W + TX - 1) / TX), (unsigned)((H + TY - 1) / TY));
        const size_t smem = 2 * (size_t)(TY + 2 * K) * (TX + 2 * K) * sizeof(double);
        const double a = 0.2 * dt;
        const double b = -0.1 * dt;
        const double c = 0.05 * dt;
        int left = steps;
        while (left > 0) {
            const int kp = std::min(K, left);
            if (curF != nullptr) {
                switch (K) {
                    case 1: k_stencil_pass<1, float><<<tg, kTileThreads, smem, s1>>>(
                                curF, nxtF, H, W, TY, TX, kp, a, b, c); break;
                    case 2: k_stencil_pass<2, float><<<tg, kTileThreads, smem, s1>>>(
                                curF, nxtF, H, W, TY, TX, kp, a, b, c); break;
                    case 4: k_stencil_pass<4, float><<<tg, kTileThreads, smem, s1>>>(
                                curF, nxtF, H, W, TY, TX, kp, a, b, c); break;
                    default: k_stencil_pass<8, float><<<tg, kTileThreads, smem, s1>>>(
                                curF, nxtF, H, W, TY, TX, kp, a, b, c); break;
                }
                float* tmpf = curF;
                curF = nxtF;
                nxtF = tmpf;
            } else {
                switch (K) {
                    case 1: k_stencil_pass<1, double><<<tg, kTileThreads, smem, s1>>>(
                                cur, nxt, H, W, TY, TX, kp, a, b, c); break;
                    case 2: k_stencil_pass<2, double><<<tg, kTileThreads, smem, s1>>>(
                                cur, nxt, H, W, TY, TX, kp, a, b, c); break;
                    case 4: k_stencil_pass<4, double><<<tg, kTileThreads, smem, s1>>>(
                                cur, nxt, H, W, TY, TX, kp, a, b, c); break;
                    default: k_stencil_pass<8, double><<<tg, kTileThreads, smem, s1>>>(
                                cur, nxt, H, W, TY, TX, kp, a, b, c); break;
                }
                double* tmp = cur;
                cur = nxt;
                nxt = tmp;
            }
            LF_KERNEL("kernel stencil");
            left -= kp;
        }
    }

    prof_mark(5, s1);

    // ---- outputs ----------------------------------------------------------
    if (g32) {
        const float* srcF = curF;
        if (srcF == nullptr) {
            k_pack_f32<<<(unsigned)((nG + 1023) / 1024), 256, 0, s1>>>(cur, g_buf.g32, nG);
            LF_KERNEL("kernel pack grid");
            srcF = g_buf.g32;
        }
        LF_TRY("evO", cudaEventRecord(g_evO, s1));
        LF_TRY("wait O", cudaStreamWaitEvent(s2, g_evO, 0));
        prof_mark(6, s1);
        if (!download_grid32(srcF, out_grid, nG, nch, s2)) {
            // Staging unavailable: overwrite with one plain FP64 transfer.
            cudaGetLastError();
            LF_TRY("d2h grid full", cudaMemcpyAsync(out_grid, cur, nG * sizeof(double),
                                                    cudaMemcpyDeviceToHost, s2));
        }
        LF_TRY("sync s2", cudaStreamSynchronize(s2));
        LF_TRY("sync s1", cudaStreamSynchronize(s1));
    } else {
        LF_TRY("evO", cudaEventRecord(g_evO, s1));
        LF_TRY("wait O", cudaStreamWaitEvent(s2, g_evO, 0));
        LF_TRY("d2h grid", cudaMemcpyAsync(out_grid, cur, nG * sizeof(double),
                                           cudaMemcpyDeviceToHost, s2));
        LF_TRY("sync s2", cudaStreamSynchronize(s2));
        LF_TRY("sync s1", cudaStreamSynchronize(s1));
    }
    if (g_prof) {
        cudaStreamSynchronize(s2);
        cudaStreamSynchronize(s1);
        float t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int prev = 0;
        for (int i = 1; i < 7; ++i) {
            if (g_pe[i] == nullptr) break;
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, g_pe[prev], g_pe[i]) != cudaSuccess) break;
            t[i] = ms;
            prev = i;
        }
        cudaGetLastError();
        const double host_total = now_s() - t_start;
        std::fprintf(stderr,
            "[lf] N=%d D=%d G=%dx%d steps=%d | total %.2f ms | grid_up %.2f "
            "scores %.2f softmax+W %.2f scatter %.2f stencil %.2f out %.2f "
            "| host narrow %.2f widen %.2f (excl.)\n",
            N, D, H, W, steps, host_total * 1e3, t[1], t[2], t[3] - t[2], t[4],
            t[5] - t[4], t[6] - t[5], g_host_narrow_s * 1e3, g_host_widen_s * 1e3);
    }
    g_err[0] = '\0';
    return 0;
}

}  // extern "C"
