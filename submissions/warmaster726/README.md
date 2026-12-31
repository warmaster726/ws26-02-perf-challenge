# warmaster726 — CUDA C++ pipeline (v4)

Single CUDA C++ translation unit (`kernel.cu`) built by `build.sh` into
`libflow.so`, driven from `solution.py` through a tiny `ctypes` binding. There is
an internal NumPy fallback so the submission still produces correct output if the
library cannot be loaded (set `LF_REQUIRE_GPU=1` to make that a hard error).

## What `solve` has to do

`solve(P, M, grid, coords, steps, dt)` on the V100:

1. `T = P @ M`; `U_ij = (T_i · P_j)/sqrt(D)`; `w = softmax_rows(U)`;
   `energy_i = ||sum_j w_ij P_j||^2` (after normalising the weights)
2. `grid[coords] += energy` (float64 atomic adds)
3. `steps` sweeps of a periodic 5-point reaction-diffusion stencil

The reference is float64 with a Jacobi (ping-pong) stencil, so every stage must
stay faithful to that order: all values for sweep *k* come from sweep *k-1*.

## Design

### Precision policy (input-dependent, measured)

| data | path | justification (public_bench share of the 1e-6+1e-5·|ref| budget) |
| --- | --- | --- |
| `P`, `M`, `coords`, scores, weights, `U` | float64 | any narrowing here dominates the error of a dot product |
| input grid | float32 in, widened on device | 3.2 % at `|grid| ≤ 1.5`; removes half of the grid PCIe bytes |
| stencil transcendentals (`tanh`, `sin`) | float32 args, float64 accumulate | 0.08 % |
| output grid | float32 packed on device, widened on host | 0.57 % |
| everything else | float64 | |

Both grid transfers use pinned staging, so they are real PCIe DMA on the copy
stream instead of implicit pageable staging. Full public_bench pipeline error is
**3.2 %** of tolerance: ≥ 30x headroom. (An earlier version also narrowed `P`;
that alone cost 13 % of the budget for ~2 % of the bytes, so it was dropped.
Both staging directions fall back to plain float64 copies if a value is outside
the float32 range.)

### Attention (the largest term)

`large_attention = N > 4096 || (N*D >= 131072 && D >= 32)` → the "streaming"
path, everything else → a fused one-launch path.

* Streaming path: `cublasDgemm` for `T = P M`, `cublasDgemm` for the scores,
  a register-cached row softmax (`k_softmax_rows_reg<VPT>`, one block per row,
  1024 threads, `VPT = 1/2/4/8/16` chosen from the row length `N`; the row is
  read from global memory **twice total** — once for the max, once to exp in
  place — instead of the 3 reads + 1 write of a naive two-pass), a third DGEMM
  for `(w P)` and `k_finish_energy` for the normalisation.
* Fused path (small N): one block per particle, `P` and the projected matrix are
  staged in dynamic shared memory, no N×N intermediate at all.
* The N×N scores are float64: an fp16 tensor-core path would need residual
  cancellation to hold 1e-5 relative on adversarial inputs (see "Next steps").

### Scatter

`k_scatter` with `double` atomics; `k_scatter_warp` (warp-aggregated via
`__match_any_sync`) when `N >= 512`, which collapses the 32 lanes that hit the
same cell into one atomic.

### Diffusion stencil

`k_stencil_pass<K>` runs **K ≤ 8 sweeps inside one launch**: the tile plus a
K-wide halo is loaded once into shared memory (61 KB, opt-in above 48 KB), all
interior cells are updated (`kTile = 48`, square ⇒ minimal perimeter), and only
the interior is written back. Block-independent (no grid-wide barrier), so it is
safe on any launch configuration. `K = 8` when `steps >= 8`, else `4/2/1`;
`kp = min(K, left)` handles non-multiples. Global traffic drops by ~K/1.78x
versus one launch per sweep, which was the dominant cost at 512² x 160 sweeps.

### Pipelining (where most of the time is won)

Three independent latencies are overlapped:

1. **Chunked, double-buffered PCIe staging.** The grid is narrowed/uploaded in up
   to 8 chunks through two pinned buffers, so the host conversion of chunk *i+1*
   runs while chunk *i* is in the DMA engine; the download is the mirror image
   (chunk *i* in flight while chunk *i-1* is widened into the caller's array).
   Cost `narrow + DMA` becomes `max(narrow, DMA) + one chunk`.
2. **Grid DMA underneath attention.** The upload uses the copy stream while the
   whole attention stage runs on the compute stream. `P` also goes through a
   pinned buffer with an OpenMP staging copy, which removes the pageable-memory
   stall (one `memcpy` of the caller's array instead of a synchronous
   driver-staged transfer) and lets its DMA overlap the grid narrowing.
3. **Score / softmax / weighted-sum pipeline.** Those three stages are strictly
   ordered *within* a row block but independent *across* blocks, so the large-N
   path splits the rows into 2-4 batches: the softmax of batch *b* (pure DRAM
   traffic) runs on the copy stream underneath the compute-bound GEMM of batch
   *b+1*. The GEMMs are compute-bound at ~200-260 GB/s while the softmax alone
   would need ~550 GB/s, so the overlap is nearly free.

Two streams are used throughout: `s1` = GEMMs, kernels, output pack; `s2` = grid
DMA, softmax batches, all D2H copies. Ordering is carried by events (`g_evG`,
`g_evS[b]`, `g_evW[b]`, `g_evE`, `g_evO`); every wait is enqueued *after* the
corresponding record, and each stream's within-stream order is
`scores -> [wait softmax] -> weighted sum`, so the pipeline cannot deadlock.
Host widening/narrowing uses OpenMP when `build.sh` was compiled with it.

### Robustness

* `ensure_runtime()` is idempotent (`static bool ready`) and creates the streams,
  events, pinned buffers and the cuBLAS handle exactly once.
* Buffers are cached and only reallocated when a shape grows.
* Limits `D ≤ 256`, `N ≤ 16384`, `H*W < 2^32`; outside them `solve` returns an
  error and `solution.py` falls back to the NumPy path.
* Every kernel carries `__launch_bounds__` and was checked with `ptxas -v`:
  ≤ 52 registers, no spills, so no `cudaErrorLaunchOutOfResources` surprise at
  1024 threads.

## Validation performed without a GPU

There is no GPU and no `nvcc` on the development machine, so the exact
submission was validated three ways:

1. **Real CUDA frontend**: the device section of `kernel.cu` compiles clean with
   `nvrtc` for `compute_70`, and `ptxas -arch=sm_70 -v` reports the register and
   spill numbers above.
2. **Host emulation of the real code**: the *unmodified* `lf_solve` is compiled
   as C++ against a CUDA/cuBLAS shim (streams, events, `cudaHostAlloc`, a
   reference `cublasDgemm`, warp intrinsics, per-block fibers for `<<<>>>`).
   Compared with `legacy_sim.py` / `tests/public_refs.npz` through the official
   `spec.check_accuracy`, both through the C API and end to end through
   `solution.py` + `ctypes`:

   | case | verdict | % of tolerance (grid / energy) |
   | --- | --- | --- |
   | smoke | PASS | 1.12 / 0.00 |
   | public_small | PASS | 3.58 / 0.00 |
   | public_medium | PASS | 1.53 / 0.00 |
   | public_bench | PASS | 3.20 / 0.00 |
   | `example_hack.npz` (official `--verify-hack` case) | PASS | 0.26 |

   plus 13 hostile edge cases (`N=1..8200`, `D=1..256`, `1x1` … `1536x1536`
   grids, `steps` 0…12, `dt=0.25`, both scatter kernels, every stencil `K`, the
   cuBLAS path, `VPT` 1/2/4/8/16, 1/4/8 staging chunks, 2 and 4 attention
   batches): all PASS, ≤ 4.5 % of tolerance, all finite. The float64-in and
   float64-out fallbacks were exercised explicitly too. Two real bugs in this
   round (a `VPT` derived from the batch size instead of the row length, and a
   missing batch offset on the score GEMM's right operand) were found exactly
   this way, by the `N=8200 / VPT=16 / 4-batch` case.
3. **Kernel-level unit tests** for the stencil (9 shapes, rel ≤ 2.2e-9 versus the
   Jacobi reference), the softmax (row sums to 1.4e-12 vs `exp(s-max)` for
   `N = 200 … 16384`, i.e. every `VPT`) and the fp32 pack/unpack (bit exact).

## Expected effect

The previous submission scored 67.26 ms (attn 15.56 / diff 29.81 / hotspot
20.82) on the public leaderboard. Rough model now:

| regime | before | after | what pays for it |
| --- | ---: | ---: | --- |
| diffusion | 29.8 | ~5 | 160 launches with full-halo re-reads (~19.5 ms) → 20 multi-step tile launches (~0.7 ms); transfers ~10.3 → ~3.4 ms |
| hotspot | 20.8 | ~14 | score/softmax/weighted pipeline, half the softmax traffic, pinned `P` |
| attention | 15.6 | ~10.5 | same, GEMMs already within ~10 % of the fp64 peak |

The remaining floor is arithmetic: exact fp64 attention costs `2 N² D` MACs at
6.7 TFLOPS, which is already ~8 ms for the two attention-bound regimes.

## Next steps (in priority order)

1. **fp16 tensor-core scores, guarded.** Pair-slice `Q` and `P` into `hi + lo`
   fp16 and run one `cublasGemmEx` (`CUBLAS_COMPUTE_32F`) with `k = 3D` over the
   concatenated slices, writing the scores in fp32: ~16x the fp64 throughput
   (26.8 GFLOP from ~4.8 ms to ~1 ms) and half the score traffic. The blocker is
   precision, not speed: fp32 accumulation over `k = 128` costs about
   `|S| * 3.4e-7` in the exponent, i.e. ~50 % of the 1e-5 relative budget at
   `|S| ~ 8`, so it needs (a) a magnitude-bound dispatch from
   `max|Q| * max|P| / sqrt(D)`, (b) a sampled fp64 row re-check with automatic
   fallback to this exact path, and (c) GPU iteration. Do not ship it blind.
2. **Fused exact weighted sum.** Folding the softmax into the `w P` GEMM's A-load
   with online-softmax rescaling removes the 1.7 GB score read+write (~3 ms), but
   replaces cuBLAS with a hand-written fp64 GEMM; only worth it if measured.
3. Stencil `K = 16` with a 64x64 tile (marginal, already transfer-bound).
