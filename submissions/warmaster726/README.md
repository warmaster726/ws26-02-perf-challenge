# warmaster726 — CUDA C++ pipeline (v3)

Single CUDA C++ translation unit (`kernel.cu`) built by `build.sh` into
`libflow.so`, driven from `solution.py` through a tiny `ctypes` binding. There is
an internal NumPy fallback so the submission still produces correct output if the
library cannot be loaded (set `LF_REQUIRE_GPU=1` to make that a hard error).

## What `solve` has to do

`solve(P, M, grid, coords, steps, dt)` on the V100:

1. `U = P @ Mᵀ / sqrt(D)`; `A = softmax_rows(U)`; `energy = rowsum((A * P) @ P)`
2. `grid[coords] += energy` (float64 atomic adds)
3. `steps` sweeps of a periodic 5-point reaction-diffusion stencil

Reference is float64 with a Jacobi (ping-pong) stencil, so every stage must stay
faithful to that order: all values for sweep *k* come from sweep *k-1*.

## Design

### Precision policy (input-dependent, measured)

| data | path | justification (public_bench share of the 1e-6+1e-5·|ref| budget) |
| --- | --- | --- |
| `P`, `M`, `coords` | float64 | any narrowing here dominates the error of a dot product (`MᵀP` amplification) |
| input grid | float32 in, widened on device | 3.2 % at `|grid| ≤ 1.5`, and it removes 50 % of the grid PCIe bytes |
| stencil transcendentals (`tanh`, `sin`) | float32 args, float64 accumulate | 0.08 % |
| output grid | float32 packed on device, widened on host | 0.57 % |
| everything else | float64 | |

Both grid transfers use `cudaHostAlloc` pinned staging, so they are real PCIe
DMA on the copy stream instead of implicit pageable staging. Full public_bench
pipeline error is **3.2 %** of tolerance: ≥ 30× headroom. (An earlier version
also narrowed `P`; that alone cost 13 % of the budget for ~2 % of the bytes, so
it was dropped.)

### Attention (the largest term)

`large_attention = N > 4096 || (N*D >= 131072 && D >= 32)` → the "streaming"
path, everything else → a fused one-launch path.

* Streaming path: `cublasDgemm` for `T = P Mᵀ`, `cublasDgemm` for the scores,
  a register-cached row softmax (`k_softmax_rows_reg<VPT>`, one block per row,
  1024 threads, `VPT = 1/2/4/8/16` so `N/VPT ≤ 1024`; the row is read from
  global memory **twice total** — once to find the max, once to exp in place —
  instead of the 3 reads + 1 write of a naive two-pass), a third DGEMM for
  `(A·P)P` and `k_finish_energy` for the normalisation.
* Fused path (small N): one block per particle, `P` and the projected matrix are
  staged in dynamic shared memory, no N×N intermediate at all.
* The N×N scores are float64 (an fp16/bf16 tensor-core path would need
  residual cancellation to hold the 1e-5 relative tolerance — see "Next steps").

### Scatter

`k_scatter` with `double` atomics; `k_scatter_warp` (warp-aggregated via
`__match_any_sync`) when `N >= 512`, which collapses the 32 lanes that hit the
same cell into one atomic.

### Diffusion stencil

`k_stencil_pass<K>` runs **K ≤ 8 sweeps inside one launch**: the tile plus a
K-wide halo is loaded once into shared memory (61 KB, opt-in above 48 KB), all
interior cells are updated (`kTile = 48`, square ⇒ minimal perimeter), and only
the interior is written back. Block-independent (no grid-wide barrier), so it is
safe on any launch configuration. `K = 8` when `steps >= 8`, `4`, `2`, `1`
otherwise; `kp = min(K, left)` handles non-multiples. Global traffic drops by
~K/1.78× versus one launch per sweep, which is the dominant cost at 512²×160
sweeps.

### Streams / overlap

Two streams: dtype/coords copies, GEMMs, kernels and the output pack on `s1`;
grid DMA and the D2H copies on `s2`. The grid upload is narrowed on the CPU
*while* the float64 `P`/`coords` DMA runs on `s1` and the grid DMA runs on `s2`
in parallel with the whole attention stage. All D2H transfers are ordered with
events (`g_evG`, `g_evE`, `g_evO`). Host widening of the output uses OpenMP when
`build.sh` was compiled with it.

### Robustness

* `ensure_runtime()` is idempotent (`static bool ready`) and creates the streams,
  events, pinned buffers and the cuBLAS handle exactly once.
* Buffers are cached and only reallocated when a shape grows.
* Limits `D ≤ 256`, `N ≤ 16384`, `H*W < 2^32`; outside them `solve` returns an
  error and `solution.py` falls back to the NumPy path.
* All 12 kernels carry `__launch_bounds__` and were checked with `ptxas -v`:
  ≤ 52 registers, no spills, so no `cudaErrorLaunchOutOfResources` surprise at
  1024 threads.

## Validation performed without a GPU

There is no GPU and no `nvcc` on the development machine, so the exact
submission was validated three ways:

1. **Real CUDA frontend**: the device section of `kernel.cu` compiles clean with
   `nvrtc` for `compute_70`, and `ptxas -arch=sm_70 -v` reports the register and
   spill numbers above.
2. **Host emulation of the real code**: the *unmodified* `lf_solve` is compiled
   as C++ against a CUDA/cuBLAS shim (streams, events, `cudaMallocAsync`, a
   reference `cublasDgemm`, warp intrinsics, per-block fibers for `<<<>>>`).
   Compared with `legacy_sim.py`/`tests/public_refs.npz` through the official
   `spec.check_accuracy`:

   | case | verdict | % of tolerance (grid / energy) |
   | --- | --- | --- |
   | smoke | PASS | 1.12 / 0.00 |
   | public_small | PASS | 3.58 / 0.00 |
   | public_medium | PASS | 1.53 / 0.00 |
   | public_bench | PASS | 3.20 / 0.00 |

   plus 10 hostile edge cases (`N=1..2049`, `D=1..256`, `1×1` … `1×200` grids,
   `steps` 0…12, `dt=0.25`, both scatter kernels, every stencil `K`, the cuBLAS
   path, `VPT` 1/2/4/8/16): all PASS, ≤ 2.95 % of tolerance, all finite.
   The float64-in and float64-out fallbacks were exercised explicitly too.
3. **Kernel-level unit tests** for the stencil (9 shapes, rel ≤ 2.2e-9 versus the
   Jacobi reference), the softmax (`max|dW| = 2.2e-16`) and the fp32
   pack/unpack (bit exact).

## Expected effect

The previous submission scored 67.26 ms (attn 15.56 / diff 29.81 / hotspot
20.82). The three changes above target exactly those numbers: the diffusion
stencil was doing 160 launches with full halo re-reads (~19.5 of the 29.8 ms),
and both grid transfers went through pageable memory at half rate (the grid
upload overlaps attention now). Rough model after the change: attn ≈ 13.5,
diff ≈ 7.5, hotspot ≈ 9.5 ms.

## Next steps (in priority order)

1. Tensor-core attention with residual cancellation (fp16 `P Mᵀ`, an exact fp64
   row-max, `exp` in fp64, fp16 `A P` plus an exact fp64 low-rank residual):
   the only way to reach the ~3 ms the leaders get on that regime. Must be
   validated on the GPU with the `--verify-hack` counterexamples.
2. Multi-step-per-launch stencil at `K = 16` with a 32×32 tile (marginal).
3. Chunked overlap of the host narrowing with the grid DMA (~0.5 ms).
