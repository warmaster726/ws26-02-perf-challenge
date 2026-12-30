# warmaster726 — LegacyFlow (CUDA C++ v2)

- **Stack:** `python/3.12-sci` + `cuda/12.4` (nvcc builds `libflow.so` via `build.sh`, linking cuBLAS; `solution.py` loads it with ctypes)
- **Files:** `kernel.cu` (all GPU code), `build.sh`, `solution.py` (ctypes wrapper + NumPy fallback), `modules.txt`
- **Approach (all FP64, no mixed precision):**
  - **Stage 1 — project:** `T = P @ M` with 32x8 tiles, read-only loads, and loop unrolling.
  - **Stage 1 — attention, one block (256 threads) per particle row:** scores `s_j = (T_i · P_j)/sqrt(D)` into shared memory, block max, `exp(s - max)`, block sum, then `U_i = (Σ_j e_j P_j) / l` with threads split over (column d, j-stripe) and combined through shared memory, `energy_i = ||U_i||²` by block reduction. The reciprocal scale is computed once on the host; no N×N matrix is written to global memory for the fused path.
  - **Stage 1 — large-N/high-work path:** FP64 cuBLAS DGEMMs compute projection, scores, and weighted sums using a cached global N×N score/weight buffer; custom kernels perform row softmax and final energy reduction. It is selected for `N > 4096` or substantial `N*D` workloads with `D >= 32`, avoiding shared-memory overflow and the NumPy fallback for larger particle counts.
  - **Stage 2 — scatter:** scalar double `atomicAdd` for small cases; for larger grids, equal cell indices are aggregated within each warp before one atomic per distinct cell, retaining a scalar fallback for very large flat grids.
  - **Stage 3 — stencil:** one kernel per step with 32x8 tiles, host-precomputed `dt` coefficients, periodic edge tests, and ping-pong between two device buffers.
  - Inputs are copied to the GPU once, outputs copied back once. Device buffers are cached across calls.
- **Limits:** `1 <= D <= 256`, `1 <= N <= 16384`. Small/medium workloads use the fused shared-memory path; `N > 4096` or substantial `N*D` workloads with `D >= 32` use the cached global-score/cuBLAS path. Anything outside these limits, or a machine without a loadable `libflow.so`, uses an identical NumPy path.
- **Set `LF_REQUIRE_GPU=1`** to make the GPU path raise instead of silently falling back (useful when testing).
- **Earlier sandbox checks:** NumPy fallback matched `legacy_sim.py` on `smoke` and `public_small` (max abs error 1.3e-13, max rel error 2.4e-12). A libclang parse check also passed, but that was not a substitute for an nvcc build or CUDA execution.
- **Baseline V100 verification before the latest optimization pass (Tesla V100-PCIE-32GB, CUDA 12.4, 2026-12-30):**
  - `build.sh` completed successfully with `nvcc`.
  - `LF_REQUIRE_GPU=1 python3 eval.py --solution submissions/warmaster726/solution.py --suite demo`: `smoke` and `public_small` PASS.
  - The same evaluator with `--suite public --trials 5`: all four public cases PASS.
  - Worst reported max abs error: `1.71e-13`; worst reported max rel error: `3.08e-12`.
  - `public_bench` median wall time: **3.13 ms** over five timed trials (3.09, 3.10, 3.63, 3.13, 3.17 ms).
- **Post-optimization V100 verification (user-reported, `slurm-cn01`, Tesla V100-PCIE-32GB, CUDA 12.4, 2026-12-30):**
  - `build.sh` completed with nvcc 12.4; `LF_REQUIRE_GPU=1` was set for the demo, public, and custom large-`N` tests.
  - Demo: `smoke` PASS (157.66 ms; max abs `7.11e-15`, max rel `1.96e-15`); `public_small` PASS (0.32 ms; max abs `3.91e-14`, max rel `1.47e-13`).
  - Public suite: all four cases PASS.

    | Case | Time (ms) | Max abs | Max rel |
    | --- | ---: | ---: | ---: |
    | `smoke` | 155.34 | 7.11e-15 | 1.96e-15 |
    | `public_small` | 0.33 | 3.91e-14 | 1.47e-13 |
    | `public_medium` | 0.38 | 1.71e-13 | 9.98e-13 |
    | `public_bench` | 4.90 | 1.14e-13 | 4.91e-12 |

  - `public_bench` timed trials: **3.16, 3.12, 3.55, 3.13, 3.16 ms**; median **3.16 ms**. The earlier baseline median was **3.13 ms**, so this run is 0.03 ms slower and does not demonstrate a public latency improvement.
  - Custom large-`N` hotspot test (`N=4097`, `D=32`, `H=W=64`, `steps=2`, all particles at one cell), compared with the NumPy reference: **PASS**; max abs grid error `2.91e-11`, max abs energy error `1.28e-13`.
- **Leaderboard status:** the official hidden large suite has not been run, so no official leaderboard latency is claimed. The public `public_bench` median is not the leaderboard metric: official scoring uses the median of three totals across the attention, diffusion, and hotspot workloads.
- **Notes / AI usage:** AI tools assisted with drafting and optimizing the CUDA kernels. The baseline and post-optimization CUDA paths were built, accuracy-checked, and timed on a V100 based on user-reported runs; official hidden-suite verification remains pending.
