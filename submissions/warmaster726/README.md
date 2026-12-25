# warmaster726 — LegacyFlow (CUDA C++ v2)

- **Stack:** `python/3.12-sci` + `cuda/12.4` (nvcc builds `libflow.so` via `build.sh`; `solution.py` loads it with ctypes)
- **Files:** `kernel.cu` (all GPU code), `build.sh`, `solution.py` (ctypes wrapper + NumPy fallback), `modules.txt`
- **Approach (all FP64, no mixed precision):**
  - **Stage 1 — project:** `T = P @ M` as a simple tiled-by-16x16 kernel.
  - **Stage 1 — attention, one block (256 threads) per particle row:** scores `s_j = (T_i · P_j)/sqrt(D)` into shared memory, block max, `exp(s - max)`, block sum, then `U_i = (Σ_j e_j P_j) / l` with threads split over (column d, j-stripe) and combined through shared memory, `energy_i = ||U_i||²` by block reduction. No N×N matrix is ever written to global memory.
  - **Stage 2 — scatter:** `atomicAdd` on double into the grid, so duplicate coordinates accumulate.
  - **Stage 3 — stencil:** one kernel per step, 16x16 blocks, periodic indices computed from the edge tests, `next = c + dt*(0.2*lap - 0.1*tanh(c) + 0.05*sin(c))`, ping-pong between two device buffers.
  - Inputs are copied to the GPU once, outputs copied back once. Device buffers are cached across calls.
- **Limits:** `1 <= D <= 256`, `1 <= N <= 4096` (scores live in shared memory). Anything outside these, or a machine without a loadable `libflow.so`, uses an identical NumPy path.
- **Set `LF_REQUIRE_GPU=1`** to make the GPU path raise instead of silently falling back (useful when testing).
- **Checks so far (no GPU in the author's sandbox):**
  - Layout checker (`.github/check_submission.py`) passes; no PyTorch in this folder; root files untouched.
  - `kernel.cu` parses with zero semantic errors under CUDA mode (libclang, sm_70 target, with stub CUDA builtins). This is **not** a full nvcc compile.
  - NumPy fallback matches `legacy_sim.py` on `smoke` and `public_small` (max abs error 1.3e-13, max rel error 2.4e-12).
  - **Not yet done:** compilation with nvcc, CUDA-path accuracy, and timing. These need a V100 compute node.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):** pending the cluster run.
- **Notes / AI usage:** AI tools assisted with drafting the CUDA kernels. The code must be compiled, verified and timed on the cluster before any performance claim is made.
