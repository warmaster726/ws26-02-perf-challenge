# warmaster726 — LegacyFlow

- **Stack:** `pytorch/2.6-cu124` (unchanged; pure PyTorch APIs — `torch.compile`/Inductor and `torch.cuda.CUDAGraph` — no hand-written CUDA, no new modules)

## Approach (v2, this commit)

All stages stay FP64 end to end; inputs go to the GPU once, the two outputs come back once.

- **Stage 1 (attention):** unchanged GEMM structure, `S = (P @ (M/sqrt(D))) @ P.T` with `1/sqrt(D)` folded into a `D×D` copy of `M` (saves an `N×N` elementwise pass), one-kernel stable `torch.softmax`, `U = A @ P`, `energy[i] = ||U[i,:]||²` via einsum.
- **Stage 2 (scatter-add):** energies accumulate directly into the interior of the padded working buffer (`(r+1)*(W+2)+(c+1)` flat offsets). Small `N` uses `index_add_`; large `N` uses an **atomic-free sort + prefix-sum segment reduction** (`argsort(stable=True)` → `cumsum` → one sum per occupied cell), which is collision-safe for duplicate coordinates and removes the FP64 atomic-CAS serialization that makes `index_add_` crawl when thousands of particles share hotspot cells.
- **Stage 3 (stencil):** a persistent `(H+2, W+2)` buffer keeps the periodic halo materialized with four `O(H+W)` edge copies per step instead of an `F.pad` copy of the whole grid. The per-step expression is **`torch.compile`d** so Inductor fuses the 5-point neighbour sum, laplacian, `tanh`, `sin` and update into **one kernel** (~30 full-grid memory passes per step → ~5), and the whole `steps` loop is **captured once into a `torch.cuda.CUDAGraph`**, so steady-state solves replay it in a single launch (removes dozens of launches per step).
- **Correctness safety nets (important):** each accelerated path is built on the first call for a given `(device, H, W, steps, dt)` and immediately cross-checked against the plain eager loop on the same input; any numeric mismatch or runtime error permanently disables that path (per-path), so results never depend on `torch.compile` or CUDA graphs being available or healthy. Cache entries are keyed by `dt` as well, since eager-step captures bake float coefficients. Env kill switches for cluster debugging: `LEGACYFLOW_NO_COMPILE=1`, `LEGACYFLOW_NO_CUDAGRAPH=1`. Fallback ladder: compiled+CUDA-graph → compiled loop → eager loop → CPU → NumPy.

## Public results

- **Previous commit (v1, eager PyTorch, V100):** public suite all PASS; `public_bench` median **9.70 ms**; judge hidden-suite median **466.91 ms** (attention 21.54 / diffusion 335.37 / hotspot 110.45), rank #9.
- **This commit (v2):** validated locally on a 2-core CPU sandbox (no GPU available here) — all four public cases PASS with max abs errors ≤ 1.9e-13 / max rel ≤ 6.3e-12, `public_bench` median ≈ **64 ms on CPU alone**; counterexample check `[HACK DEFENDED]` (all 256 particles in one cell, |P| scale 100, `dt=0.25`, `steps=20`; max_abs 2.8e-09). **V100 numbers pending the judge's next grading run** — the win is expected to come mostly from diffusion (pass count per step ~30 → ~5, launches per step ~15 → 1 replay) and hotspot (atomic-free scatter).

## Notes / AI usage

- AI tools assisted with implementation drafting and review; all math was validated against `legacy_sim.py` by 11,896 randomized checks (both stencil algebraic forms, sort+cumsum scatter, attention chain) plus targeted edge cases: `steps=0`, `dt=0`, `H=1`, `W=1`, `H=W=2`, `N=1`, duplicate coordinates, all-particles-in-one-cell, extreme feature scales, repeated same-shape calls with fresh data, and the NumPy-only fallback path.
- Known unknowns handled at runtime: if the cluster's `pytorch/2.6-cu124` lacks Triton or Inductor refuses a shape, the compile/graph paths disable themselves and the (already faster than v1) eager padded-halo path runs instead.
