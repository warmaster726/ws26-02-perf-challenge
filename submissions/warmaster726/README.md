# warmaster726 — LegacyFlow

- **Stack:** `pytorch/2.6-cu124`
- **Approach:**
  - **Stage 1 (particle energy):** `((P @ M) @ P.T) / sqrt(D)` as cuBLAS GEMMs on the GPU, row-softmax via `torch.softmax` (internally max-subtracted, so large-magnitude inputs cannot overflow), `U = A @ P`, `energy[i] = ||U[i,:]||^2` via einsum.
  - **Stage 2 (scatter-add):** flattened cell indices accumulated with `index_add_`, so every particle sharing a cell contributes (collision-safe; no dropped duplicates).
  - **Stage 3 (stencil):** double-buffered explicit steps; periodic halo from `F.pad(mode="circular")` applied to a 4D view of the 2D field (circular padding requires at least 3D input), neighbour slices for the 5-point Laplacian, then `next = center + dt * (0.2*lap - 0.1*tanh(center) + 0.05*sin(center))`.
  - Everything is float64 end-to-end. Inputs are copied to the GPU once and outputs copied back once at the end. A NumPy fallback with identical math is included if PyTorch/CUDA is unavailable.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (max abs errors 1.42e-14 / 2.84e-14 / 1.14e-13 / 1.14e-13; max rel errors at most 1.24e-12)
  - `public_bench` MEDIAN wall time (steady-state, 1 warmup + 5 trials): **9.70 ms** (trials: 12.58, 12.79, 9.70, 7.42, 7.40 ms)
- **Notes / AI usage:** AI tools assisted with implementation drafting and debugging; the code was reviewed, tested locally against an independent FP64 reference, and benchmarked by the author on the cluster. Edge cases checked: `steps=0`, duplicate coordinates, 1-row grids, and the all-particles-in-one-cell hack (`[HACK DEFENDED]`, max_abs=1.82e-12, on the GPU build).
