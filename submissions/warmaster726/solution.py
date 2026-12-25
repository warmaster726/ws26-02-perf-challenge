"""
GPU-Python (PyTorch CUDA) solution for Operation LegacyFlow.

Design rules for the timed path:
  * One device only: copy inputs to the GPU once, keep every intermediate
    there, copy the two outputs back once at the end. No host<->device
    round-trips between stages (eval.py times transfers + sync too).
  * float64 everywhere: V100 FP64 cuBLAS is fast and this keeps us ~1000x
    inside the rtol=1e-5 tolerance. No mixed precision in v1.
  * Stage 1: cuBLAS GEMMs + fused stable softmax (torch.softmax subtracts
    the row max internally).
  * Stage 2: index_add_ (scatter-add). Every particle in a shared cell is
    accumulated; this is the collision-safe primitive (index_put_ with
    accumulate=False would drop duplicates -- the classic bug).
  * Stage 3: double-buffered stencil. F.pad(mode='circular') materialises
    the periodic halo once per step; slices give up/down/left/right.

If PyTorch/CUDA is unavailable (e.g. a CPU-only laptop) the module falls
back to a self-contained NumPy implementation with identical math, so the
file is importable and correct everywhere; on the cluster the submission
uses the pytorch/2.6-cu124 module stack and always takes the CUDA path.
"""

import numpy as np

try:
    import torch
    from torch.nn import functional as _F
except Exception:  # torch missing (plain sci stack / laptop without torch)
    torch = None
    _F = None

if torch is not None and torch.cuda.is_available():
    _DEVICE = torch.device("cuda")
    _BACKEND = "pytorch-cuda"
elif torch is not None:
    _DEVICE = torch.device("cpu")
    _BACKEND = "pytorch-cpu (no CUDA visible)"
else:
    _DEVICE = None
    _BACKEND = "numpy fallback (torch not installed)"


def _solve_numpy(P, M, grid, coords, steps, dt):
    """Self-contained NumPy path (identical math, used when torch is absent)."""
    P = np.asarray(P, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    coords = np.asarray(coords, dtype=np.int64)

    N, D = P.shape
    H, W = grid.shape

    S = (P @ M) @ P.T / np.sqrt(float(D))
    S = S - S.max(axis=1, keepdims=True)
    eS = np.exp(S)
    A = eS / eS.sum(axis=1, keepdims=True)
    U = A @ P
    energy = np.sum(U * U, axis=1)

    current = grid.copy()
    idx = coords[:, 0] * W + coords[:, 1]
    current += np.bincount(idx, weights=energy, minlength=H * W).reshape(H, W)

    cur = current
    for _ in range(int(steps)):
        lap = (np.roll(cur, 1, axis=0) + np.roll(cur, -1, axis=0)
               + np.roll(cur, 1, axis=1) + np.roll(cur, -1, axis=1)
               - 4.0 * cur)
        rhs = 0.2 * lap - 0.1 * np.tanh(cur) + 0.05 * np.sin(cur)
        cur = cur + float(dt) * rhs

    return cur, energy


def _solve_torch(P, M, grid, coords, steps, dt):
    dev = _DEVICE
    steps_i = int(steps)
    dt_f = float(dt)

    with torch.no_grad():
        # ---- copy inputs to device ONCE ----
        Pt = torch.as_tensor(np.ascontiguousarray(P, dtype=np.float64),
                             dtype=torch.float64, device=dev)
        Mt = torch.as_tensor(np.ascontiguousarray(M, dtype=np.float64),
                             dtype=torch.float64, device=dev)
        N, D = Pt.shape
        H, W = grid.shape[0], grid.shape[1]

        # ---- Stage 1: attention energy on GPU ----
        # S[i,j] = sum_{a,b} P[i,a] M[a,b] P[j,b] / sqrt(D) == ((P@M) @ P.T)/sqrt(D)
        S = (Pt @ Mt) @ Pt.T / float(np.sqrt(float(D)))
        A = torch.softmax(S, dim=1)          # internally max-subtracted (stable)
        del S
        U = A @ Pt
        del A
        energy_t = torch.einsum("id,id->i", U, U)   # row-wise squared norm
        del U, Pt, Mt

        # ---- Stage 2: scatter-add every particle's energy ----
        coords_np = np.asarray(coords, dtype=np.int64)
        flat_idx_np = coords_np[:, 0] * np.int64(W) + coords_np[:, 1]
        idx_t = torch.as_tensor(flat_idx_np, dtype=torch.int64, device=dev)

        cur = torch.as_tensor(np.ascontiguousarray(grid, dtype=np.float64),
                              dtype=torch.float64, device=dev)
        if dev.type == "cpu":
            cur = cur.clone()                # never mutate the caller's grid
        flat = cur.view(-1)
        flat.index_add_(0, idx_t, energy_t)  # duplicates accumulate: collision-safe
        del idx_t

        # ---- Stage 3: periodic reaction-diffusion stencil (double-buffered) ----
        for _ in range(steps_i):
            padded = _F.pad(cur[None, None, :, :], (1, 1, 1, 1), mode="circular")[0, 0]
            lap = (padded[:-2, 1:-1] + padded[2:, 1:-1]
                   + padded[1:-1, :-2] + padded[1:-1, 2:]
                   - 4.0 * cur)
            rhs = 0.2 * lap - 0.1 * torch.tanh(cur) + 0.05 * torch.sin(cur)
            cur = cur + dt_f * rhs           # new tensor each step: no in-place mixing

        # ---- copy outputs back ONCE (this is the single sync point) ----
        final_grid = cur.detach().to("cpu").numpy().astype(np.float64, copy=False)
        energy = energy_t.detach().to("cpu").numpy().astype(np.float64, copy=False)

    return final_grid, energy


def solve(P, M, grid, coords, steps, dt):
    """Public entrypoint required by the challenge harness."""
    if torch is None:
        return _solve_numpy(P, M, grid, coords, steps, dt)
    return _solve_torch(P, M, grid, coords, steps, dt)


if __name__ == "__main__":
    print(f"backend: {_BACKEND}")
