"""LegacyFlow entry point: hand-written CUDA C++ (kernel.cu -> libflow.so via build.sh).

solve() narrows the grid for the PCIe transfer while P/M/coords upload as FP64,
runs attention energy, scatter-add and the temporal-blocked periodic stencil on
the GPU, and widens the packed output on the host.  ctypes loads the shared
library; if it is missing, no GPU is visible, or the shape is outside the kernel
limits, an equivalent NumPy path runs instead (a warning goes to stderr when the
GPU path fails for a reason other than a missing library).
"""

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_LIB_PATH = _HERE / "libflow.so"

_lib = None
_load_error = None
try:
    _lib = ctypes.CDLL(str(_LIB_PATH))
    _lib.lf_solve.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_double]
    _lib.lf_solve.restype = ctypes.c_int
    _lib.lf_last_error.argtypes = []
    _lib.lf_last_error.restype = ctypes.c_char_p
except OSError as exc:  # not built yet, or built for another machine
    _lib = None
    _load_error = str(exc)

_warned = False


def _solve_numpy(P, M, grid, coords, steps, dt):
    """Self-contained NumPy path (same math as legacy_sim.py, vectorised)."""
    P = np.asarray(P, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    coords = np.asarray(coords, dtype=np.int64)
    N, D = P.shape
    H, W = grid.shape

    Q = P @ M
    S = (Q @ P.T) / np.sqrt(float(D))
    S -= S.max(axis=1, keepdims=True)
    weights = np.exp(S)
    row_sum = weights.sum(axis=1, keepdims=True)
    U = (weights @ P) / row_sum
    energy = np.einsum("ij,ij->i", U, U)

    cur = grid.copy()
    flat = cur.reshape(-1)
    np.add.at(flat, coords[:, 0] * W + coords[:, 1], energy)

    step = float(dt)
    for _ in range(int(steps)):
        lap = (np.roll(cur, 1, axis=0) + np.roll(cur, -1, axis=0)
               + np.roll(cur, 1, axis=1) + np.roll(cur, -1, axis=1) - 4.0 * cur)
        rhs = 0.2 * lap - 0.1 * np.tanh(cur) + 0.05 * np.sin(cur)
        cur = cur + step * rhs
    return np.asarray(cur, dtype=np.float64), np.asarray(energy, dtype=np.float64)


def _warn(msg):
    global _warned
    if not _warned:
        _warned = True
        print(f"[solution] {msg}; using NumPy fallback", file=sys.stderr)


def solve(P, M, grid, coords, steps, dt):
    """Public entrypoint required by the challenge harness."""
    P = np.ascontiguousarray(P, dtype=np.float64)
    M = np.ascontiguousarray(M, dtype=np.float64)
    grid = np.ascontiguousarray(grid, dtype=np.float64)
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    N, D = P.shape
    H, W = grid.shape
    steps = int(steps)
    dt = float(dt)

    if _lib is None:
        if os.environ.get("LF_REQUIRE_GPU") == "1":
            raise RuntimeError(f"libflow.so not loadable: {_load_error}")
        _warn(f"libflow.so not loadable ({_load_error})")
        return _solve_numpy(P, M, grid, coords, steps, dt)
    if N == 0:
        return _solve_numpy(P, M, grid, coords, steps, dt)

    out_grid = np.empty((H, W), dtype=np.float64)
    out_energy = np.empty(N, dtype=np.float64)
    rc = _lib.lf_solve(
        P.ctypes.data, M.ctypes.data, grid.ctypes.data, coords.ctypes.data,
        out_grid.ctypes.data, out_energy.ctypes.data,
        N, D, H, W, steps, dt,
    )
    if rc != 0:
        err = (_lib.lf_last_error() or b"").decode(errors="replace")
        if os.environ.get("LF_REQUIRE_GPU") == "1":
            raise RuntimeError(f"CUDA solve failed: {err}")
        _warn(f"CUDA solve failed ({err})")
        return _solve_numpy(P, M, grid, coords, steps, dt)
    return out_grid, out_energy
