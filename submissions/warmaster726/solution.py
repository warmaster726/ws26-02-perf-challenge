"""
PyTorch-CUDA solution v2 for Operation LegacyFlow (warmaster726).

FP64 end to end; inputs are copied to the GPU once and the two outputs come
back once, so the timed path has no host<->device round trips between stages.

Stage 1 - attention energy
    S = (P @ (M/sqrt(D))) @ P.T  as two cuBLAS FP64 GEMMs (1/sqrt(D) is folded
    into a D x D copy of M, saving an N x N elementwise pass), one-kernel
    numerically stable torch.softmax, U = A @ P, energy[i] = ||U[i,:]||^2.

Stage 2 - scatter-add onto the grid
    Energies accumulate directly into the interior of the *padded* working
    buffer (interior cell (r,c) sits at flat offset (r+1)*(W+2)+(c+1)), so no
    separate grid tensor or extra copy exists.  Small N uses index_add_.
    Large N uses an atomic-free sort + prefix-sum segment reduction
    (argsort(stable) -> cumsum -> one sum per occupied cell): collision-safe
    for duplicate coordinates and immune to the FP64 atomic-CAS serialization
    that makes index_add_ crawl when thousands of particles share hotspot
    cells.

Stage 3 - periodic 5-point reaction-diffusion stencil
    A (H+2, W+2) working buffer materializes the periodic halo once per step
    with four O(H+W) edge copies instead of an F.pad copy of the whole grid.
    The per-step expression is compiled with torch.compile (Inductor fuses the
    neighbour sum, laplacian, tanh, sin and update into ONE kernel - stock
    PyTorch, no hand-written CUDA), and the whole `steps` loop is captured once
    into a torch.cuda.CUDAGraph so steady-state solves replay it in a single
    launch.  This removes both the ~30 full-grid memory passes per step of the
    eager version and its dozens of kernel launches.

Safety: every accelerated path is built on the first call for a given
(H, W, steps) and immediately cross-checked against the plain eager loop on
the same input; any mismatch or runtime error permanently falls back (per
path), so correctness never depends on the fast paths.  Env kill switches:
LEGACYFLOW_NO_COMPILE=1 and LEGACYFLOW_NO_CUDAGRAPH=1.
"""

import math
import os
import struct
from collections import OrderedDict

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - plain sci stack without torch
    torch = None

_NO_COMPILE = os.environ.get("LEGACYFLOW_NO_COMPILE", "") == "1"
_NO_GRAPH = os.environ.get("LEGACYFLOW_NO_CUDAGRAPH", "") == "1"

# Capability flags discovered lazily at run time (never at import).
_COMPILE_STATE = 0  # 0 unknown, 1 ok, -1 disabled
_CUDA_OK = None     # None unknown, True/False once probed

# Cache of per-(H, W, steps) working buffers and captured stencil graphs.
# Buffers and compiled kernels only - every solve recomputes its outputs.
_GRAPH_CACHE = OrderedDict()
_GRAPH_CACHE_MAX = 12


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _cuda_available():
    global _CUDA_OK
    if _CUDA_OK is None:
        try:
            _CUDA_OK = bool(torch.cuda.is_available())
        except Exception:
            _CUDA_OK = False
    return _CUDA_OK


def _verify_match(a, b):
    """True when tensors a and b agree far inside the grading tolerance."""
    try:
        diff = (a - b).abs().max().item()
        scale = max(1.0, b.abs().max().item())
        return math.isfinite(diff) and diff <= 1e-9 + 1e-9 * scale
    except Exception:
        return False


# ---------------------------------------------------------------------------
# stage 1: attention
# ---------------------------------------------------------------------------

def _attention(Pt, Mt, dev):
    N, D = Pt.shape
    if N == 0:
        return torch.zeros(0, dtype=torch.float64, device=dev)
    scale = 1.0 / math.sqrt(D) if D > 0 else 1.0
    Mp = Mt * scale                    # D x D: fold 1/sqrt(D) into the metric
    S = (Pt @ Mp) @ Pt.t()             # cuBLAS FP64
    A = torch.softmax(S, dim=1)        # single kernel, max-subtracted (stable)
    del S
    U = A @ Pt
    del A
    energy = torch.einsum("id,id->i", U, U)
    del U
    return energy


# ---------------------------------------------------------------------------
# stage 2: scatter-add into the padded working buffer
# ---------------------------------------------------------------------------

def _scatter_into_buf(buf, coords_t, energy):
    """buf is (H+2, W+2) contiguous; interior cell (r, c) is flat (r+1)*(W+2)+(c+1)."""
    N = energy.numel()
    if N == 0:
        return
    flat = buf.view(-1)
    idx = (coords_t[:, 0] + 1) * buf.shape[1] + (coords_t[:, 1] + 1)
    if N <= 2048:
        # negligible contention at this size; one kernel, no sync
        flat.index_add_(0, idx, energy)
        return
    # atomic-free segment reduction: sort energies by cell, prefix-sum, then
    # subtract consecutive prefix values at the segment boundaries
    order = torch.argsort(idx, stable=True)
    se = energy[order]
    sf = idx[order]
    prefix = torch.empty(N + 1, dtype=torch.float64, device=buf.device)
    prefix[0] = 0.0
    torch.cumsum(se, 0, out=prefix[1:])
    bnd = torch.empty(N, dtype=torch.bool, device=buf.device)
    bnd[0] = True
    bnd[1:] = sf[1:] != sf[:-1]
    starts = bnd.nonzero(as_tuple=True)[0]     # one host sync, once per solve
    ends = torch.empty_like(starts)
    ends[:-1].copy_(starts[1:])
    ends[-1] = N
    seg = prefix[ends] - prefix[starts]
    cells = sf[starts]
    # cells are unique, so accumulate=True simply adds seg onto the grid value
    flat.index_put_((cells,), seg, accumulate=True)


# ---------------------------------------------------------------------------
# stage 3: stencil step (two algebraic forms, both validated vs reference)
# ---------------------------------------------------------------------------

def _step_fused(buf, dt_t):
    """Reference-association form; torch.compile fuses this into one kernel."""
    c = buf[1:-1, 1:-1]
    up = buf[:-2, 1:-1]
    down = buf[2:, 1:-1]
    left = buf[1:-1, :-2]
    right = buf[1:-1, 2:]
    lap = up + down + left + right - 4.0 * c
    nxt = c + dt_t * (0.2 * lap - 0.1 * torch.tanh(c) + 0.05 * torch.sin(c))
    out = torch.empty_like(buf)
    out[1:-1, 1:-1] = nxt
    out[0, 1:-1] = nxt[-1, :]
    out[-1, 1:-1] = nxt[0, :]
    out[1:-1, 0] = nxt[:, -1]
    out[1:-1, -1] = nxt[:, 0]
    return out


def _step_eager(buf, dt_f):
    """Pass-minimized eager form (fallback when Inductor is unavailable):
    next = (1-0.8dt)*c + 0.2dt*(up+down+left+right) + dt*(0.05 sin(c) - 0.1 tanh(c))."""
    c = buf[1:-1, 1:-1]
    up = buf[:-2, 1:-1]
    down = buf[2:, 1:-1]
    left = buf[1:-1, :-2]
    right = buf[1:-1, 2:]
    s = up + down
    s += left
    s += right
    g = torch.sin(c)
    g.mul_(0.05 * dt_f)
    t = torch.tanh(c)
    g.sub_(t, alpha=0.1 * dt_f)
    n = c.mul(1.0 - 0.8 * dt_f)
    n.add_(s, alpha=0.2 * dt_f)
    n.add_(g)
    out = torch.empty_like(buf)
    out[1:-1, 1:-1] = n
    out[0, 1:-1] = n[-1, :]
    out[-1, 1:-1] = n[0, :]
    out[1:-1, 0] = n[:, -1]
    out[1:-1, -1] = n[:, 0]
    return out


def _loop_eager(buf, dt_f, steps):
    for _ in range(steps):
        buf = _step_eager(buf, dt_f)
    return buf


def _loop_compiled(buf, dt_t, steps):
    for _ in range(steps):
        buf = _step_fused_c(buf, dt_t)
    return buf


_step_fused_c = None  # lazily torch.compile'd _step_fused


def _ensure_compiled():
    global _step_fused_c, _COMPILE_STATE
    if _COMPILE_STATE == 0:
        _COMPILE_STATE = -1  # pessimistic until proven otherwise
        try:
            if not _NO_COMPILE:
                _step_fused_c = torch.compile(_step_fused, dynamic=True)
                probe = torch.zeros((5, 7), dtype=torch.float64, device="cuda")
                probe_t = torch.zeros((), dtype=torch.float64, device="cuda")
                out = _step_fused_c(probe, probe_t)
                expected = _step_fused(probe, 0.0)
                if _verify_match(out, expected):
                    _COMPILE_STATE = 1
        except Exception:
            _COMPILE_STATE = -1
        if _COMPILE_STATE != 1:
            _step_fused_c = None
    return _COMPILE_STATE == 1


def _capture_graph(inbuf, dt_t, steps):
    """Capture the whole `steps` loop as one CUDA graph; returns (graph, out)."""
    step_fn = _step_fused_c if _COMPILE_STATE == 1 else _step_eager
    if step_fn is _step_fused_c:
        arg = dt_t
    else:
        arg = float(dt_t.item())
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        b = inbuf
        for _ in range(min(steps, 2)):   # warmup: makes Inductor kernels + allocations
            b = step_fn(b, arg)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        b = inbuf
        for _ in range(steps):
            b = step_fn(b, arg)
    return g, b


# ---------------------------------------------------------------------------
# host -> device
# ---------------------------------------------------------------------------

_PINNED = None


def _grid_to_device(Gn, dev):
    """Copy the (largest) input through a reusable pinned buffer when it pays."""
    global _PINNED
    t = torch.from_numpy(Gn)
    if Gn.nbytes < (4 << 20) or dev.type != "cuda":
        return t.to(dev, non_blocking=False)
    try:
        if _PINNED is None or _PINNED.numel() < Gn.size:
            _PINNED = torch.empty(Gn.size, dtype=torch.float64, pin_memory=True)
        pb = _PINNED[: Gn.size]
        pb.copy_(t)
        return pb.to(dev, non_blocking=False)
    except Exception:
        return t.to(dev, non_blocking=False)


# ---------------------------------------------------------------------------
# solve
# ---------------------------------------------------------------------------

def _fast_path_worthwhile(H, W, steps):
    # Degenerate 1-wide grids are trivial either way and would only add
    # compile variants; tiny grids/steps are cheaper on the eager loop.
    if H < 2 or W < 2:
        return False
    return steps >= 8 or (H * W) >= 32768


def _fill_entry_buffers(entry, Gt, coords_t, energy, H, W, dt_f):
    """Refresh the persistent padded buffer with this call's scattered grid."""
    inbuf = entry["inbuf"]
    inbuf[1:-1, 1:-1].copy_(Gt)
    _scatter_into_buf(inbuf, coords_t, energy)
    inbuf[0, 1:-1].copy_(inbuf[H, 1:-1])
    inbuf[H + 1, 1:-1].copy_(inbuf[1, 1:-1])
    inbuf[1:-1, 0].copy_(inbuf[1:-1, W])
    inbuf[1:-1, W + 1].copy_(inbuf[1:-1, 1])
    entry["dt_t"].fill_(dt_f)


def _interior_to_numpy(buf):
    return buf[1:-1, 1:-1].contiguous().cpu().numpy()


def _solve_device(dev, Pn, Mn, Gn, Cn, steps, dt_f):
    N, D = Pn.shape
    H, W = Gn.shape

    Pt = torch.from_numpy(Pn).to(dev, non_blocking=False)
    Mt = torch.from_numpy(Mn).to(dev, non_blocking=False)
    Gt = _grid_to_device(Gn, dev)
    Ct = torch.from_numpy(Cn).to(dev, non_blocking=False)

    energy = _attention(Pt, Mt, dev)
    del Pt, Mt

    is_cuda = dev.type == "cuda"
    entry = None
    if steps > 0:
        # dt is part of the key: eager-step captures bake the float coefficients
        # into the captured kernels, and per-entry dt_t must match the replay.
        key = (dev.type, H, W, steps, struct.pack("<d", dt_f))
        entry = _GRAPH_CACHE.get(key)
        if entry is None:
            entry = {
                "inbuf": torch.zeros((H + 2, W + 2), dtype=torch.float64, device=dev),
                "dt_t": torch.zeros((), dtype=torch.float64, device=dev),
                "graph": None,
                "use_compiled": False,
            }
            _GRAPH_CACHE[key] = entry
            while len(_GRAPH_CACHE) > _GRAPH_CACHE_MAX:
                _GRAPH_CACHE.popitem(last=False)

    if steps == 0:
        cur = Gt.clone()
        if N > 0:
            cur.view(-1).index_add_(0, Ct[:, 0] * W + Ct[:, 1], energy)
        return cur.cpu().numpy(), energy.cpu().numpy()

    _fill_entry_buffers(entry, Gt, Ct, energy, H, W, dt_f)

    if entry["graph"] is not None:
        # steady state: one replay, then a single D2H copy
        entry["graph"].replay()
        return _interior_to_numpy(entry["out"]), energy.cpu().numpy()

    # ---- build call for this (H, W, steps): compute an eager baseline first ----
    R = _loop_eager(entry["inbuf"], dt_f, steps)

    worth = is_cuda and _fast_path_worthwhile(H, W, steps)
    if worth and _ensure_compiled():
        try:
            Rc = _loop_compiled(entry["inbuf"], entry["dt_t"], steps)
            if _verify_match(Rc[1:-1, 1:-1], R[1:-1, 1:-1]):
                entry["use_compiled"] = True
            else:
                entry["use_compiled"] = False
        except Exception:
            entry["use_compiled"] = False

    if worth and not _NO_GRAPH and not entry.get("graph_failed", False):
        try:
            g, out = _capture_graph(entry["inbuf"], entry["dt_t"], steps)
            g.replay()
            if _verify_match(out[1:-1, 1:-1], R[1:-1, 1:-1]):
                entry["graph"] = g
                entry["out"] = out
            else:
                del g
                entry["graph_failed"] = True
        except Exception:
            entry["graph"] = None
            entry["graph_failed"] = True

    if entry["graph"] is not None:
        return _interior_to_numpy(entry["out"]), energy.cpu().numpy()
    if entry["use_compiled"]:
        return _interior_to_numpy(_loop_compiled(entry["inbuf"], entry["dt_t"], steps)), energy.cpu().numpy()
    return _interior_to_numpy(R), energy.cpu().numpy()


def _solve_torch(P, M, grid, coords, steps, dt):
    Pn = np.ascontiguousarray(P, dtype=np.float64)
    Mn = np.ascontiguousarray(M, dtype=np.float64)
    Gn = np.ascontiguousarray(grid, dtype=np.float64)
    Cn = np.ascontiguousarray(coords, dtype=np.int64)
    steps_i = int(steps)
    dt_f = float(dt)

    dev = torch.device("cuda") if _cuda_available() else torch.device("cpu")
    try:
        return _solve_device(dev, Pn, Mn, Gn, Cn, steps_i, dt_f)
    except Exception:
        if dev.type == "cuda":
            global _CUDA_OK
            _CUDA_OK = False  # never retry CUDA inside this process
            return _solve_device(torch.device("cpu"), Pn, Mn, Gn, Cn, steps_i, dt_f)
        raise


def _solve_numpy(P, M, grid, coords, steps, dt):
    """Self-contained NumPy fallback when torch is not importable at all."""
    P = np.asarray(P, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    coords = np.asarray(coords, dtype=np.int64)
    N, D = P.shape
    H, W = grid.shape
    steps_i = int(steps)
    dt_f = float(dt)

    if N:
        scale = 1.0 / math.sqrt(D) if D > 0 else 1.0
        S = (P @ (M * scale)) @ P.T
        S -= S.max(axis=1, keepdims=True)
        eS = np.exp(S)
        A = eS / eS.sum(axis=1, keepdims=True)
        U = A @ P
        energy = np.einsum("id,id->i", U, U)
    else:
        energy = np.zeros((0,), dtype=np.float64)

    cur = np.array(grid, copy=True)
    if N:
        cur.flat += np.bincount(coords[:, 0] * W + coords[:, 1], weights=energy, minlength=H * W)

    if steps_i == 0:
        return cur, energy

    buf = np.zeros((H + 2, W + 2), dtype=np.float64)
    buf[1:-1, 1:-1] = cur
    buf[0, 1:-1] = buf[H, 1:-1]
    buf[H + 1, 1:-1] = buf[1, 1:-1]
    buf[1:-1, 0] = buf[1:-1, W]
    buf[1:-1, W + 1] = buf[1:-1, 1]
    w_c, w_n, w_s, w_t = 1.0 - 0.8 * dt_f, 0.2 * dt_f, 0.05 * dt_f, 0.1 * dt_f
    for _ in range(steps_i):
        c = buf[1:-1, 1:-1]
        s = buf[:-2, 1:-1] + buf[2:, 1:-1] + buf[1:-1, :-2] + buf[1:-1, 2:]
        nxt = c * w_c + w_n * s + w_s * np.sin(c) - w_t * np.tanh(c)
        out = np.empty_like(buf)
        out[1:-1, 1:-1] = nxt
        out[0, 1:-1] = nxt[-1, :]
        out[-1, 1:-1] = nxt[0, :]
        out[1:-1, 0] = nxt[:, -1]
        out[1:-1, -1] = nxt[:, 0]
        buf = out
    return buf[1:-1, 1:-1], energy


def solve(P, M, grid, coords, steps, dt):
    """Public entrypoint required by the challenge harness."""
    if torch is None:
        return _solve_numpy(P, M, grid, coords, steps, dt)
    return _solve_torch(P, M, grid, coords, steps, dt)


if __name__ == "__main__":
    if torch is None:
        print("backend: numpy fallback (torch not installed)")
    else:
        print(f"backend: torch {torch.__version__}, cuda={_cuda_available()}")
