"""Pixel rejection and weighted mean on the GPU (R9 in the report).

The reconstruction stays on the CPU; only the statistics move to the GPU,
which processes tile t while the CPU reconstructs tile t+1.

Backends: CuPy (NVIDIA CUDA) or PyTorch (CUDA or Apple Metal/MPS). For
testing, PyTorch on the CPU device runs the very same code path.

The algorithms are vectorised over pixels: samples are sorted once per pixel
along the frame axis (invalid samples become +inf and sort to the end) and
both methods work on the sorted columns:
* Winsorized: clipping keeps the order, so medians are read from the sorted
  column directly; the MAD needs a sort of the deviations. Iterations past a
  fixed point give identical bounds, so the GPU simply runs all of them.
* ESD: the two-pointer / running-sum formulation from the CPU kernel, one
  step for all pixels at a time.
Statistics run in float32 (Metal has no float64); sums use float64 where the
device supports it. Results match the CPU path except for samples that sit
exactly on a clipping bound (f32 vs f64).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

METHOD_MEAN = 0
METHOD_WINSOR = 1
METHOD_ESD = 2


class _TorchOps:
    def __init__(self, device: str):
        import torch

        self.t = torch
        self.device = torch.device(device)
        self.name = f"torch-{self.device.type}"
        self.acc = torch.float32 if self.device.type == "mps" else torch.float64

    def put(self, arr, dtype=None):
        x = self.t.from_numpy(np.ascontiguousarray(arr))
        if dtype is not None:
            x = x.to(dtype)
        return x.to(self.device, non_blocking=True)

    def get(self, x):
        return x.detach().to("cpu").numpy()

    def sort0(self, x):
        v, i = self.t.sort(x, dim=0)
        return v, i

    def gather0(self, x, idx):
        return self.t.gather(x, 0, idx)

    def where(self, c, a, b):
        return self.t.where(c, a, b)

    def clip(self, x, lo, hi):
        return self.t.maximum(self.t.minimum(x, hi), lo)

    def isnan(self, x):
        return self.t.isnan(x)

    def arange(self, n):
        return self.t.arange(n, device=self.device)

    def full(self, shape, value, dtype):
        return self.t.full(shape, value, dtype=dtype, device=self.device)

    def f32(self):
        return self.t.float32

    def i64(self):
        return self.t.int64

    def cast(self, x, dtype):
        return x.to(dtype)

    def sqrt(self, x):
        return self.t.sqrt(x)

    def free_bytes(self) -> int:
        if self.device.type == "cuda":
            free, _ = self.t.cuda.mem_get_info(self.device)
            return int(free)
        return 2 << 30

    def abs(self, x):
        return self.t.abs(x)

    def copy(self, x):
        return x.clone()

    def cmin(self, x, v):
        return self.t.clamp(x, max=v)

    def cmax(self, x, v):
        return self.t.clamp(x, min=v)

    def sync(self):
        if self.device.type == "cuda":
            self.t.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            self.t.mps.synchronize()


class _CupyOps:
    def __init__(self):
        import cupy as cp

        self.cp = cp
        self.name = "cupy-cuda"
        self.acc = cp.float64

    def put(self, arr, dtype=None):
        x = self.cp.asarray(np.ascontiguousarray(arr))
        return x.astype(dtype) if dtype is not None else x

    def get(self, x):
        return self.cp.asnumpy(x)

    def sort0(self, x):
        i = self.cp.argsort(x, axis=0)
        return self.cp.take_along_axis(x, i, axis=0), i

    def gather0(self, x, idx):
        return self.cp.take_along_axis(x, idx, axis=0)

    def where(self, c, a, b):
        return self.cp.where(c, a, b)

    def clip(self, x, lo, hi):
        return self.cp.maximum(self.cp.minimum(x, hi), lo)

    def isnan(self, x):
        return self.cp.isnan(x)

    def arange(self, n):
        return self.cp.arange(n)

    def full(self, shape, value, dtype):
        return self.cp.full(shape, value, dtype=dtype)

    def f32(self):
        return self.cp.float32

    def i64(self):
        return self.cp.int64

    def cast(self, x, dtype):
        return x.astype(dtype)

    def sqrt(self, x):
        return self.cp.sqrt(x)

    def free_bytes(self) -> int:
        free, _ = self.cp.cuda.Device().mem_info
        return int(free)

    def abs(self, x):
        return self.cp.abs(x)

    def copy(self, x):
        return x.copy()

    def cmin(self, x, v):
        return self.cp.minimum(x, v)

    def cmax(self, x, v):
        return self.cp.maximum(x, v)

    def sync(self):
        self.cp.cuda.Stream.null.synchronize()


def detect_backend(prefer: str = "auto") -> Optional[object]:
    """Pick a GPU backend: 'cupy', 'cuda', 'mps', 'torch-cpu' (tests) or auto."""
    prefer = (prefer or "auto").lower()
    if prefer in ("auto", "cupy"):
        try:
            import cupy as cp  # noqa: F401

            if cp.cuda.runtime.getDeviceCount() > 0:
                return _CupyOps()
        except Exception:
            if prefer == "cupy":
                return None
    if prefer in ("auto", "cuda", "mps", "torch"):
        try:
            import torch

            if prefer in ("auto", "cuda", "torch") and torch.cuda.is_available():
                return _TorchOps("cuda")
            if prefer in ("auto", "mps", "torch") and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                return _TorchOps("mps")
        except Exception:
            return None
    if prefer == "torch-cpu":
        try:
            return _TorchOps("cpu")
        except Exception:
            return None
    return None


class GpuReducer:
    def __init__(self, ops, n_frames: int, weights: np.ndarray, table: np.ndarray,
                 budget_bytes: Optional[int] = None):
        self.ops = ops
        self.n = n_frames
        self.w = ops.put(weights.astype(np.float32))
        self.table = ops.put(np.where(np.isfinite(table), table, 3.0e38).astype(np.float32))
        self.lmax = table.shape[1] - 1
        free = ops.free_bytes()
        budget = budget_bytes or min(int(free * 0.45), 2 << 30)
        per_pixel = max(1, n_frames) * 44 + 64
        self.chunk = max(4096, budget // per_pixel)

    def reduce(self, samples: np.ndarray, method: int, kl: float, kh: float, max_iter: int,
               max_frac: float, cov_channel: int):
        """samples[N, C, th, tw] float32 -> (out, rej_lo, rej_hi, cov, counters)."""
        n, nch, th, tw = samples.shape
        flat = samples.reshape(n, nch * th * tw)
        total = flat.shape[1]
        out = np.empty(total, dtype=np.float32)
        rlo = np.empty(total, dtype=np.uint16)
        rhi = np.empty(total, dtype=np.uint16)
        cnt = np.empty(total, dtype=np.int32)
        for a in range(0, total, self.chunk):
            b = min(total, a + self.chunk)
            o, lo, hi, c = self._reduce_chunk(flat[:, a:b], method, kl, kh, max_iter, max_frac)
            out[a:b] = o
            rlo[a:b] = lo
            rhi[a:b] = hi
            cnt[a:b] = c
        out = out.reshape(nch, th, tw)
        rej_lo = rlo.reshape(nch, th, tw)
        rej_hi = rhi.reshape(nch, th, tw)
        cov = np.minimum(cnt.reshape(nch, th, tw)[cov_channel], 65535).astype(np.uint16)
        counters = np.array([[int(rlo.sum(dtype=np.int64)), int(rhi.sum(dtype=np.int64)),
                              int(cnt.sum(dtype=np.int64)), 0]], dtype=np.int64)
        return out, rej_lo, rej_hi, cov, counters

    def _reduce_chunk(self, block: np.ndarray, method, kl, kh, max_iter, max_frac):
        ops = self.ops
        f32 = ops.f32()
        acc = ops.acc
        inf = float("inf")
        x = ops.put(block)
        nfr, p = x.shape
        valid = ~ops.isnan(x)
        nval = ops.cast(valid, ops.i64()).sum(0)
        x = ops.where(valid, x, ops.full(x.shape, inf, f32))
        s, idx = ops.sort0(x)
        del x, valid
        rows = ops.arange(nfr).reshape(-1, 1)
        vs = rows < nval.reshape(1, -1)
        r1 = (ops.cmax(nval - 1, 0) // 2).reshape(1, -1)
        r2 = ops.cmin(nval // 2, nfr - 1).reshape(1, -1)
        w = self.w[idx]
        zeros_s = ops.full(s.shape, 0.0, f32)

        if method == METHOD_MEAN:
            keep = vs
            nlo = nval * 0
            nhi = nval * 0
        elif method == METHOD_WINSOR:
            z = ops.copy(s)
            inf_s = ops.full(s.shape, inf, f32)
            lo_b = hi_b = None
            for it in range(max_iter):
                c = 0.5 * (ops.gather0(z, r1) + ops.gather0(z, r2))
                dsort, _ = ops.sort0(ops.where(vs, ops.abs(z - c), inf_s))
                mad = 0.5 * (ops.gather0(dsort, r1) + ops.gather0(dsort, r2))
                del dsort
                sig = ops.cmax(mad * 1.4826, 1e-6)
                lo_b = c - kl * sig
                hi_b = c + kh * sig
                if it < max_iter - 1:
                    z = ops.where(vs, ops.clip(z, lo_b, hi_b), z)
            small = (nval < 5).reshape(1, -1)
            lo_b = ops.where(small, ops.full(lo_b.shape, -inf, f32), lo_b)
            hi_b = ops.where(small, ops.full(hi_b.shape, inf, f32), hi_b)
            below = vs & (s < lo_b)
            above = vs & (s > hi_b)
            keep = vs & ~below & ~above
            nlo = ops.cast(below, ops.i64()).sum(0)
            nhi = ops.cast(above, ops.i64()).sum(0)
            del z, below, above, inf_s
        else:
            c = 0.5 * (ops.gather0(s, r1) + ops.gather0(s, r2))
            d = ops.cast(ops.where(vs, s - c, zeros_s), acc)
            s1 = d.sum(0)
            s2 = (d * d).sum(0)
            m = ops.cast(nval, acc)
            lo = nval * 0
            hi = ops.copy(nval)
            best_lo = ops.copy(lo)
            best_hi = ops.copy(hi)
            lim = ops.cast(ops.cast(nval, acc) * max_frac, ops.i64())
            lim = ops.cmin(ops.where(lim > nval - 2, nval - 2, lim), self.lmax)
            alive = nval >= 5
            lmax_here = int(ops.get(lim.max())) if p else 0
            nidx = ops.cmin(nval, self.table.shape[0] - 1)
            one = ops.cast(nval * 0 + 1, acc)
            for l in range(1, max(0, lmax_here) + 1):
                alive = alive & (lim >= l)
                mean = s1 / m
                var = (s2 / m - mean * mean) * m / ops.where(m > 1, m - 1, one)
                alive = alive & (var > 0)
                sd = ops.sqrt(ops.where(var > 0, var, one))
                dl = ops.gather0(d, lo.reshape(1, -1)).reshape(-1)
                dh = ops.gather0(d, ops.cmax(hi - 1, 0).reshape(1, -1)).reshape(-1)
                dlo = ops.abs(dl - mean)
                dhi = ops.abs(dh - mean)
                take_hi = dhi >= dlo
                r = ops.where(take_hi, dhi, dlo) / sd
                dd = ops.where(take_hi, dh, dl)
                s1 = ops.where(alive, s1 - dd, s1)
                s2 = ops.where(alive, s2 - dd * dd, s2)
                hi = ops.where(alive & take_hi, hi - 1, hi)
                lo = ops.where(alive & ~take_hi, lo + 1, lo)
                m = ops.where(alive, m - 1, m)
                lam = ops.cast(self.table[:, l][nidx], acc)
                cond = alive & (r > lam)
                best_lo = ops.where(cond, lo, best_lo)
                best_hi = ops.where(cond, hi, best_hi)
            keep = vs & (rows >= best_lo.reshape(1, -1)) & (rows < best_hi.reshape(1, -1))
            nlo = best_lo
            nhi = nval - best_hi
            del d

        sv = ops.cast(ops.where(keep, s, zeros_s), acc)
        wk = ops.cast(ops.where(keep, w, zeros_s), acc)
        num = (sv * wk).sum(0)
        den = wk.sum(0)
        ok = den > 0
        res = ops.where(ok, num / ops.where(ok, den, den * 0 + 1.0), den * float("nan"))
        return (ops.get(res).astype(np.float32), ops.get(nlo).astype(np.uint16),
                ops.get(nhi).astype(np.uint16), ops.get(nval).astype(np.int32))
