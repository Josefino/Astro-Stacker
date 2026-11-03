"""Tile-oriented integration without intermediate files (R1, R2, R5).

Outer loop: output tiles. Inner loop: frames. For every frame only the
inverse-mapped bounding box of the tile (plus an 8 px halo, origin snapped to
even coordinates to keep the Bayer phase) is read from the memory-mapped
file, cleaned, demosaiced with VNG and resampled with Keys in a single pass.
Samples live in RAM for the duration of one tile only.
"""

from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import kernels as K
from . import rejection_cpu as RC
from .vng_unrolled import vng_unrolled
from .fitsio import MODE_FLOAT_INPUT, Calibration, FrameSource

_tls = threading.local()

# time.thread_time is missing on some Python builds/platforms; it only feeds the
# "average threads" figure in the report, so fall back gracefully.
_thread_clock = getattr(time, "thread_time", None) or time.perf_counter


def _buf(name: str, shape, dtype=np.float32) -> np.ndarray:
    cache = getattr(_tls, "bufs", None)
    if cache is None:
        cache = _tls.bufs = {}
    size = int(np.prod(shape))
    arr = cache.get(name)
    if arr is None or arr.size < size or arr.dtype != np.dtype(dtype):
        arr = np.empty(max(size, int(size * 1.25)), dtype=dtype)
        cache[name] = arr
    return arr[:size].reshape(shape)


@dataclass
class FramePlan:
    frame: FrameSource
    inv: Tuple[float, float, float, float, float, float]  # p = M q + c
    a: float
    b: np.ndarray        # per channel offset
    weight: float
    sigma_pix: float


@dataclass
class IntegrationResult:
    master: np.ndarray
    rej_low: Optional[np.ndarray]
    rej_high: Optional[np.ndarray]
    coverage: Optional[np.ndarray]
    seconds_reconstruct: float = 0.0
    seconds_reduce: float = 0.0
    seconds_wall: float = 0.0
    tiles: int = 0
    tile_size: int = 0
    decoded_pixels: int = 0
    used_pixels: int = 0
    samples_total: int = 0
    rejected_low: int = 0
    rejected_high: int = 0
    winsor_skipped: int = 0
    cosmetic_replaced: int = 0
    cpu_seconds_reconstruct: float = 0.0


def plan_tile_size(width: int, height: int, n_frames: int, channels: int, threads: int,
                   candidates: Sequence[int], available_bytes: int, cap_bytes: int,
                   gpu_double_buffer: bool, include_diagnostics: bool = True) -> Tuple[int, float]:
    """Largest tile from candidates whose estimated footprint fits.

    E = E0 + output + samples + reconstruction buffers. Diagnostic maps are
    optional for the GUI; the command-line API keeps them enabled by default."""
    e0 = 768 << 20
    limit = min(available_bytes, cap_bytes)
    pixels = width * height
    output_bytes = pixels * 4 * channels
    if include_diagnostics:
        output_bytes += pixels * (4 * channels + 2)
    estimate = 0.0
    for t in candidates:
        s = int(math.ceil(t * math.sqrt(2.0))) + 24
        samples = 4 * channels * (n_frames + 3) * t * t * (2 if gpu_double_buffer else 1)
        estimate = (e0 + output_bytes + samples
                    + 4 * 5 * threads * s * s + 448 * threads * n_frames)
        if estimate <= limit:
            return t, estimate
    return candidates[-1], estimate


def _roi(plan: FramePlan, ty0: int, tx0: int, th: int, tw: int, halo: int):
    m00, m01, m10, m11, c0, c1 = plan.inv
    xs = (tx0, tx0 + tw - 1)
    ys = (ty0, ty0 + th - 1)
    px = [m00 * x + m01 * y + c0 for x in xs for y in ys]
    py = [m10 * x + m11 * y + c1 for x in xs for y in ys]
    w = plan.frame.width
    h = plan.frame.height
    x0 = int(math.floor(min(px))) - 1 - halo
    x1 = int(math.floor(max(px))) + 3 + halo
    y0 = int(math.floor(min(py))) - 1 - halo
    y1 = int(math.floor(max(py))) + 3 + halo
    x0 = max(0, x0) & ~1
    y0 = max(0, y0) & ~1
    x1 = min(w, x1)
    y1 = min(h, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return y0, y1, x0, x1


class Integrator:
    def __init__(self, plans: List[FramePlan], calib: Calibration, out_h: int, out_w: int,
                 channels: int, cfg, float_scale: Optional[float] = None):
        self.plans = plans
        self.calib = calib
        self.h = out_h
        self.w = out_w
        self.ch = channels
        self.cfg = cfg
        self.float_scale = float_scale
        self.gpairs, self.regions = K.vng_tables()
        self._stat_lock = threading.Lock()
        self._decoded = 0
        self._cosmetic = 0
        self._cpu = 0.0

    # -- one frame into one tile ----------------------------------------
    def _reconstruct(self, i: int, ty0: int, tx0: int, th: int, tw: int, out: np.ndarray) -> None:
        plan = self.plans[i]
        dst = out[i]
        roi = _roi(plan, ty0, tx0, th, tw, self.cfg.halo)
        if roi is None:
            dst.fill(np.nan)
            return
        c0 = _thread_clock()
        y0, y1, x0, x1 = roi
        fr = plan.frame
        rh, rw = y1 - y0, x1 - x0
        src, mode = fr.roi(y0, y1, x0, x1)
        cfa = _buf("cfa", (rh, rw))
        if mode == MODE_FLOAT_INPUT:
            K.decode_float(src, float(self.float_scale or 1.0), self.calib.sub, self.calib.mul, y0, x0, cfa)
        else:
            scale = fr.norm_scale if self.float_scale is None else self.float_scale
            K.decode_bytes(src, mode, fr.bscale, fr.bzero, fr.norm_offset, scale,
                           self.calib.sub, self.calib.mul, y0, x0, cfa)
        replaced = 0
        if self.cfg.cosmetic:
            clean = _buf("clean", (rh, rw))
            replaced = K.cosmetic_clean(cfa, clean, 2 if fr.is_bayer else 1, plan.sigma_pix, self.cfg.cosmetic_sigma)
        else:
            clean = cfa
        if fr.is_bayer:
            rgb = _buf("rgb", (3, rh, rw))
            vng_unrolled(clean, fr.cfa, rgb)
        else:
            rgb = clean.reshape(1, rh, rw)
        m00, m01, m10, m11, cx, cy = plan.inv
        K.warp_keys(rgb, self.ch, m00, m01, m10, m11, cx, cy, y0, x0, fr.height, fr.width,
                    ty0, tx0, plan.a, plan.b, dst)
        dt = _thread_clock() - c0
        with self._stat_lock:
            self._decoded += rh * rw
            self._cosmetic += replaced
            self._cpu += dt

    # -- main loop --------------------------------------------------------
    def run(self, tile: int, weights: np.ndarray, method: int, table: np.ndarray,
            gpu_reducer=None, progress: Optional[Callable[[float, str], None]] = None,
            cancel: Optional[Callable[[], bool]] = None) -> IntegrationResult:
        cfg = self.cfg
        n = len(self.plans)
        nch = self.ch
        cov_channel = 1 if nch == 3 else 0
        master = np.zeros((nch, self.h, self.w), dtype=np.float32)
        if cfg.include_diagnostics:
            rej_lo = np.zeros((nch, self.h, self.w), dtype=np.uint16)
            rej_hi = np.zeros((nch, self.h, self.w), dtype=np.uint16)
            cov = np.zeros((self.h, self.w), dtype=np.uint16)
        else:
            rej_lo = rej_hi = cov = None
        res = IntegrationResult(master, rej_lo, rej_hi, cov, tile_size=tile)
        tiles = [(ty, tx, min(tile, self.h - ty), min(tile, self.w - tx))
                 for ty in range(0, self.h, tile) for tx in range(0, self.w, tile)]
        res.tiles = len(tiles)
        buffers: Dict[Tuple[int, int, int], np.ndarray] = {}

        def sample_buffer(th, tw, slot):
            key = (th, tw, slot)
            arr = buffers.get(key)
            if arr is None:
                arr = np.empty((n, nch, th, tw), dtype=np.float32)
                buffers[key] = arr
            return arr

        kl, kh = cfg.kappa_low, cfg.kappa_high
        threads = cfg.thread_count()
        wall0 = time.perf_counter()
        pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="fast-rec")
        red_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fast-red") if gpu_reducer else None
        pending = None  # (future, tile)
        red_time = [0.0]

        def store(t, outs):
            ty, tx, th, tw = t
            out, lo, hi, cv, counters = outs
            master[:, ty:ty + th, tx:tx + tw] = out
            if rej_lo is not None and rej_hi is not None and cov is not None:
                rej_lo[:, ty:ty + th, tx:tx + tw] = lo
                rej_hi[:, ty:ty + th, tx:tx + tw] = hi
                cov[ty:ty + th, tx:tx + tw] = cv
            tot = counters.sum(axis=0)
            res.rejected_low += int(tot[0])
            res.rejected_high += int(tot[1])
            res.samples_total += int(tot[2])
            res.winsor_skipped += int(tot[3])

        def cpu_reduce(samples, th, tw):
            out = np.empty((nch, th, tw), dtype=np.float32)
            lo = np.empty((nch, th, tw), dtype=np.uint16)
            hi = np.empty((nch, th, tw), dtype=np.uint16)
            cv = np.empty((th, tw), dtype=np.uint16)
            from .engine import NUMBA_LOCK

            with NUMBA_LOCK:  # parallel=True kernel: never enter it from two threads at once
                counters = RC.reduce_tile(samples, weights, method, kl, kh, cfg.winsor_iterations,
                                          table, cfg.esd_max_outliers, out, lo, hi, cv, cov_channel)
            return out, lo, hi, cv, counters

        def gpu_reduce(samples):
            t0 = time.perf_counter()
            r = gpu_reducer.reduce(samples, method, kl, kh, cfg.winsor_iterations,
                                   cfg.esd_max_outliers, cov_channel)
            red_time[0] += time.perf_counter() - t0
            return r

        try:
            for k, t in enumerate(tiles):
                if cancel is not None and cancel():
                    raise KeyboardInterrupt("cancelled")
                ty, tx, th, tw = t
                slot = k & 1 if gpu_reducer else 0
                samples = sample_buffer(th, tw, slot)
                t0 = time.perf_counter()
                futs = [pool.submit(self._reconstruct, i, ty, tx, th, tw, samples) for i in range(n)]
                for f in futs:
                    f.result()
                res.seconds_reconstruct += time.perf_counter() - t0
                if gpu_reducer is None:
                    t1 = time.perf_counter()
                    store(t, cpu_reduce(samples, th, tw))
                    res.seconds_reduce += time.perf_counter() - t1
                else:
                    if pending is not None:
                        pf, pt = pending
                        store(pt, pf.result())
                    pending = (red_pool.submit(gpu_reduce, samples), t)
                if progress is not None:
                    progress((k + 1) / len(tiles), f"tile {k + 1}/{len(tiles)}")
            if pending is not None:
                pf, pt = pending
                store(pt, pf.result())
                pending = None
        finally:
            pool.shutdown(wait=True)
            if red_pool is not None:
                red_pool.shutdown(wait=True)
        if gpu_reducer is not None:
            res.seconds_reduce = red_time[0]
        res.seconds_wall = time.perf_counter() - wall0
        res.decoded_pixels = self._decoded
        res.cosmetic_replaced = self._cosmetic
        res.cpu_seconds_reconstruct = self._cpu
        res.used_pixels = res.samples_total // max(1, nch)
        return res
