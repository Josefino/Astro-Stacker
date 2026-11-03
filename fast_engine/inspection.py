"""Quality inspection straight on CFA data (R3 in the technical report).

Only the 2x2 superpixel planes are built - no demosaicing. Background and
noise come from a 16x16 grid with at most 16x16 samples per cell, stars are
detected at BG + 6 sigma and at most 250 of them, spread over a 4x4 grid of
regions, form the frame's catalogue.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import kernels as K
from .fitsio import MODE_FLOAT_INPUT, Calibration, FrameSource

_tls = threading.local()


def _buffer(name: str, shape, dtype=np.float32) -> np.ndarray:
    """Thread-local reusable buffers (no fresh zeroed pages per frame)."""
    cache = getattr(_tls, "bufs", None)
    if cache is None:
        cache = _tls.bufs = {}
    arr = cache.get(name)
    if arr is None or arr.size < int(np.prod(shape)) or arr.dtype != np.dtype(dtype):
        arr = np.empty(int(np.prod(shape)), dtype=dtype)
        cache[name] = arr
    return arr[: int(np.prod(shape))].reshape(shape)


@dataclass
class FrameStats:
    index: int
    path: str
    ok: bool = True
    reason: str = ""
    n_stars: int = 0
    hfr: float = float("nan")        # superpixel units
    ecc: float = float("nan")
    bg: np.ndarray = field(default_factory=lambda: np.zeros(3))  # per channel (R,G,B) or (G,G,G)
    sigma_bg: float = float("nan")   # green superpixel noise
    sigma_pix: float = float("nan")  # estimated single CFA pixel noise
    stars: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # X, Y (full res), flux, hfr
    time: Optional[float] = None
    seconds: float = 0.0


def decode_full(frame: FrameSource, calib: Calibration, float_scale: Optional[float] = None) -> np.ndarray:
    out = _buffer("full", (frame.height, frame.width))
    src, mode = frame.roi(0, frame.height, 0, frame.width)
    if mode == MODE_FLOAT_INPUT:
        K.decode_float(src, float(float_scale or 1.0), calib.sub, calib.mul, 0, 0, out)
    else:
        scale = frame.norm_scale if float_scale is None else float_scale
        K.decode_bytes(src, mode, frame.bscale, frame.bzero, frame.norm_offset, scale, calib.sub, calib.mul, 0, 0, out)
    return out


def _select_uniform(cands: np.ndarray, width: float, height: float, max_stars: int, regions: int = 4) -> np.ndarray:
    """At most max_stars, brightest first within each of regions x regions cells."""
    if len(cands) <= max_stars:
        return cands[np.argsort(-cands[:, 2], kind="stable")]
    rx = np.minimum((cands[:, 0] / width * regions).astype(int), regions - 1)
    ry = np.minimum((cands[:, 1] / height * regions).astype(int), regions - 1)
    cell = ry * regions + rx
    per_cell = max(1, max_stars // (regions * regions))
    order = np.argsort(-cands[:, 2], kind="stable")
    picked = []
    counts = np.zeros(regions * regions, dtype=int)
    rest = []
    for i in order:
        c = cell[i]
        if counts[c] < per_cell:
            counts[c] += 1
            picked.append(i)
        else:
            rest.append(i)
    if len(picked) < max_stars:
        picked.extend(rest[: max_stars - len(picked)])
    picked = np.array(picked[:max_stars], dtype=int)
    sel = cands[picked]
    return sel[np.argsort(-sel[:, 2], kind="stable")]


def inspect_frame(index: int, frame: FrameSource, calib: Calibration, cfg, float_scale=None) -> FrameStats:
    import time as _time

    t0 = _time.perf_counter()
    st = FrameStats(index=index, path=str(frame.path), time=frame.time)
    full = decode_full(frame, calib, float_scale)
    hh, ww = frame.height // 2, frame.width // 2
    pr = _buffer("pr", (hh, ww))
    pg = _buffer("pg", (hh, ww))
    pb = _buffer("pb", (hh, ww))
    K.superpixel_planes(full, frame.cfa, frame.is_bayer, pr, pg, pb)

    n = cfg.grid_cells
    med_g = np.empty((n, n))
    sig_g = np.empty((n, n))
    K.grid_stats(pg, n, cfg.grid_samples, med_g, sig_g)
    bg_g = float(np.median(med_g))
    sigma = float(np.median(sig_g))
    if frame.is_bayer:
        med_r = np.empty((n, n))
        med_b = np.empty((n, n))
        tmp = np.empty((n, n))
        K.grid_stats(pr, n, cfg.grid_samples, med_r, tmp)
        K.grid_stats(pb, n, cfg.grid_samples, med_b, tmp)
        st.bg = np.array([np.median(med_r), bg_g, np.median(med_b)])
        st.sigma_pix = sigma * np.sqrt(2.0)  # G superpixel averages two pixels
    else:
        st.bg = np.array([bg_g, bg_g, bg_g])
        st.sigma_pix = sigma * 2.0
    st.sigma_bg = sigma
    if not np.isfinite(sigma) or sigma <= 0:
        st.ok, st.reason = False, "flat frame (zero noise)"
        st.seconds = _time.perf_counter() - t0
        return st

    margin = max(8, int(cfg.border_margin) // 2)
    cand = np.empty((cfg.max_candidates, 7))
    count = K.find_stars(pg, med_g, sigma, cfg.detect_sigma, margin, cfg.star_radius,
                         cfg.saturation, cfg.max_candidates, cand)
    cand = cand[:count]
    good = cand[(cand[:, 6] < 0.5)]
    # strongly elongated detections are trails/edges, not stars: they would
    # bias the frame HFR (a satellite trail must not reject the whole frame -
    # pixel rejection removes it), but they still count for eccentricity
    usable = good[good[:, 4] < 0.8]
    st.n_stars = int(len(usable))
    if len(usable):
        st.hfr = float(np.median(usable[:, 3]))
    if len(good):
        st.ecc = float(np.median(good[:, 4]))
    if len(usable) < cfg.min_catalogue:
        usable = good
    sel = _select_uniform(usable, ww, hh, cfg.max_stars)
    stars = np.empty((len(sel), 4))
    stars[:, 0] = 2.0 * sel[:, 0] + 0.5
    stars[:, 1] = 2.0 * sel[:, 1] + 0.5
    stars[:, 2] = sel[:, 2]
    stars[:, 3] = sel[:, 3]
    st.stars = stars
    st.seconds = _time.perf_counter() - t0
    return st


def robust_sigma(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def apply_quality_rules(stats: List[FrameStats], cfg) -> None:
    """Reject frames: HFR above median + 2.5 * 1.4826 MAD, fewer than 45 % of
    the median star count, eccentricity above 0.60, or too few stars."""
    live = [s for s in stats if s.ok]
    if not live:
        return
    hfr = np.array([s.hfr for s in live])
    nst = np.array([s.n_stars for s in live], dtype=float)
    med_hfr = float(np.nanmedian(hfr)) if np.isfinite(hfr).any() else float("nan")
    # floor of 2 % of the median keeps perfectly uniform sequences (synthetic
    # data, very stable seeing) from rejecting frames on measurement noise
    lim_hfr = med_hfr + cfg.hfr_kappa * max(robust_sigma(hfr), 0.02 * med_hfr)
    med_n = float(np.median(nst))
    for s in live:
        if s.n_stars < cfg.min_catalogue:
            s.ok, s.reason = False, f"too few stars ({s.n_stars})"
        elif cfg.quality_rejection and s.n_stars < cfg.min_star_fraction * med_n:
            s.ok, s.reason = False, f"star count {s.n_stars} < {cfg.min_star_fraction:.0%} of median {med_n:.0f}"
        elif cfg.quality_rejection and np.isfinite(s.hfr) and s.hfr > lim_hfr and len(live) >= 5:
            s.ok, s.reason = False, f"HFR {s.hfr:.2f} > limit {lim_hfr:.2f}"
        elif cfg.quality_rejection and np.isfinite(s.ecc) and s.ecc > cfg.max_eccentricity:
            s.ok, s.reason = False, f"eccentricity {s.ecc:.2f} > {cfg.max_eccentricity:.2f}"
