"""Fast Engine pipeline: inspect on CFA -> register catalogues ->
integrate per output tile. Public entry point: stack()."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import __version__
from .config import EngineConfig
from .fitsio import (MODE_F32, MODE_F64, Calibration, FrameFormatError, FrameSource,
                     float_scale_for_sequence, list_fits, open_frame)
from .inspection import FrameStats, apply_quality_rules, inspect_frame
from .integration import FramePlan, Integrator, plan_tile_size
from .registration import RegResult, register_all
from . import rejection_cpu as RC

ProgressFn = Callable[[float, str], None]


class Cancelled(Exception):
    pass


@dataclass
class StackResult:
    master: np.ndarray            # (C, H, W) float32, linear, NaN-free
    coverage: Optional[np.ndarray] # (H, W) uint16; omitted for GUI memory savings
    rej_low: Optional[np.ndarray] # (C, H, W) uint16; omitted for GUI memory savings
    rej_high: Optional[np.ndarray] # (C, H, W) uint16; omitted for GUI memory savings
    report: dict
    used_paths: List[str]
    rejected: Dict[str, str]      # path -> reason
    anchor_path: str
    header_cards: Dict[str, object] = field(default_factory=dict)

    @property
    def channels(self) -> int:
        return self.master.shape[0]

    def as_hwc(self) -> np.ndarray:
        """(H, W, 3) for colour or (H, W) for mono - Astro Stacker layout."""
        if self.master.shape[0] == 1:
            return self.master[0]
        # A contiguous HWC conversion duplicates a large full-resolution master.
        # Most NumPy/OpenCV consumers accept this channel-last view.
        return np.moveaxis(self.master, 0, -1)


def peak_rss_bytes() -> int:
    try:
        import psutil

        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)  # Windows
        if peak:
            return int(peak)
    except Exception:
        pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(ru if sys.platform == "darwin" else ru * 1024)
    except Exception:
        return 0


def available_ram_bytes() -> int:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return 8 << 30


def _numba_threads(n: int) -> None:
    try:
        import numba

        numba.set_num_threads(max(1, min(n, numba.config.NUMBA_NUM_THREADS)))
    except Exception:
        pass


# One lock for all Numba work that may compile kernels or launch the parallel
# reduction. Numba's default "workqueue" threading layer aborts the whole
# process when a parallel=True function is entered from two Python threads at
# once - which happened on the very first run, when the GUI warm-up thread was
# still compiling while stacking started. Everything below runs under it.
NUMBA_LOCK = threading.RLock()


def warmup() -> float:
    """Compile (or load from cache) all kernels on tiny data. Returns seconds.
    Safe to call from several threads: callers are serialised and later calls
    return almost immediately."""
    with NUMBA_LOCK:
        return _warmup_locked()


def _warmup_locked() -> float:
    t0 = time.perf_counter()
    from . import kernels as K

    cfa = np.array([[1, 0], [2, 1]], dtype=np.int64)
    img = np.random.default_rng(0).random((24, 24)).astype(np.float32)
    raw = (np.arange(24 * 52) % 251).astype(np.uint8).reshape(24, 52)[:, 2:50]  # strided like a memmap ROI
    out = np.empty((24, 24), np.float32)
    empty = np.zeros((0, 0), np.float32)
    K.decode_bytes(raw, 1, 1.0, 32768.0, 0.0, 1 / 65535, empty, empty, 0, 0, out)
    K.decode_float(img, 1.0, empty, empty, 0, 0, out)
    r = np.empty((12, 12), np.float32)
    g = np.empty((12, 12), np.float32)
    b = np.empty((12, 12), np.float32)
    K.superpixel_planes(img, cfa, True, r, g, b)
    med = np.empty((4, 4))
    sig = np.empty((4, 4))
    K.grid_stats(g, 4, 4, med, sig)
    cand = np.empty((10, 7))
    K.find_stars(g, med, 0.1, 6.0, 3, 2, 0.95, 10, cand)
    clean = np.empty_like(img)
    K.cosmetic_clean(img, clean, 2, 0.01, 5.0)
    gp, rg = K.vng_tables()
    rgb = np.empty((3, 24, 24), np.float32)
    from .vng_unrolled import vng_unrolled

    vng_unrolled(clean, cfa, rgb)
    tile = np.empty((3, 8, 8), np.float32)
    K.warp_keys(rgb, 3, 1.0, 0.0, 0.0, 1.0, 4.0, 4.0, 0, 0, 24, 24, 2, 2, 1.0, np.zeros(3), tile)
    K.warp_keys(img.reshape(1, 24, 24), 1, 1.0, 0.0, 0.0, 1.0, 4.0, 4.0, 0, 0, 24, 24, 2, 2, 1.0, np.zeros(1), tile[:1].copy())
    s = np.random.default_rng(1).random((12, 3, 4, 4)).astype(np.float32)
    table = RC.esd_table(12, 0.05, 0.3)
    o = np.empty((3, 4, 4), np.float32)
    lo = np.empty((3, 4, 4), np.uint16)
    hi = np.empty((3, 4, 4), np.uint16)
    cv = np.empty((4, 4), np.uint16)
    for m in (0, 1, 2):
        RC.reduce_tile(s, np.ones(12), m, 3.0, 3.0, 3, table, 0.3, o, lo, hi, cv, 1)
    return time.perf_counter() - t0


def _atomic_fits(path: Path, hdus) -> None:
    from astropy.io import fits

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        fits.HDUList(hdus).writeto(tmp, overwrite=True)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_outputs(result: StackResult, output: Path, overwrite: bool = False) -> List[str]:
    """Master (C,H,W float32) + rejection map (low/high) + coverage map."""
    from astropy.io import fits

    if result.coverage is None or result.rej_low is None or result.rej_high is None:
        raise ValueError("Diagnostic maps were omitted; enable EngineConfig.include_diagnostics to write them.")

    output = Path(output)
    stem = output.with_suffix("")
    rej_path = Path(str(stem) + "_rejection.fits")
    cov_path = Path(str(stem) + "_coverage.fits")
    for p in (output, rej_path, cov_path):
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} exists (use overwrite)")
    hdr = fits.Header()
    for key in ("OBJECT", "TELESCOP", "INSTRUME", "FILTER", "DATE-OBS", "RA", "DEC", "XPIXSZ", "YPIXSZ", "FOCALLEN", "GAIN"):
        if key in result.header_cards:
            try:
                hdr[key] = result.header_cards[key]
            except Exception:
                pass
    rep = result.report
    hdr["NCOMBINE"] = (len(result.used_paths), "frames integrated")
    hdr["STACKENG"] = (f"Fast Engine {__version__}", "stacking engine")
    hdr["REJECT"] = (rep["integration"]["method"], "pixel rejection")
    hdr["TOTEXP"] = (rep.get("total_exposure_s", 0.0), "[s] summed exposure")
    hdr["COLORSP"] = ("RGB" if result.channels == 3 else "MONO", "channel order")
    hdr["HISTORY"] = "Linear master: CFA inspection, catalogue registration, tiled VNG+Keys integration."
    _atomic_fits(output, [fits.PrimaryHDU(result.master.astype(np.float32, copy=False), header=hdr)])
    rej = fits.PrimaryHDU(result.rej_low)
    rej.header["EXTNAME"] = "REJ_LOW"
    rej_hi = fits.ImageHDU(result.rej_high, name="REJ_HIGH")
    _atomic_fits(rej_path, [rej, rej_hi])
    _atomic_fits(cov_path, [fits.PrimaryHDU(result.coverage)])
    return [str(output), str(rej_path), str(cov_path)]


def _anchor_score(s: FrameStats) -> float:
    if not np.isfinite(s.hfr) or s.hfr <= 0 or not np.isfinite(s.sigma_bg) or s.sigma_bg <= 0:
        return -1.0
    return 1.0 / (s.sigma_bg ** 2 * s.hfr ** 2)


def stack(paths: Sequence, config: Optional[EngineConfig] = None,
          flat=None, bias=None, dark=None, reference: Optional[str] = None,
          output: Optional[str] = None, report_path: Optional[str] = None,
          overwrite: bool = False, progress: Optional[ProgressFn] = None,
          cancel: Optional[Callable[[], bool]] = None, log: Optional[Callable[[str], None]] = None) -> StackResult:
    cfg = config or EngineConfig()
    t_start = time.perf_counter()
    timings: Dict[str, float] = {}
    threads = cfg.thread_count()
    _numba_threads(threads)

    def prog(frac: float, msg: str):
        if cancel is not None and cancel():
            raise Cancelled()
        if progress is not None:
            progress(max(0.0, min(1.0, frac)), msg)

    def say(msg: str):
        if log is not None:
            log(msg)

    # 0) JIT warm-up (cached on disk after the first run)
    prog(0.0, "Preparing kernels")
    timings["jit_warmup"] = warmup()

    # 1) open frames (header only, memory maps opened lazily)
    t0 = time.perf_counter()
    if len(paths) == 1 and Path(paths[0]).is_dir():
        paths = list_fits(Path(paths[0]))
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("No FITS frames to stack.")
    rejected: Dict[str, str] = {}
    frames: List[Optional[FrameSource]] = [None] * len(paths)

    def _open(i):
        try:
            frames[i] = open_frame(paths[i], cfg.bayer_pattern)
        except Exception as exc:  # noqa: BLE001
            rejected[str(paths[i])] = f"cannot open: {exc}"

    with ThreadPoolExecutor(max_workers=min(16, threads)) as pool:
        list(pool.map(_open, range(len(paths))))
    live = [f for f in frames if f is not None]
    if not live:
        raise ValueError("None of the frames could be opened as a 2D FITS image.")
    ref_frame = live[0]
    if reference:
        for f in live:
            if Path(f.path).resolve() == Path(reference).resolve():
                ref_frame = f
                break
    geometry = (ref_frame.width, ref_frame.height, ref_frame.is_bayer, tuple(ref_frame.cfa.ravel()))
    for i, f in enumerate(frames):
        if f is None:
            continue
        if (f.width, f.height, f.is_bayer, tuple(f.cfa.ravel())) != geometry:
            rejected[str(f.path)] = f"geometry {f.width}x{f.height} pattern {f.pattern} differs from the sequence"
            frames[i] = None
    order = [i for i, f in enumerate(frames) if f is not None]
    float_scale = None
    if ref_frame.mode in (MODE_F32, MODE_F64) or ref_frame.compressed:
        float_scale = float_scale_for_sequence(ref_frame)
    width, height = ref_frame.width, ref_frame.height
    channels = 3 if ref_frame.is_bayer else 1
    calib = Calibration.from_masters((height, width), flat=flat, bias=bias, dark=dark) \
        if any(m is not None for m in (flat, bias, dark)) else Calibration.none()
    timings["open"] = time.perf_counter() - t0
    say(f"{len(order)} frames, {width}x{height}, {'Bayer ' + ref_frame.pattern if ref_frame.is_bayer else 'mono'}")

    # 2) inspection on CFA
    t0 = time.perf_counter()
    stats: Dict[int, FrameStats] = {}
    done = [0]

    def _inspect(i):
        if cancel is not None and cancel():
            return
        try:
            stats[i] = inspect_frame(i, frames[i], calib, cfg, float_scale)
        except Exception as exc:  # noqa: BLE001
            s = FrameStats(index=i, path=str(frames[i].path), ok=False, reason=f"inspection failed: {exc}")
            stats[i] = s
        done[0] += 1

    with ThreadPoolExecutor(max_workers=threads) as pool:
        futs = [pool.submit(_inspect, i) for i in order]
        for k, f in enumerate(futs):
            f.result()
            if k % 8 == 0 or k == len(futs) - 1:
                prog(0.02 + 0.13 * (k + 1) / len(futs), f"Inspecting frames {k + 1}/{len(futs)}")
    apply_quality_rules([stats[i] for i in order], cfg)
    timings["inspection"] = time.perf_counter() - t0

    good = [i for i in order if stats[i].ok]
    for i in order:
        if not stats[i].ok:
            rejected[stats[i].path] = stats[i].reason
    if not good:
        raise ValueError("No frame passed the quality inspection (too few stars?).")

    # 3) registration on catalogues
    t0 = time.perf_counter()
    times = {i: stats[i].time for i in good}
    chron = sorted(good, key=lambda i: (times[i] if times[i] is not None else float("inf"), i))
    anchor = None
    if reference:
        for i in good:
            if Path(frames[i].path).resolve() == Path(reference).resolve():
                anchor = i
    if anchor is None:
        med_n = np.median([stats[i].n_stars for i in good])
        pool_ids = [i for i in good if stats[i].n_stars >= med_n] or good
        anchor = max(pool_ids, key=lambda i: _anchor_score(stats[i]))
    regs = register_all(chron, chron.index(anchor), {i: stats[i].stars for i in good}, times,
                        stats[anchor].stars, cfg,
                        progress=lambda d, t: prog(0.15 + 0.05 * d / t, f"Registering {d}/{t}"))
    timings["registration"] = time.perf_counter() - t0
    used = [i for i in chron if regs[i].ok]
    for i in chron:
        if not regs[i].ok:
            rejected[stats[i].path] = f"registration: {regs[i].reason}"
    if not used:
        raise ValueError("No frame could be registered.")

    # 4) weights and photometry
    anchor_bg = stats[anchor].bg
    weights = np.ones(len(used))
    plans: List[FramePlan] = []
    for k, i in enumerate(used):
        s, r = stats[i], regs[i]
        sigma_norm = abs(r.a) * s.sigma_bg
        if cfg.weights:
            weights[k] = 1.0 / max(1e-30, sigma_norm ** 2 * max(s.hfr, 1e-3) ** 2)
        bvec = (anchor_bg - r.a * s.bg)[:channels] if channels == 3 else np.array([anchor_bg[1] - r.a * s.bg[1]])
        plans.append(FramePlan(frames[i], r.transform.inverse_params(), float(r.a), bvec.astype(np.float64),
                               float(weights[k]), float(s.sigma_pix)))
    weights = weights / weights.max()
    for k, p in enumerate(plans):
        p.weight = float(weights[k])

    # 5) integration per output tile
    method_name = cfg.resolved_rejection(len(used))
    method = {"mean": RC.METHOD_MEAN, "winsorized": RC.METHOD_WINSOR, "esd": RC.METHOD_ESD}[method_name]
    table = RC.esd_table(len(used), cfg.esd_alpha, cfg.esd_max_outliers) if method == RC.METHOD_ESD \
        else np.full((len(used) + 1, 2), np.inf)
    gpu = None
    engine_used = "cpu"
    if cfg.engine == "gpu":
        from .rejection_gpu import GpuReducer, detect_backend

        ops = detect_backend(cfg.gpu_backend)
        if ops is not None:
            gpu = GpuReducer(ops, len(used), weights, table)
            engine_used = ops.name
        else:
            say("GPU backend not available - using CPU")
    available = available_ram_bytes()
    ram_budget = min(int(available * 0.65), int(cfg.ram_cap_gib * (1 << 30)))
    planned = None
    for candidate_threads in range(threads, 0, -1):
        candidate = plan_tile_size(
            width, height, len(used), channels, candidate_threads,
            tuple(cfg.tile_candidates), ram_budget, int(cfg.ram_cap_gib * (1 << 30)),
            gpu is not None, cfg.include_diagnostics,
        )
        if candidate[1] <= ram_budget:
            planned = (candidate, candidate_threads)
            break
    if planned is None:
        min_tile, min_estimate = candidate
        for frame in frames:
            if frame is not None:
                frame.close()
        raise MemoryError(
            f"Fast Engine needs at least {min_estimate / (1 << 30):.2f} GiB for "
            f"{width}x{height}, {len(used)} frames and its smallest tile, but the "
            f"safe available-memory budget is {ram_budget / (1 << 30):.2f} GiB. "
            "Close other applications, reduce the sequence/resolution, or add RAM."
        )
    (tile, estimate), threads = planned
    cfg.threads = threads
    _numba_threads(threads)
    say(f"integration: {len(used)} frames, {method_name}, tile {tile}, engine {engine_used}")
    integ = Integrator(plans, calib, height, width, channels, cfg, float_scale)
    t0 = time.perf_counter()
    try:
        ir = integ.run(tile, weights, method, table, gpu,
                       progress=lambda f, m: prog(0.2 + 0.78 * f, f"Integrating {m}"),
                       cancel=cancel)
    except KeyboardInterrupt:
        raise Cancelled()
    except MemoryError as exc:
        raise MemoryError(
            f"Fast Engine ran out of memory while integrating {width}x{height} from {len(used)} frames. "
            "Reduce the sequence or resolution, close other applications, or add RAM."
        ) from exc
    finally:
        for frame in frames:
            if frame is not None:
                frame.close()
    timings["integration"] = time.perf_counter() - t0

    master = np.nan_to_num(ir.master, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    anchor_header = dict(frames[anchor].header) if frames[anchor] is not None else {}
    used_paths = [str(frames[i].path) for i in used]
    total_exp = float(sum(frames[i].exposure for i in used))
    samples_total = max(1, ir.samples_total)
    report = {
        "engine": f"Fast Engine {__version__}",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "intermediate_images_written": 0,
        "input": {"frames": len(paths), "opened": len(order), "width": width, "height": height,
                  "bayer_pattern": ref_frame.pattern, "calibration": calib.active},
        "frames_used": len(used),
        "frames_rejected": len(rejected),
        "anchor": str(frames[anchor].path),
        "total_exposure_s": total_exp,
        "timings_s": {**{k: round(v, 3) for k, v in timings.items()},
                      "reconstruct_sum": round(ir.seconds_reconstruct, 3),
                      "reduce_sum": round(ir.seconds_reduce, 3),
                      "total": round(time.perf_counter() - t_start, 3)},
        "integration": {
            "method": method_name, "engine": engine_used, "tile": tile, "tiles": ir.tiles,
            "estimated_bytes": int(estimate), "threads": threads,
            "kappa_low": cfg.kappa_low, "kappa_high": cfg.kappa_high,
            "samples": ir.samples_total, "rejected_low": ir.rejected_low, "rejected_high": ir.rejected_high,
            "rejected_fraction": (ir.rejected_low + ir.rejected_high) / samples_total,
            "winsor_iterations_skipped": ir.winsor_skipped,
            "cosmetic_pixels_replaced": ir.cosmetic_replaced,
            "decoded_pixels": ir.decoded_pixels,
            "overlap_factor": ir.decoded_pixels / max(1, ir.used_pixels),
            "reconstruct_cpu_seconds": round(ir.cpu_seconds_reconstruct, 3),
            "avg_threads_reconstruct": round(ir.cpu_seconds_reconstruct / max(1e-9, ir.seconds_reconstruct), 2),
        },
        "peak_rss_bytes": peak_rss_bytes(),
        "config": cfg.as_dict(),
        "frames": [],
        "rejected": rejected,
    }
    wmap = {i: weights[k] for k, i in enumerate(used)}
    for i in order:
        s = stats.get(i)
        r = regs.get(i)
        row = {"path": str(frames[i].path) if frames[i] else None,
               "status": "used" if i in wmap else "rejected",
               "stars": s.n_stars if s else 0,
               "hfr": None if not s or not np.isfinite(s.hfr) else round(2.0 * s.hfr, 3),
               "eccentricity": None if not s or not np.isfinite(s.ecc) else round(s.ecc, 3),
               "sigma_bg": None if not s or not np.isfinite(s.sigma_bg) else float(s.sigma_bg),
               "inspect_s": round(s.seconds, 4) if s else None}
        if r is not None and r.ok:
            row.update({"rotation_deg": round(math.degrees(r.transform.theta), 4),
                        "shift_px": [round(r.transform.tx, 3), round(r.transform.ty, 3)],
                        "pairs": r.pairs, "rms_px": round(r.rms, 4) if np.isfinite(r.rms) else None,
                        "a": round(r.a, 5), "match": r.method})
        if i in wmap:
            row["weight"] = round(float(wmap[i]), 5)
        report["frames"].append(row)

    result = StackResult(master, ir.coverage, ir.rej_low, ir.rej_high, report, used_paths, rejected,
                         str(frames[anchor].path), anchor_header)
    if output:
        t0 = time.perf_counter()
        report["outputs"] = write_outputs(result, Path(output), overwrite)
        timings["write"] = time.perf_counter() - t0
        report["timings_s"]["write"] = round(timings["write"], 3)
        report["timings_s"]["total"] = round(time.perf_counter() - t_start, 3)
    if report_path:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        tmp = rp.with_suffix(rp.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
        os.replace(tmp, rp)
    prog(1.0, "Done")
    return result
