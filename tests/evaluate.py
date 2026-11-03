"""Quality checks of a master produced from tests/synth.py data."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import synth  # noqa: E402
from fast_engine import kernels as K  # noqa: E402
from fast_engine.vng_unrolled import vng_unrolled  # noqa: E402


def to_anchor(xs, ys, anchor_i):
    th, tx, ty = synth.truth_transform(anchor_i)
    c, s = math.cos(th), math.sin(th)
    return c * (xs - tx) + s * (ys - ty), -s * (xs - tx) + c * (ys - ty)


def measure(img, x, y, r=6, ann=(10, 14)):
    h, w = img.shape
    ix, iy = int(round(x)), int(round(y))
    if ix < 20 or iy < 20 or ix > w - 21 or iy > h - 21:
        return None
    yy, xx = np.mgrid[iy - 16:iy + 17, ix - 16:ix + 17]
    cut = img[iy - 16:iy + 17, ix - 16:ix + 17].astype(np.float64)
    d = np.hypot(xx - x, yy - y)
    bg = np.median(cut[(d >= ann[0]) & (d <= ann[1])])
    m = d <= r
    f = cut[m] - bg
    flux = f.sum()
    if flux <= 0:
        return None
    cx = (f * xx[m]).sum() / flux
    cy = (f * yy[m]).sum() / flux
    fp = np.clip(f, 0, None)
    sp = fp.sum()
    mxx = (fp * (xx[m] - cx) ** 2).sum() / sp
    myy = (fp * (yy[m] - cy) ** 2).sum() / sp
    fwhm = 2.3548 * math.sqrt(max(1e-9, 0.5 * (mxx + myy)))
    return flux, cx, cy, fwhm


def bg_noise(img, mask, win=33, n=60, rng=None):
    rng = rng or np.random.default_rng(0)
    h, w = img.shape
    vals = []
    tries = 0
    while len(vals) < n and tries < 5000:
        tries += 1
        y = rng.integers(30, h - win - 30)
        x = rng.integers(30, w - win - 30)
        if mask[y:y + win, x:x + win].any():
            continue
        cut = img[y:y + win, x:x + win].astype(np.float64)
        yy, xx = np.mgrid[0:win, 0:win]
        A = np.c_[np.ones(win * win), xx.ravel(), yy.ravel()]
        coef, *_ = np.linalg.lstsq(A, cut.ravel(), rcond=None)
        res = cut.ravel() - A @ coef
        vals.append(1.4826 * np.median(np.abs(res - np.median(res))))
    return float(np.median(vals))


def main(data_dir: str, master_path: str, report_path: str, seed: str = "7"):
    data_dir = Path(data_dir)
    rep = json.load(open(report_path))
    anchor_name = Path(rep["anchor"]).name
    anchor_i = int(anchor_name.split("_")[1].split(".")[0])
    master = fits.getdata(master_path).astype(np.float32)
    n_used = rep["frames_used"]

    xs, ys, flux, col = synth.make_sky(np.random.default_rng(int(seed) + 1))
    ax, ay = to_anchor(xs, ys, anchor_i)
    h, w = master.shape[1:]
    # isolated, unsaturated, measurable stars well inside the frame
    pts = np.c_[ax, ay]
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    dnn, _ = tree.query(pts, k=2)
    sel = (dnn[:, 1] > 18) & (flux > 1.0) & (flux < 15.0) & (ax > 40) & (ay > 40) & (ax < w - 40) & (ay < h - 40)
    # avoid the galaxy region
    sel &= np.hypot(xs - 0.55 * synth.W, ys - 0.5 * synth.H) > 450
    idx = np.nonzero(sel)[0]

    # single anchor frame, demosaiced with the same VNG (no warp) for reference
    raw = fits.getdata(data_dir / anchor_name).astype(np.float32) / 65535.0
    cfa = np.array(synth.CFA[synth.PATTERN], dtype=np.int64)
    single = np.empty((3,) + raw.shape, np.float32)
    vng_unrolled(raw, cfa, single)

    rows = []
    for k in idx:
        mm = measure(master[1], ax[k], ay[k])
        ms = measure(single[1], ax[k], ay[k])
        if mm is None or ms is None:
            continue
        mr = measure(master[0], ax[k], ay[k])
        mb = measure(master[2], ax[k], ay[k])
        if mr is None or mb is None:
            continue
        rows.append((k, mm, ms, mr[0] / mm[0], mb[0] / mm[0]))
    fw_m = np.array([r[1][3] for r in rows])
    fw_s = np.array([r[2][3] for r in rows])
    dx = np.array([r[1][1] - ax[r[0]] for r in rows])
    dy = np.array([r[1][2] - ay[r[0]] for r in rows])
    rg = np.array([r[3] / col[r[0], 0] for r in rows])
    bg_ = np.array([r[4] / col[r[0], 2] for r in rows])
    fl = np.array([r[1][0] / flux[r[0]] for r in rows])

    # noise: mask stars, galaxy and frame edges
    mask = np.zeros((h, w), bool)
    for x, y, f in zip(ax, ay, flux):
        if -20 < x < w + 20 and -20 < y < h + 20:
            rr = int(6 + 3 * math.log10(max(f, 0.1) * 10))
            mask[max(0, int(y) - rr):int(y) + rr + 1, max(0, int(x) - rr):int(x) + rr + 1] = True
    gx, gy = to_anchor(np.array([0.55 * synth.W]), np.array([0.5 * synth.H]), anchor_i)
    yy, xx = np.mgrid[0:h, 0:w]
    mask |= np.hypot(xx - gx[0], yy - gy[0]) < 700
    n_master = bg_noise(master[1], mask)
    n_single = bg_noise(single[1], mask)

    # satellite trail from frame 11, mapped into anchor coordinates
    th, tx, ty = synth.truth_transform(11)
    c, s = math.cos(th), math.sin(th)
    t_x = np.linspace(50, synth.W - 50, 400)
    t_y = 0.3 * synth.H + 0.35 * (t_x - 0.1 * synth.W)
    keep = (t_y > 50) & (t_y < synth.H - 50)
    qx, qy = c * t_x[keep] - s * t_y[keep] + tx, s * t_x[keep] + c * t_y[keep] + ty
    lx, ly = to_anchor(qx, qy, anchor_i)
    on, off = [], []
    for x, y in zip(lx, ly):
        ix, iy = int(round(x)), int(round(y))
        if 10 < ix < w - 10 and 10 < iy < h - 10 and not mask[iy, ix]:
            on.append(master[1, iy, ix])
            off.append(0.5 * (master[1, iy + 6, ix] + master[1, iy - 6, ix]))
    trail_excess = (np.mean(on) - np.mean(off)) / n_master if on else float("nan")

    out = {
        "stars_measured": len(rows),
        "fwhm_master_median": float(np.median(fw_m)),
        "fwhm_single_anchor_median": float(np.median(fw_s)),
        "fwhm_ratio_master_over_single": float(np.median(fw_m / fw_s)),
        "centroid_bias_px": [float(np.median(dx)), float(np.median(dy))],
        "centroid_rms_px": float(np.sqrt(np.mean(dx ** 2 + dy ** 2))),
        "R/G_vs_truth": float(np.median(rg)),
        "B/G_vs_truth": float(np.median(bg_)),
        "flux_scatter_rel": float(1.4826 * np.median(np.abs(fl / np.median(fl) - 1))),
        "noise_master": n_master,
        "noise_single": n_single,
        "noise_ratio": n_master / n_single,
        "noise_ratio_ideal_1_over_sqrtN": 1.0 / math.sqrt(n_used),
        "trail_excess_sigma": trail_excess,
        "trail_samples": len(on),
        "rejected_fraction": rep["integration"]["rejected_fraction"],
    }
    print(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    main(*sys.argv[1:5])
