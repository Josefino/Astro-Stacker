"""Synthetic Seestar-like Bayer sequence with known truth.

Frame i maps to the anchor (frame 0) by q = R(theta_i) p + t_i. Every frame
has: star field with colours, a faint galaxy, sky gradient, transparency
change, read + shot noise, fixed hot pixels; one frame has a satellite trail,
one is blurred and one is clouded (should be rejected by inspection).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

H, W = 1080, 1920
PATTERN = "GRBG"
CFA = {"GRBG": [[1, 0], [2, 1]]}


def truth_transform(i: int):
    theta = math.radians(0.015 * i)          # field rotation
    tx = 1.7 * i + 3.0 * math.sin(i / 5.0)  # drift + periodic error
    ty = -0.9 * i + 1.5 * math.cos(i / 4.0) - 1.5
    return theta, tx, ty


def make_sky(rng, n_stars=1400):
    xs = rng.uniform(-150, W + 150, n_stars)
    ys = rng.uniform(-150, H + 150, n_stars)
    flux = 0.02 * (rng.pareto(1.4, n_stars) + 1.0) ** 1.0 * 40  # total ADU-normalised flux
    flux = np.minimum(flux, 60.0)
    col = rng.uniform(0.6, 1.4, (n_stars, 3))
    col[:, 1] = 1.0
    return xs, ys, flux, col


def render(i, sky, rng, sigma_psf=1.25, transparency=1.0, satellite=False, clouds=False):
    theta, tx, ty = truth_transform(i)
    c, s = math.cos(theta), math.sin(theta)
    xs, ys, flux, col = sky
    # anchor -> frame: p = R^T (q - t)
    px = c * (xs - tx) + s * (ys - ty)
    py = -s * (xs - tx) + c * (ys - ty)
    rgb = np.zeros((3, H, W), dtype=np.float64)
    r = int(math.ceil(4 * sigma_psf)) + 1
    for k in range(len(xs)):
        x0, y0 = px[k], py[k]
        ix, iy = int(round(x0)), int(round(y0))
        if ix < -r or iy < -r or ix > W + r or iy > H + r:
            continue
        ya, yb = max(0, iy - r), min(H, iy + r + 1)
        xa, xb = max(0, ix - r), min(W, ix + r + 1)
        if ya >= yb or xa >= xb:
            continue
        yy, xx = np.mgrid[ya:yb, xa:xb]
        # pixel-integrated gaussian (erf) for realism of undersampled stars
        from scipy.special import erf
        sx = sigma_psf * math.sqrt(2)
        gx = 0.5 * (erf((xx + 0.5 - x0) / sx) - erf((xx - 0.5 - x0) / sx))
        gy = 0.5 * (erf((yy + 0.5 - y0) / sx) - erf((yy - 0.5 - y0) / sx))
        stamp = flux[k] * gx * gy * transparency
        for ch in range(3):
            rgb[ch, ya:yb, xa:xb] += stamp * col[k, ch]
    # galaxy + gradient defined in anchor coordinates
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    qx = c * xx - s * yy + tx
    qy = s * xx + c * yy + ty
    gx, gy = qx - 0.55 * W, qy - 0.5 * H
    ca, sa = math.cos(0.6), math.sin(0.6)
    u = ca * gx + sa * gy
    v = -sa * gx + ca * gy
    gal = 0.012 * np.exp(-np.sqrt((u / 260.0) ** 2 + (v / 110.0) ** 2))
    rgb[0] += gal * 0.9 * transparency
    rgb[1] += gal * transparency
    rgb[2] += gal * 1.2 * transparency
    grad = 1.0 + 0.08 * (xx / W)  # sky gradient in frame coords
    for ch, level in enumerate((0.030, 0.034, 0.027)):
        rgb[ch] += level * grad
    if clouds:
        rgb *= 0.25
        rgb += 0.03
    if satellite:
        # bright line across the frame
        d = np.abs((yy - 0.3 * H) - 0.35 * (xx - 0.1 * W)) / math.hypot(1, 0.35)
        line = 0.08 * np.exp(-0.5 * (d / 1.0) ** 2)
        rgb += line[None]
    cfa = np.array(CFA[PATTERN])
    mosaic = np.empty((H, W))
    for dy in range(2):
        for dx in range(2):
            mosaic[dy::2, dx::2] = rgb[cfa[dy, dx], dy::2, dx::2]
    pedestal = 0.01
    gain = 1.0 / 65535.0 * 4.0  # electrons per normalised unit ~ 16000
    electrons = rng.poisson(np.clip(mosaic, 0, None) / gain) * gain
    noisy = electrons + rng.normal(0, 0.0006, mosaic.shape) + pedestal
    return noisy


def write_sequence(folder: Path, n=40, seed=7):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sky = make_sky(np.random.default_rng(seed + 1))
    hot = (rng.integers(0, H, 300), rng.integers(0, W, 300))
    truth = {}
    for i in range(n):
        transp = 1.0 - 0.15 * rng.random()
        blur = (i == 17)
        noisy = render(i, sky, rng, sigma_psf=3.2 if blur else 1.25, transparency=transp,
                       satellite=(i == 11), clouds=(i == 23))
        noisy[hot] = 0.9
        data = np.clip(np.round(noisy * 65535.0), 0, 65535).astype(np.uint16)
        hdr = fits.Header()
        hdr["BAYERPAT"] = PATTERN
        hdr["EXPTIME"] = 10.0
        hdr["DATE-OBS"] = f"2026-10-26T20:{(i * 10) // 60:02d}:{(i * 10) % 60:02d}.000"
        hdr["OBJECT"] = "SYNTH"
        hdr["INSTRUME"] = "Synthetic S50"
        fits.PrimaryHDU(data, header=hdr).writeto(folder / f"Light_{i:04d}.fit", overwrite=True)
        truth[f"Light_{i:04d}.fit"] = {"transform": truth_transform(i), "transparency": transp,
                                       "blur": blur, "satellite": i == 11, "clouds": i == 23}
    (folder / "truth.json").write_text(json.dumps(truth, indent=1))
    np.save(folder.parent / (folder.name + "_hot.npy"), np.array(hot))
    return truth


if __name__ == "__main__":
    out = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    write_sequence(out, n)
    print("written", out)
