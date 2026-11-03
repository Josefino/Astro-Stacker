"""Numba kernels: decoding, CFA inspection, cosmetic cleaning, VNG and warp.

All kernels release the GIL (nogil=True) so that the Python thread pool in
integration.py runs them truly in parallel, one frame per worker.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

JIT = dict(cache=True, nogil=True, error_model="numpy")

# --------------------------------------------------------------------------
# Decoding (big-endian FITS bytes -> normalised, calibrated float32)
# --------------------------------------------------------------------------


@njit(inline="always", **JIT)
def _decode_px(src, mode, y, x, bscale, bzero, noff, nscale):
    if mode == 1:  # int16 big-endian
        b = x * 2
        v = (np.int32(src[y, b]) << 8) | np.int32(src[y, b + 1])
        if v >= 32768:
            v -= 65536
        phys = v * bscale + bzero
    elif mode == 0:  # uint8
        phys = np.float64(src[y, x]) * bscale + bzero
    elif mode == 2:  # int32 big-endian
        b = x * 4
        u = (np.int64(src[y, b]) << 24) | (np.int64(src[y, b + 1]) << 16) | (np.int64(src[y, b + 2]) << 8) | np.int64(src[y, b + 3])
        if u >= 2147483648:
            u -= 4294967296
        phys = u * bscale + bzero
    else:  # float32 / float64 handled through the view path
        phys = 0.0
    return (phys - noff) * nscale


@njit(**JIT)
def decode_bytes(src, mode, bscale, bzero, noff, nscale, sub, mul, gy0, gx0, out):
    """Decode a raw byte ROI into out[rh, rw] (float32), with calibration.

    sub/mul are full-frame calibration arrays (or empty); gy0/gx0 is the ROI
    origin in frame coordinates.
    """
    rh, rw = out.shape
    has_sub = sub.shape[0] > 0
    has_mul = mul.shape[0] > 0
    if mode == 3 or mode == 4:
        bpp = 4 if mode == 3 else 8
        tmp = np.empty(rw, dtype=np.uint32)
        ftmp = tmp.view(np.float32)
        tmp64 = np.empty(rw, dtype=np.uint64)
        ftmp64 = tmp64.view(np.float64)
        for y in range(rh):
            for x in range(rw):
                b = x * bpp
                if mode == 3:
                    tmp[x] = (np.uint32(src[y, b]) << 24) | (np.uint32(src[y, b + 1]) << 16) | (np.uint32(src[y, b + 2]) << 8) | np.uint32(src[y, b + 3])
                else:
                    acc = np.uint64(0)
                    for k in range(8):
                        acc = (acc << np.uint64(8)) | np.uint64(src[y, b + k])
                    tmp64[x] = acc
            for x in range(rw):
                raw = np.float64(ftmp[x]) if mode == 3 else ftmp64[x]
                if raw != raw:
                    raw = 0.0
                v = ((raw * bscale + bzero) - noff) * nscale
                if has_sub:
                    v -= sub[gy0 + y, gx0 + x]
                if has_mul:
                    v *= mul[gy0 + y, gx0 + x]
                out[y, x] = v
        return
    for y in range(rh):
        for x in range(rw):
            v = _decode_px(src, mode, y, x, bscale, bzero, noff, nscale)
            if has_sub:
                v -= sub[gy0 + y, gx0 + x]
            if has_mul:
                v *= mul[gy0 + y, gx0 + x]
            out[y, x] = v


@njit(**JIT)
def decode_float(src, scale, sub, mul, gy0, gx0, out):
    """Fallback path for frames astropy already decoded (compressed FITS)."""
    rh, rw = out.shape
    has_sub = sub.shape[0] > 0
    has_mul = mul.shape[0] > 0
    for y in range(rh):
        for x in range(rw):
            v = np.float64(src[y, x])
            if v != v:
                v = 0.0
            v *= scale
            if has_sub:
                v -= sub[gy0 + y, gx0 + x]
            if has_mul:
                v *= mul[gy0 + y, gx0 + x]
            out[y, x] = v


# --------------------------------------------------------------------------
# Inspection on CFA superpixels (no demosaicing)
# --------------------------------------------------------------------------


@njit(**JIT)
def superpixel_planes(cfa_full, cfa, is_bayer, out_r, out_g, out_b):
    """2x2 superpixels: R, (G1+G2)/2, B. Mono: mean of four into out_g."""
    hh, ww = out_g.shape
    for y in range(hh):
        for x in range(ww):
            y2 = 2 * y
            x2 = 2 * x
            if not is_bayer:
                out_g[y, x] = 0.25 * (cfa_full[y2, x2] + cfa_full[y2, x2 + 1] + cfa_full[y2 + 1, x2] + cfa_full[y2 + 1, x2 + 1])
                continue
            g = 0.0
            for dy in range(2):
                for dx in range(2):
                    c = cfa[dy, dx]
                    v = cfa_full[y2 + dy, x2 + dx]
                    if c == 0:
                        out_r[y, x] = v
                    elif c == 2:
                        out_b[y, x] = v
                    else:
                        g += v
            out_g[y, x] = 0.5 * g


@njit(**JIT)
def grid_stats(plane, ncell, nsamp, med_out, sig_out):
    """Median and 1.4826*MAD per cell of an ncell x ncell grid, from at most
    nsamp x nsamp samples per cell (bounded cost per frame)."""
    h, w = plane.shape
    buf = np.empty(nsamp * nsamp, dtype=np.float64)
    for cy in range(ncell):
        y0 = cy * h // ncell
        y1 = (cy + 1) * h // ncell
        sy = max(1, (y1 - y0) // nsamp)
        for cx in range(ncell):
            x0 = cx * w // ncell
            x1 = (cx + 1) * w // ncell
            sx = max(1, (x1 - x0) // nsamp)
            n = 0
            yy = y0 + sy // 2
            while yy < y1 and n < nsamp * nsamp:
                xx = x0 + sx // 2
                while xx < x1 and n < nsamp * nsamp:
                    buf[n] = plane[yy, xx]
                    n += 1
                    xx += sx
                yy += sy
            if n == 0:
                med_out[cy, cx] = 0.0
                sig_out[cy, cx] = 0.0
                continue
            s = np.sort(buf[:n])
            med = 0.5 * (s[(n - 1) // 2] + s[n // 2])
            for i in range(n):
                s[i] = abs(s[i] - med)
            d = np.sort(s)
            med_out[cy, cx] = med
            sig_out[cy, cx] = 1.4826 * 0.5 * (d[(n - 1) // 2] + d[n // 2])


@njit(inline="always", **JIT)
def _bg_at(bgcells, ncell, h, w, y, x):
    """Bilinear interpolation of the cell-median background grid."""
    fy = (y + 0.5) * ncell / h - 0.5
    fx = (x + 0.5) * ncell / w - 0.5
    if fy < 0.0:
        fy = 0.0
    if fx < 0.0:
        fx = 0.0
    if fy > ncell - 1.0:
        fy = ncell - 1.0
    if fx > ncell - 1.0:
        fx = ncell - 1.0
    iy = min(int(fy), ncell - 2)
    ix = min(int(fx), ncell - 2)
    ty = fy - iy
    tx = fx - ix
    return ((1 - ty) * ((1 - tx) * bgcells[iy, ix] + tx * bgcells[iy, ix + 1])
            + ty * ((1 - tx) * bgcells[iy + 1, ix] + tx * bgcells[iy + 1, ix + 1]))


@njit(**JIT)
def find_stars(plane, bgcells, sigma, k_detect, margin, radius, sat_level, max_out, out):
    """Detect and measure stars on the green superpixel plane.

    out[:, :] columns: x, y, flux, hfr, ecc, peak, saturated
    Returns the number of rows written.
    """
    h, w = plane.shape
    ncell = bgcells.shape[0]
    thr_sigma = k_detect * sigma
    support_sigma = 2.0 * sigma
    n = 0
    r2max = radius * radius
    for y in range(margin, h - margin):
        for x in range(margin, w - margin):
            v = plane[y, x]
            bg = _bg_at(bgcells, ncell, h, w, y, x)
            if v - bg <= thr_sigma:
                continue
            # strict local maximum with deterministic tie-breaking
            ismax = True
            support = 0
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    if dy == 0 and dx == 0:
                        continue
                    u = plane[y + dy, x + dx]
                    if u > v or (u == v and (dy < 0 or (dy == 0 and dx < 0))):
                        ismax = False
                    if u - bg > support_sigma:
                        support += 1
            if not ismax or support < 2:
                continue
            # first moments
            sw = 0.0
            sx = 0.0
            sy = 0.0
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if dy * dy + dx * dx > r2max:
                        continue
                    f = plane[y + dy, x + dx] - bg
                    if f <= 0.0:
                        continue
                    sw += f
                    sx += f * dx
                    sy += f * dy
            if sw <= 0.0:
                continue
            cx = sx / sw
            cy = sy / sw
            # second moments + half-flux radius (flux weighted mean radius)
            mxx = 0.0
            myy = 0.0
            mxy = 0.0
            hr = 0.0
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if dy * dy + dx * dx > r2max:
                        continue
                    f = plane[y + dy, x + dx] - bg
                    if f <= 0.0:
                        continue
                    ex = dx - cx
                    ey = dy - cy
                    mxx += f * ex * ex
                    myy += f * ey * ey
                    mxy += f * ex * ey
                    hr += f * math.sqrt(ex * ex + ey * ey)
            mxx /= sw
            myy /= sw
            mxy /= sw
            tr = 0.5 * (mxx + myy)
            det = math.sqrt(max(0.0, 0.25 * (mxx - myy) * (mxx - myy) + mxy * mxy))
            lmax = tr + det
            lmin = tr - det
            ecc = math.sqrt(max(0.0, 1.0 - lmin / lmax)) if lmax > 0 else 1.0
            if n < max_out:
                out[n, 0] = x + cx
                out[n, 1] = y + cy
                out[n, 2] = sw
                out[n, 3] = hr / sw
                out[n, 4] = ecc
                out[n, 5] = v - bg
                out[n, 6] = 1.0 if v >= sat_level else 0.0
                n += 1
    return n


# --------------------------------------------------------------------------
# Reconstruction: cosmetic CFA cleaning -> VNG -> Keys warp, one pass per ROI
# --------------------------------------------------------------------------


@njit(inline="always", **JIT)
def _median_small(buf, n):
    # insertion sort, n <= 8
    for i in range(1, n):
        key = buf[i]
        j = i - 1
        while j >= 0 and buf[j] > key:
            buf[j + 1] = buf[j]
            j -= 1
        buf[j + 1] = key
    return 0.5 * (buf[(n - 1) // 2] + buf[n // 2])


@njit(**JIT)
def cosmetic_clean(src, dst, step, sigma_pix, k_sigma):
    """Replace isolated hot/cold pixels by the median of the 8 same-colour
    neighbours. A pixel is only replaced when it exceeds the median by
    k_sigma and none of its orthogonal neighbours supports it (protects
    undersampled star cores). step=2 for Bayer, 1 for mono."""
    rh, rw = src.shape
    ring = np.empty(8, dtype=np.float64)
    dev = np.empty(8, dtype=np.float64)
    base = np.empty(3, dtype=np.float64)
    m = max(2 * step, 3)
    for y in range(rh):
        for x in range(rw):
            dst[y, x] = src[y, x]
    replaced = 0
    for y in range(m, rh - m):
        for x in range(m, rw - m):
            v = src[y, x]
            k = 0
            rmin = 1e300
            rmax = -1e300
            for dy in (-step, 0, step):
                for dx in (-step, 0, step):
                    if dy == 0 and dx == 0:
                        continue
                    u = src[y + dy, x + dx]
                    ring[k] = u
                    if u < rmin:
                        rmin = u
                    if u > rmax:
                        rmax = u
                    k += 1
            # exact pre-filter: the median lies within [min, max] of the ring
            # and sigma >= sigma_pix, so no replacement is possible here
            lim = k_sigma * sigma_pix
            if v <= rmin + lim and v >= rmax - lim:
                continue
            med = _median_small(ring, 8)
            for i in range(8):
                dev[i] = abs(ring[i] - med)
            mad = _median_small(dev, 8)
            s = max(1.4826 * mad, sigma_pix)
            diff = v - med
            if abs(diff) <= k_sigma * s:
                continue
            # support test on the four orthogonal neighbours
            need = max(3.0 * sigma_pix, 0.05 * abs(diff))
            supported = 0
            for o in range(4):
                oy = (-1, 1, 0, 0)[o]
                ox = (0, 0, -1, 1)[o]
                ny = y + oy
                nx = x + ox
                # baseline of that neighbour from its own colour, pointing away
                base[0] = src[ny + 2 * ox, nx + 2 * oy]
                base[1] = src[ny - 2 * ox, nx - 2 * oy]
                base[2] = src[ny + 2 * oy, nx + 2 * ox]
                b0 = base[0]
                b1 = base[1]
                b2 = base[2]
                bmed = max(min(b0, b1), min(max(b0, b1), b2))
                if diff > 0:
                    if src[ny, nx] - bmed > need:
                        supported += 1
                else:
                    if bmed - src[ny, nx] > need:
                        supported += 1
            if supported >= 2:
                continue
            dst[y, x] = med
            replaced += 1
    return replaced


@njit(**JIT)
def _vng_border(cfa_img, cfa, rgb, y, x):
    rh, rw = cfa_img.shape
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    n0 = 0
    n1 = 0
    n2 = 0
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            yy = min(max(y + dy, 0), rh - 1)
            xx = min(max(x + dx, 0), rw - 1)
            c = cfa[yy & 1, xx & 1]
            v = cfa_img[yy, xx]
            if c == 0:
                s0 += v
                n0 += 1
            elif c == 1:
                s1 += v
                n1 += 1
            else:
                s2 += v
                n2 += 1
    c0 = cfa[y & 1, x & 1]
    v = cfa_img[y, x]
    rgb[0, y, x] = v if c0 == 0 else (s0 / n0 if n0 else v)
    rgb[1, y, x] = v if c0 == 1 else (s1 / n1 if n1 else v)
    rgb[2, y, x] = v if c0 == 2 else (s2 / n2 if n2 else v)


@njit(**JIT)
def vng_demosaic(cfa_img, cfa, gpairs, regions, rgb):
    """Threshold-based Variable Number of Gradients (Chang, Cheung, Pan 1999).

    gpairs[d, k] = (ay, ax, by, bx, weight) - same-colour pixel pairs whose
    absolute difference forms the gradient in direction d.
    regions[d, k] = (oy, ox) - neighbourhood whose colour averages are used
    when direction d is selected.
    Directions with g <= min(g) + max(g)/2 are selected; missing colours are
    the centre value plus the mean colour difference over those directions.
    Offsets, colours and normalisations are pre-tabulated per Bayer phase so
    the inner loop only does loads, abs and adds.
    """
    rh, rw = cfa_img.shape
    ndir = gpairs.shape[0]
    npair = gpairs.shape[1]
    nreg = regions.shape[1]
    # linear offsets
    ga = np.empty((ndir, npair), dtype=np.int64)
    gb = np.empty((ndir, npair), dtype=np.int64)
    gw = np.empty((ndir, npair), dtype=np.float64)
    gn = np.zeros(ndir, dtype=np.int64)
    for d in range(ndir):
        for k in range(npair):
            if gpairs[d, k, 4] != 0.0:
                j = gn[d]
                ga[d, j] = int(gpairs[d, k, 0]) * rw + int(gpairs[d, k, 1])
                gb[d, j] = int(gpairs[d, k, 2]) * rw + int(gpairs[d, k, 3])
                gw[d, j] = gpairs[d, k, 4]
                gn[d] += 1
    # per phase, direction and colour: linear offsets of the region pixels
    rofs = np.zeros((4, ndir, 3, nreg + 1), dtype=np.int64)
    rcnt = np.zeros((4, ndir, 3), dtype=np.int64)
    rinv = np.zeros((4, ndir, 3), dtype=np.float64)
    rvalid = np.ones((4, ndir), dtype=np.bool_)
    for ph in range(4):
        py = ph >> 1
        px = ph & 1
        c0 = cfa[py, px]
        for d in range(ndir):
            rofs[ph, d, c0, 0] = 0
            rcnt[ph, d, c0] = 1
            for k in range(nreg):
                oy = regions[d, k, 0]
                ox = regions[d, k, 1]
                c = cfa[(py + oy) & 1, (px + ox) & 1]
                rofs[ph, d, c, rcnt[ph, d, c]] = oy * rw + ox
                rcnt[ph, d, c] += 1
            for c in range(3):
                if rcnt[ph, d, c] == 0:
                    rvalid[ph, d] = False
                else:
                    rinv[ph, d, c] = 1.0 / rcnt[ph, d, c]
    f = cfa_img.ravel()
    grads = np.empty(ndir, dtype=np.float64)
    for y in range(rh):
        for x in range(rw):
            if y < 2 or x < 2 or y >= rh - 2 or x >= rw - 2:
                _vng_border(cfa_img, cfa, rgb, y, x)
    for y in range(2, rh - 2):
        for x in range(2, rw - 2):
            i = y * rw + x
            ph = ((y & 1) << 1) | (x & 1)
            c0 = cfa[y & 1, x & 1]
            v = f[i]
            gmin = 1e300
            gmax = 0.0
            for d in range(ndir):
                g = 0.0
                for k in range(gn[d]):
                    g += gw[d, k] * abs(f[i + ga[d, k]] - f[i + gb[d, k]])
                grads[d] = g
                if g < gmin:
                    gmin = g
                if g > gmax:
                    gmax = g
            thr = gmin + 0.5 * gmax
            t0 = 0.0
            t1 = 0.0
            t2 = 0.0
            nsel = 0
            for d in range(ndir):
                if grads[d] > thr or not rvalid[ph, d]:
                    continue
                a0 = 0.0
                for k in range(rcnt[ph, d, 0]):
                    a0 += f[i + rofs[ph, d, 0, k]]
                a1 = 0.0
                for k in range(rcnt[ph, d, 1]):
                    a1 += f[i + rofs[ph, d, 1, k]]
                a2 = 0.0
                for k in range(rcnt[ph, d, 2]):
                    a2 += f[i + rofs[ph, d, 2, k]]
                t0 += a0 * rinv[ph, d, 0]
                t1 += a1 * rinv[ph, d, 1]
                t2 += a2 * rinv[ph, d, 2]
                nsel += 1
            if nsel == 0:
                rgb[0, y, x] = v
                rgb[1, y, x] = v
                rgb[2, y, x] = v
                continue
            tc = t0 if c0 == 0 else (t1 if c0 == 1 else t2)
            inv = 1.0 / nsel
            rgb[0, y, x] = v if c0 == 0 else v + (t0 - tc) * inv
            rgb[1, y, x] = v if c0 == 1 else v + (t1 - tc) * inv
            rgb[2, y, x] = v if c0 == 2 else v + (t2 - tc) * inv


@njit(inline="always", **JIT)
def _keys(s):
    s = abs(s)
    if s <= 1.0:
        return (1.5 * s - 2.5) * s * s + 1.0
    if s < 2.0:
        return ((-0.5 * s + 2.5) * s - 4.0) * s + 2.0
    return 0.0


@njit(**JIT)
def warp_keys(img, nch, m00, m01, m10, m11, c0, c1, ry0, rx0, src_h, src_w,
              ty0, tx0, a, bvec, out):
    """Keys bicubic (a = -1/2) resampling of img[nch, rh, rw] (ROI with origin
    ry0, rx0 in frame coordinates) onto the output tile out[nch, th, tw].

    Source position p = M q + c for output pixel q = (x, y). Samples whose
    4x4 support leaves the frame are written as NaN (excluded from stats).
    Photometric normalisation y = a * v + b[ch] is applied here.
    """
    _, th, tw = out.shape
    rh = img.shape[1]
    rw = img.shape[2]
    wx = np.empty(4, dtype=np.float64)
    wy = np.empty(4, dtype=np.float64)
    nan = np.float32(np.nan)
    valid = 0
    for oy in range(th):
        qy = ty0 + oy
        for ox in range(tw):
            qx = tx0 + ox
            px = m00 * qx + m01 * qy + c0
            py = m10 * qx + m11 * qy + c1
            ix = int(math.floor(px))
            iy = int(math.floor(py))
            if ix - 1 < 0 or iy - 1 < 0 or ix + 2 > src_w - 1 or iy + 2 > src_h - 1:
                for ch in range(nch):
                    out[ch, oy, ox] = nan
                continue
            lx = ix - 1 - rx0
            ly = iy - 1 - ry0
            if lx < 0 or ly < 0 or lx + 3 >= rw or ly + 3 >= rh:
                for ch in range(nch):
                    out[ch, oy, ox] = nan
                continue
            fx = px - ix
            fy = py - iy
            wx[0] = _keys(1.0 + fx)
            wx[1] = _keys(fx)
            wx[2] = _keys(1.0 - fx)
            wx[3] = _keys(2.0 - fx)
            wy[0] = _keys(1.0 + fy)
            wy[1] = _keys(fy)
            wy[2] = _keys(1.0 - fy)
            wy[3] = _keys(2.0 - fy)
            for ch in range(nch):
                acc = 0.0
                for j in range(4):
                    row = 0.0
                    for i in range(4):
                        row += wx[i] * img[ch, ly + j, lx + i]
                    acc += wy[j] * row
                out[ch, oy, ox] = a * acc + bvec[ch]
            valid += 1
    return valid


def vng_tables():
    """Gradient pairs and neighbourhood regions for the 8 VNG directions."""
    dirs = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    gpairs = np.zeros((8, 6, 5), dtype=np.float64)
    regions = np.zeros((8, 8, 2), dtype=np.int64)
    for di, (dy, dx) in enumerate(dirs):
        d = np.array([dy, dx])
        if dy == 0 or dx == 0:
            u = np.array([dx, dy])  # perpendicular
            pairs = [(-d, d, 1.0), (0 * d, 2 * d, 1.0),
                     (-d + u, d + u, 0.5), (-d - u, d - u, 0.5),
                     (u, 2 * d + u, 0.5), (-u, 2 * d - u, 0.5)]
        else:
            e1 = np.array([dy, 0])
            e2 = np.array([0, dx])
            s = 4.0 / 3.0  # same total weight as the axis directions
            pairs = [(-d, d, 1.0 * s), (0 * d, 2 * d, 1.0 * s),
                     (-e2, 2 * d - e2, 0.5 * s), (-e1, 2 * d - e1, 0.5 * s)]
        for k, (p, q, w) in enumerate(pairs):
            gpairs[di, k] = (p[0], p[1], q[0], q[1], w)
        cand = []
        dn = math.hypot(dy, dx)
        for oy in range(-2, 3):
            for ox in range(-2, 3):
                if oy == 0 and ox == 0:
                    continue
                cosang = (oy * dy + ox * dx) / (math.hypot(oy, ox) * dn)
                if cosang >= math.cos(math.radians(45.0)) - 1e-9:
                    cand.append((oy, ox))
        assert len(cand) == 8, (di, cand)
        regions[di] = np.array(cand)
    return gpairs, regions
