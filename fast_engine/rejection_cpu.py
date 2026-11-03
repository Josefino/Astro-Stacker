"""Pixel rejection and weighted averaging on the CPU (R6 in the report).

* Winsorized sigma clipping with a fixed-point certificate: when the median
  ranks sit inside the clipping bounds and both bounds are farther from the
  centre than the upper MAD rank, another iteration cannot change the median
  or MAD, so it is skipped with a bit-identical result.
* Generalized ESD (Rosner 1983) in O(n log n): one sort, two pointers and
  running sums centred on the median, critical values tabulated once.
* Compensated (Neumaier) weighted mean in float64.

Samples are stored per frame [N, C, th, tw]; the kernel transposes blocks of
32 pixels into a small buffer so statistics read contiguous memory.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

METHOD_MEAN = 0
METHOD_WINSOR = 1
METHOD_ESD = 2
BLOCK = 32


def esd_table(n_max: int, alpha: float, max_frac: float) -> np.ndarray:
    """lam[n, l] critical values of the generalized ESD test (l = 1..L(n))."""
    from scipy.stats import t as student_t

    l_max = max(1, int(max_frac * n_max))
    table = np.full((n_max + 1, l_max + 1), np.inf)
    for n in range(5, n_max + 1):
        lim = min(int(max_frac * n), n - 2)
        if lim < 1:
            continue
        ls = np.arange(1, lim + 1)
        p = 1.0 - alpha / (2.0 * (n - ls + 1))
        df = n - ls - 1
        tv = student_t.ppf(p, df)
        table[n, 1:lim + 1] = (n - ls) * tv / np.sqrt((df + tv * tv) * (n - ls + 1))
    return table


SMALL_SORT = 64


@njit(inline="always", cache=True, nogil=True)
def _sorted_copy(v, n, z):
    """z[:n] = sorted(v[:n]); insertion sort for small stacks (faster than a
    general sort below ~64 samples), library quicksort above."""
    if n <= SMALL_SORT:
        for k in range(n):
            key = v[k]
            j = k - 1
            while j >= 0 and z[j] > key:
                z[j + 1] = z[j]
                j -= 1
            z[j + 1] = key
    else:
        for k in range(n):
            z[k] = v[k]
        z[:n].sort()


@njit(inline="always", cache=True, nogil=True)
def _argsorted_copy(v, n, z, order):
    """z[:n] = sorted values, order[:n] = their source indices."""
    if n <= SMALL_SORT:
        for k in range(n):
            key = v[k]
            j = k - 1
            while j >= 0 and z[j] > key:
                z[j + 1] = z[j]
                order[j + 1] = order[j]
                j -= 1
            z[j + 1] = key
            order[j + 1] = k
    else:
        idx = np.argsort(v[:n])
        for k in range(n):
            order[k] = idx[k]
            z[k] = v[idx[k]]


@njit(inline="always", cache=True, nogil=True)
def _median_sorted(z, n):
    return 0.5 * (z[(n - 1) // 2] + z[n // 2])


@njit(inline="always", cache=True, nogil=True)
def _mad_sorted(z, n, c):
    """Median absolute deviation of sorted z around c by a two-sided merge.
    Returns (mad, upper_rank_value)."""
    lo = 0
    hi = n
    while lo < hi:  # first index with z >= c
        mid = (lo + hi) // 2
        if z[mid] < c:
            lo = mid + 1
        else:
            hi = mid
    i = lo - 1
    j = lo
    r1 = (n - 1) // 2
    r2 = n // 2
    d1 = 0.0
    d2 = 0.0
    for r in range(r2 + 1):
        if i >= 0 and (j >= n or c - z[i] <= z[j] - c):
            d = c - z[i]
            i -= 1
        else:
            d = z[j] - c
            j += 1
        if r == r1:
            d1 = d
        if r == r2:
            d2 = d
    return 0.5 * (d1 + d2), d2


@njit(cache=True, nogil=True)
def _winsor_bounds(z, n, kl, kh, max_iter, stats):
    """z: sorted copy (modified in place). stats[0] counts skipped iterations."""
    lo_b = -np.inf
    hi_b = np.inf
    for it in range(max_iter):
        c = _median_sorted(z, n)
        mad, mad_hi = _mad_sorted(z, n, c)
        s = 1.4826 * mad
        if s < 1e-6:
            s = 1e-6
        lo_b = c - kl * s
        hi_b = c + kh * s
        # fixed-point certificate
        if (z[(n - 1) // 2] >= lo_b and z[n // 2] <= hi_b
                and c - lo_b >= mad_hi and hi_b - c >= mad_hi):
            stats[0] += max_iter - 1 - it
            break
        if it == max_iter - 1:
            break
        for k in range(n):
            if z[k] < lo_b:
                z[k] = lo_b
            elif z[k] > hi_b:
                z[k] = hi_b
            else:
                pass
    return lo_b, hi_b


@njit(cache=True, nogil=True)
def _neumaier_add(s, comp, x):
    t = s + x
    if abs(s) >= abs(x):
        comp += (s - t) + x
    else:
        comp += (x - t) + s
    return t, comp


@njit(parallel=True, cache=True, nogil=True)
def reduce_tile(samples, weights, method, kl, kh, max_iter, table, max_frac,
                out, rej_lo, rej_hi, cov, cov_channel):
    """samples[N, C, th, tw] float32 (NaN = no sample) -> out[C, th, tw].

    Returns per-row counters [rows, 4]: rejected low, rejected high,
    valid samples, skipped winsor iterations.
    """
    n_frames, nch, th, tw = samples.shape
    rows = nch * th
    counters = np.zeros((rows, 4), dtype=np.int64)
    lmax_tab = table.shape[1] - 1
    for row in prange(rows):
        ch = row // th
        y = row % th
        buf = np.empty((BLOCK, n_frames), dtype=np.float32)
        v = np.empty(n_frames, dtype=np.float64)
        w = np.empty(n_frames, dtype=np.float64)
        z = np.empty(n_frames, dtype=np.float64)
        order = np.empty(n_frames, dtype=np.int64)
        stats = np.zeros(1, dtype=np.int64)
        for x0 in range(0, tw, BLOCK):
            bw = min(BLOCK, tw - x0)
            for i in range(n_frames):
                for xx in range(bw):
                    buf[xx, i] = samples[i, ch, y, x0 + xx]
            for xx in range(bw):
                x = x0 + xx
                n = 0
                for i in range(n_frames):
                    val = buf[xx, i]
                    if val == val:
                        v[n] = val
                        w[n] = weights[i]
                        n += 1
                if ch == cov_channel:
                    cov[y, x] = min(n, 65535)
                counters[row, 2] += n
                if n == 0:
                    out[ch, y, x] = np.nan
                    rej_lo[ch, y, x] = 0
                    rej_hi[ch, y, x] = 0
                    continue
                nlo = 0
                nhi = 0
                s = 0.0
                comp = 0.0
                ws = 0.0
                if method == 0 or n < 5:
                    for k in range(n):
                        s, comp = _neumaier_add(s, comp, w[k] * v[k])
                        ws += w[k]
                elif method == 1:
                    _sorted_copy(v, n, z)
                    lo_b, hi_b = _winsor_bounds(z, n, kl, kh, max_iter, stats)
                    for k in range(n):
                        val = v[k]
                        if val < lo_b:
                            nlo += 1
                        elif val > hi_b:
                            nhi += 1
                        else:
                            s, comp = _neumaier_add(s, comp, w[k] * val)
                            ws += w[k]
                else:
                    _argsorted_copy(v, n, z, order)
                    c = _median_sorted(z, n)
                    s1 = 0.0
                    s2 = 0.0
                    for k in range(n):
                        d = z[k] - c
                        s1 += d
                        s2 += d * d
                    lo = 0
                    hi = n
                    best_lo = 0
                    best_hi = n
                    lim = min(int(max_frac * n), n - 2, lmax_tab)
                    m = n
                    for l in range(1, lim + 1):
                        mean = s1 / m
                        var = (s2 / m - mean * mean) * m / (m - 1)
                        if var <= 0.0:
                            break
                        sd = math.sqrt(var)
                        dlo = abs((z[lo] - c) - mean)
                        dhi = abs((z[hi - 1] - c) - mean)
                        if dhi >= dlo:
                            r = dhi / sd
                            d = z[hi - 1] - c
                            hi -= 1
                        else:
                            r = dlo / sd
                            d = z[lo] - c
                            lo += 1
                        s1 -= d
                        s2 -= d * d
                        m -= 1
                        if r > table[n, l]:
                            best_lo = lo
                            best_hi = hi
                    nlo = best_lo
                    nhi = n - best_hi
                    for k in range(best_lo, best_hi):
                        o = order[k]
                        s, comp = _neumaier_add(s, comp, w[o] * v[o])
                        ws += w[o]
                rej_lo[ch, y, x] = min(nlo, 65535)
                rej_hi[ch, y, x] = min(nhi, 65535)
                counters[row, 0] += nlo
                counters[row, 1] += nhi
                if ws > 0.0:
                    out[ch, y, x] = (s + comp) / ws
                else:
                    out[ch, y, x] = np.nan
        counters[row, 3] = stats[0]
    return counters
