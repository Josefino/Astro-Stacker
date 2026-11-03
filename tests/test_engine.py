"""Unit tests: python -m pytest tests -q"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fast_engine import kernels as K  # noqa: E402
from fast_engine import rejection_cpu as RC  # noqa: E402
from fast_engine.engine import StackResult  # noqa: E402
from fast_engine.fitsio import Calibration, open_frame  # noqa: E402
from fast_engine.integration import plan_tile_size  # noqa: E402
from fast_engine.registration import Rigid, kabsch  # noqa: E402
from fast_engine.vng_unrolled import vng_unrolled  # noqa: E402


# ---------------------------------------------------------------- references
def ref_winsor(v, kl, kh, iters):
    z = np.sort(np.asarray(v, dtype=np.float64))
    lo = hi = None
    for it in range(iters):
        c = np.median(z)
        s = max(1.4826 * np.median(np.abs(z - c)), 1e-6)
        lo, hi = c - kl * s, c + kh * s
        if it < iters - 1:
            z = np.clip(z, lo, hi)
    return lo, hi


def ref_esd(v, alpha, frac):
    from scipy.stats import t as st

    x = list(np.asarray(v, dtype=np.float64))
    n = len(x)
    removed = []
    k_best = 0
    lim = min(int(frac * n), n - 2)
    for l in range(1, lim + 1):
        arr = np.array(x)
        m, s = arr.mean(), arr.std(ddof=1)
        j = int(np.argmax(np.abs(arr - m)))
        r = abs(arr[j] - m) / s
        p = 1 - alpha / (2 * (n - l + 1))
        tv = st.ppf(p, n - l - 1)
        lam = (n - l) * tv / math.sqrt((n - l - 1 + tv * tv) * (n - l + 1))
        removed.append(x.pop(j))
        if r > lam:
            k_best = l
    return set(removed[:k_best])


def run_reduce(samples, weights, method, kl=3.0, kh=2.5, iters=3, frac=0.3):
    n, c, h, w = samples.shape
    table = RC.esd_table(n, 0.05, frac) if method == RC.METHOD_ESD else np.full((n + 1, 2), np.inf)
    out = np.empty((c, h, w), np.float32)
    lo = np.empty((c, h, w), np.uint16)
    hi = np.empty((c, h, w), np.uint16)
    cov = np.empty((h, w), np.uint16)
    counters = RC.reduce_tile(samples, weights, method, kl, kh, iters, table, frac, out, lo, hi, cov, 0)
    return out, lo, hi, cov, counters, table


# ---------------------------------------------------------------- rejection
@pytest.mark.parametrize("n", [5, 6, 17, 40, 121])
def test_winsorized_matches_reference(n):
    rng = np.random.default_rng(n)
    s = rng.normal(0.1, 0.01, (n, 1, 3, 37)).astype(np.float32)
    s[0, 0, 0, :] += 0.2   # bright outlier (satellite)
    s[1, 0, 1, :] -= 0.15  # dark outlier
    s[2, 0, 2, 5] = np.nan
    w = rng.uniform(0.3, 1.0, n)
    out, lo, hi, cov, counters, _ = run_reduce(s, w, RC.METHOD_WINSOR)
    for y in range(3):
        for x in range(37):
            v = s[:, 0, y, x].astype(np.float64)
            ok = np.isfinite(v)
            vv, ww = v[ok], w[ok]
            if len(vv) < 5:
                continue
            lb, ub = ref_winsor(vv, 3.0, 2.5, 3)
            keep = (vv >= lb) & (vv <= ub)
            expect = (vv[keep] * ww[keep]).sum() / ww[keep].sum()
            assert abs(out[0, y, x] - expect) < 2e-7
            assert lo[0, y, x] == int((vv < lb).sum())
            assert hi[0, y, x] == int((vv > ub).sum())
            assert cov[y, x] == len(vv)
    assert (hi[0, 0] >= 1).all()
    assert (lo[0, 1] >= 1).all()


def test_winsor_certificate_is_exact():
    """Skipping iterations must give bit-identical results to running them."""
    rng = np.random.default_rng(3)
    s = rng.normal(0.2, 0.02, (60, 1, 16, 64)).astype(np.float32)
    s[rng.random(s.shape) < 0.03] += 0.3
    w = np.ones(60)
    out3, *_rest, c3, _ = run_reduce(s, w, RC.METHOD_WINSOR, iters=3)
    assert c3[:, 3].sum() > 0  # the certificate fired somewhere
    # reference without any skipping
    for y in range(16):
        for x in range(64):
            v = s[:, 0, y, x].astype(np.float64)
            lb, ub = ref_winsor(v, 3.0, 2.5, 3)
            keep = (v >= lb) & (v <= ub)
            assert abs(out3[0, y, x] - v[keep].mean()) < 2e-7


@pytest.mark.parametrize("n", [8, 25, 60, 200])
def test_esd_matches_rosner(n):
    rng = np.random.default_rng(100 + n)
    s = rng.normal(0.05, 0.003, (n, 1, 2, 24)).astype(np.float32)
    s[: max(1, n // 20), 0, 0, :] += 0.05
    s[n - 1, 0, 1, :] -= 0.04
    w = np.ones(n)
    out, lo, hi, cov, counters, _ = run_reduce(s, w, RC.METHOD_ESD)
    for y in range(2):
        for x in range(24):
            v = s[:, 0, y, x].astype(np.float64)
            rem = ref_esd(v, 0.05, 0.3)
            keep = np.array([val not in rem for val in v])
            assert lo[0, y, x] + hi[0, y, x] == len(rem)
            assert abs(out[0, y, x] - v[keep].mean()) < 2e-7


def test_neumaier_mean_precision():
    n = 1000
    s = np.full((n, 1, 1, 1), 0.1, np.float32)
    s[::2] = np.float32(0.1 + 1e-7)
    w = np.ones(n)
    out, *_ = run_reduce(s, w, RC.METHOD_MEAN)
    exact = (s.astype(np.float64).sum()) / n
    assert abs(out[0, 0, 0] - exact) < 1e-8


# ---------------------------------------------------------------- geometry
def test_kabsch_recovers_rigid():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 2000, (50, 2))
    t = Rigid(math.radians(1.3), 12.5, -7.25)
    q = t.apply(p) + rng.normal(0, 0.01, p.shape)
    est = kabsch(p, q)
    assert abs(est.theta - t.theta) < 1e-5
    assert abs(est.tx - t.tx) < 0.02 and abs(est.ty - t.ty) < 0.02
    m00, m01, m10, m11, c0, c1 = est.inverse_params()
    back = np.c_[m00 * q[:, 0] + m01 * q[:, 1] + c0, m10 * q[:, 0] + m11 * q[:, 1] + c1]
    assert np.abs(back - p).max() < 0.05


def test_keys_warp_identity_and_shift():
    rng = np.random.default_rng(2)
    img = rng.random((1, 64, 64)).astype(np.float32)
    out = np.empty((1, 20, 20), np.float32)
    K.warp_keys(img, 1, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0, 0, 64, 64, 10, 10, 1.0, np.zeros(1), out)
    assert np.allclose(out[0], img[0, 10:30, 10:30], atol=1e-6)
    # integer shift is exact as well, edge samples become NaN
    K.warp_keys(img, 1, 1.0, 0.0, 0.0, 1.0, 3.0, -2.0, 0, 0, 64, 64, 0, 0, 1.0, np.zeros(1), out)
    assert np.isnan(out[0, 0, 0]) and np.isnan(out[0, 1, 5])
    assert np.allclose(out[0, 5:, 5:], img[0, 3:18, 8:23], atol=1e-6)


def test_vng_unrolled_equals_table_kernel():
    rng = np.random.default_rng(4)
    img = (0.05 + 0.02 * rng.standard_normal((97, 130))).astype(np.float32)
    gp, rg = K.vng_tables()
    for pat in ([[0, 1], [1, 2]], [[2, 1], [1, 0]], [[1, 0], [2, 1]], [[1, 2], [0, 1]]):
        cfa = np.array(pat, dtype=np.int64)
        a = np.empty((3,) + img.shape, np.float32)
        b = np.empty_like(a)
        K.vng_demosaic(img, cfa, gp, rg, a)
        vng_unrolled(img, cfa, b)
        assert np.abs(a - b).max() < 1e-6


def test_vng_flat_field_is_flat():
    cfa = np.array([[0, 1], [1, 2]], dtype=np.int64)
    img = np.empty((40, 40), np.float32)
    lv = {0: 0.2, 1: 0.5, 2: 0.3}
    for y in range(40):
        for x in range(40):
            img[y, x] = lv[int(cfa[y & 1, x & 1])]
    rgb = np.empty((3, 40, 40), np.float32)
    vng_unrolled(img, cfa, rgb)
    for c in range(3):
        assert np.allclose(rgb[c, 2:-2, 2:-2], lv[c], atol=1e-6)


def test_cosmetic_removes_hot_pixel_keeps_star():
    rng = np.random.default_rng(5)
    img = (0.05 + 0.001 * rng.standard_normal((60, 60))).astype(np.float32)
    img[20, 20] = 0.9                       # hot pixel
    yy, xx = np.mgrid[0:60, 0:60]
    img += (0.6 * np.exp(-((xx - 40.2) ** 2 + (yy - 40.4) ** 2) / (2 * 0.7 ** 2))).astype(np.float32)  # sharp star
    out = np.empty_like(img)
    n = K.cosmetic_clean(img, out, 2, 0.0014, 5.0)
    assert abs(out[20, 20] - 0.05) < 0.01
    assert np.allclose(out[36:45, 36:45], img[36:45, 36:45])
    assert n >= 1


# ---------------------------------------------------------------- FITS + calibration
@pytest.mark.parametrize("dtype,bzero", [(np.uint16, 32768), (np.int16, 0), (np.uint8, 0), (np.float32, 0)])
def test_decode_matches_astropy(tmp_path, dtype, bzero):
    from astropy.io import fits

    rng = np.random.default_rng(6)
    if dtype == np.float32:
        data = rng.random((70, 90)).astype(np.float32)
    else:
        info = np.iinfo(dtype)
        data = rng.integers(info.min, info.max, (70, 90)).astype(dtype)
    p = tmp_path / "f.fits"
    hdr = fits.Header()
    hdr["BAYERPAT"] = "RGGB"
    fits.PrimaryHDU(data, header=hdr).writeto(p)
    fr = open_frame(p)
    assert fr.pattern == "RGGB"
    src, mode = fr.roi(10, 40, 6, 50)
    out = np.empty((30, 44), np.float32)
    empty = np.zeros((0, 0), np.float32)
    K.decode_bytes(src, mode, fr.bscale, fr.bzero, fr.norm_offset, fr.norm_scale, empty, empty, 10, 6, out)
    arr = fits.getdata(p)[10:40, 6:50]
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        expect = (arr.astype(np.float64) - info.min) / (info.max - info.min)
    else:
        expect = arr.astype(np.float64)
    assert np.abs(out - expect).max() < 1e-6
    fr.close()


def test_calibration_matches_astro_stacker_formula():
    rng = np.random.default_rng(8)
    light = rng.uniform(0.1, 0.4, (40, 50)).astype(np.float32)
    dark = rng.uniform(0.01, 0.02, (40, 50)).astype(np.float32)
    bias = np.full((40, 50), 0.008, np.float32)
    flat = rng.uniform(0.4, 0.6, (40, 50)).astype(np.float32)
    cal = Calibration.from_masters((40, 50), flat=flat, bias=bias, dark=dark)
    got = (light - cal.sub) * cal.mul
    den = flat - bias
    den = den / np.median(den)
    expect = (light - dark) / den
    assert np.abs(got - expect).max() < 1e-5


# ---------------------------------------------------------------- GPU path
def test_gpu_reducer_matches_cpu():
    torch = pytest.importorskip("torch")  # noqa: F841
    from fast_engine.rejection_gpu import GpuReducer, detect_backend

    ops = detect_backend("torch-cpu")
    rng = np.random.default_rng(9)
    n = 48
    s = rng.normal(0.1, 0.01, (n, 3, 9, 33)).astype(np.float32)
    s[rng.random(s.shape) < 0.02] += 0.3
    s[rng.random(s.shape) < 0.01] = np.nan
    w = rng.uniform(0.2, 1.0, n)
    for method in (RC.METHOD_MEAN, RC.METHOD_WINSOR, RC.METHOD_ESD):
        out, lo, hi, cov, counters, table = run_reduce(s, w, method)
        red = GpuReducer(ops, n, w, table, budget_bytes=1 << 20)  # small chunks on purpose
        g_out, g_lo, g_hi, g_cov, _ = red.reduce(s, method, 3.0, 2.5, 3, 0.3, 0)
        diff = np.abs(g_out - out)
        # f32 statistics may flip a sample that sits exactly on a bound
        assert np.mean(diff < 2e-6) > 0.995, (method, diff.max())
        assert np.array_equal(g_cov, cov)
        assert np.mean(g_lo + g_hi == lo + hi) > 0.995


class _NumpyAsCupy:
    """Runs the CuPy code path on NumPy (CuPy mirrors the NumPy API)."""

    def __init__(self):
        import types

        cp = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np) if not k.startswith("_")})
        cp.asnumpy = np.asarray
        cp.cuda = types.SimpleNamespace(
            Device=lambda: types.SimpleNamespace(mem_info=(1 << 30, 1 << 31)),
            Stream=types.SimpleNamespace(null=types.SimpleNamespace(synchronize=lambda: None)))
        self.cp = cp


def test_cupy_code_path_matches_cpu():
    from fast_engine.rejection_gpu import GpuReducer, _CupyOps

    ops = _CupyOps.__new__(_CupyOps)
    ops.cp = _NumpyAsCupy().cp
    ops.name = "numpy-as-cupy"
    ops.acc = np.float64
    rng = np.random.default_rng(10)
    n = 48
    s = rng.normal(0.1, 0.01, (n, 3, 9, 33)).astype(np.float32)
    s[rng.random(s.shape) < 0.02] += 0.3
    s[rng.random(s.shape) < 0.01] = np.nan
    s[:, :, 0, 0] = np.nan          # no coverage at all
    s[3:, :, 0, 1] = np.nan         # only 3 samples -> no rejection
    w = rng.uniform(0.2, 1.0, n)
    for method in (RC.METHOD_MEAN, RC.METHOD_WINSOR, RC.METHOD_ESD):
        out, lo, hi, cov, counters, table = run_reduce(s, w, method)
        red = GpuReducer(ops, n, w, table, budget_bytes=1 << 20)
        g_out, g_lo, g_hi, g_cov, _ = red.reduce(s, method, 3.0, 2.5, 3, 0.3, 0)
        both_nan = np.isnan(g_out) & np.isnan(out)
        diff = np.where(both_nan, 0.0, np.abs(g_out - out))
        assert np.mean(diff < 2e-6) > 0.995, (method, np.nanmax(diff))
        assert np.array_equal(g_cov, cov)
        assert np.mean(g_lo + g_hi == lo + hi) > 0.995


def test_concurrent_warmup_and_reduce_do_not_crash():
    """First-run regression: GUI warm-up thread racing with stacking."""
    import threading

    from fast_engine.engine import NUMBA_LOCK, warmup

    s = np.random.default_rng(11).random((20, 3, 8, 8)).astype(np.float32)
    errors = []

    def reduce_once():
        try:
            with NUMBA_LOCK:
                run_reduce(s, np.ones(20), RC.METHOD_WINSOR)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=warmup) for _ in range(3)] + [threading.Thread(target=reduce_once) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_stack_result_hwc_is_a_view_not_a_full_frame_copy():
    master = np.ones((3, 5, 7), np.float32)
    result = StackResult(master, None, None, None, {}, [], {}, "anchor.fit")
    hwc = result.as_hwc()
    assert hwc.shape == (5, 7, 3)
    assert np.shares_memory(hwc, master)


def test_tile_memory_estimate_accounts_for_optional_diagnostics():
    common = (4000, 6000, 100, 3, 1, (128,), 16 << 30, 12 << 30, False)
    _, with_diagnostics = plan_tile_size(*common, include_diagnostics=True)
    _, without_diagnostics = plan_tile_size(*common, include_diagnostics=False)
    expected_savings = 4000 * 6000 * (4 * 3 + 2)
    assert with_diagnostics - without_diagnostics == expected_savings
