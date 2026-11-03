from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import astro_stacker_app as app  # noqa: E402


def test_classic_alignment_memory_guard_rejects_800_large_rgb_frames(monkeypatch):
    monkeypatch.setattr(app, "available_system_memory_bytes", lambda: 16 << 30)

    with pytest.raises(MemoryError, match="ochraně RAM"):
        app.guard_classic_alignment_memory((6388, 9576, 3), 800, workers=4)


def test_classic_alignment_memory_guard_allows_small_sequence(monkeypatch):
    monkeypatch.setattr(app, "available_system_memory_bytes", lambda: 16 << 30)

    estimated, budget = app.guard_classic_alignment_memory((100, 100, 3), 4, workers=2)

    assert estimated < budget


def test_fits_memory_preflight_reads_header_without_materializing_image(tmp_path):
    from astropy.io import fits

    path = tmp_path / "bayer.fit"
    header = fits.Header()
    header["BAYERPAT"] = "RGGB"
    fits.PrimaryHDU(np.zeros((10, 20), np.uint16), header=header).writeto(path)
    settings = app.StackSettings(bayer_pattern="auto")

    assert app.fits_frame_shape_for_memory(path, settings) == (10 * 20 * 3,)


def test_final_stack_sanitizes_in_place_without_full_size_copy():
    image = np.array([[[np.nan, -0.5, 1.5]]], dtype=np.float32)

    result = app.finalize_stack_array(image)

    assert result is image
    assert np.isfinite(result).all()
    assert np.array_equal(result, [[[0.0, 0.0, 1.0]]])


def test_fast_engine_reports_use_cli_output_directory(tmp_path):
    output_dir = tmp_path / "user-output"
    settings = app.StackSettings(output_dir=str(output_dir))

    report_dir = app.fast_engine_report_dir(settings)

    assert report_dir == output_dir / "fast_engine_reports"
    assert report_dir.is_dir()
    probe = report_dir / "report.json"
    probe.write_text("{}", encoding="utf-8")
    assert probe.read_text(encoding="utf-8") == "{}"
