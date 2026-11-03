"""Offscreen smoke test of Fast Engine inside Astro Stacker 3.3 Fast."""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import astro_stacker_app as app  # noqa: E402

folder = Path(sys.argv[1])
qapp = QApplication.instance() or QApplication([])
win = app.AstroStackerWindow()
win.folder = folder

ok, detail = app.fast_engine_status()
print("engine status:", ok, detail)
assert win.engine_combo.count() == 2 and win.fast_engine_rejection_combo.count() == 3
assert not win.fast_engine_rejection_combo.isEnabled()

win.engine_combo.setCurrentIndex(win.engine_combo.findData("fast"))
assert win.fast_engine_rejection_combo.isEnabled() and not win.stack_combo.isEnabled()
win.fast_engine_rejection_combo.setCurrentIndex(win.fast_engine_rejection_combo.findData("winsorized"))
win.align_combo.setCurrentIndex(win.align_combo.findData("star_affine"))
s = win.current_stack_settings()
assert s.engine == "fast" and s.fast_engine_rejection == "winsorized"

# profile round trip
data = win.settings_profile_data()
assert data["stack"]["engine"] == "fast"
win.engine_combo.setCurrentIndex(0)
win.apply_settings_profile_data(data)
assert win.engine_combo.currentData() == "fast" and win.fast_engine_rejection_combo.currentData() == "winsorized"

# language switch keeps the selection
win.language_combo.setCurrentIndex(win.language_combo.findData("en"))
assert win.engine_combo.currentText().startswith("Fast") and win.engine_combo.currentData() == "fast"
win.language_combo.setCurrentIndex(win.language_combo.findData("cz"))
assert win.engine_combo.currentText() == "Fast Engine"


def run_worker(settings):
    out = {}
    w = app.StackWorker(folder, settings, use_multiprocessing=False, processes=1)
    msgs = []
    w.progress.connect(lambda v, m: msgs.append((v, m)))
    w.finished.connect(lambda r: out.setdefault("result", r))
    w.failed.connect(lambda m: out.setdefault("error", m))
    w.cancelled.connect(lambda: out.setdefault("cancelled", True))
    t0 = time.perf_counter()
    w.start()
    while w.isRunning():
        qapp.processEvents()
        time.sleep(0.02)
    qapp.processEvents()
    out["seconds"] = time.perf_counter() - t0
    out["messages"] = msgs
    return out


res = run_worker(win.current_stack_settings())
assert "result" in res, res.get("error")
img = res["result"]
print("fast engine result", img.shape, img.dtype, float(img.min()), float(img.max()), f"{res['seconds']:.1f}s")
print("last messages:", [m for _, m in res["messages"][-3:]])
sel = app.LAST_STACK_SELECTION
print("used", len(sel["used_paths"]), "quality rejected", len(sel["quality_excluded_paths"]),
      "report", Path(sel["fast_engine_report"]).name)
assert img.shape == (1080, 1920, 3) and np.isfinite(img).all()
win.on_finished(img)
print("summary:", win.stack_selection_label.text().replace("\n", " | "))

# unsupported mode -> classic fallback message, still stacks
s2 = app.replace(win.current_stack_settings(), align_mode="comet", max_images=4)
reason = app.fast_engine_unsupported_reason(s2)
print("comet fallback reason:", reason)
assert reason

# cancellation
s3 = win.current_stack_settings()
out = {}
w = app.StackWorker(folder, s3)
w.cancelled.connect(lambda: out.setdefault("cancelled", True))
w.finished.connect(lambda r: out.setdefault("finished", True))
w.start()
t0 = time.perf_counter()
while w.isRunning():
    qapp.processEvents()
    if time.perf_counter() - t0 > 3.0 and not w.isInterruptionRequested():
        w.requestInterruption()
    time.sleep(0.02)
qapp.processEvents()
print("cancel ->", out, f"after {time.perf_counter() - t0:.1f}s")
assert out.get("cancelled")
print("GUI SMOKE OK")
