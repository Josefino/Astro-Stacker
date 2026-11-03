"""Wire fast_engine (Fast Engine) into astro_stacker_app.py (3.1 / 3.3 Fast). Idempotent guard: refuses to
patch twice. Usage: python tools/patch_app.py astro_stacker_app.py"""

import sys
from pathlib import Path

path = Path(sys.argv[1])
src = path.read_text(encoding="utf-8")
if "stack_folder_fast_engine" in src or "stack_folder_fulgur" in src:
    sys.exit("already patched")


def rep(old, new, count=1):
    global src
    n = src.count(old)
    if n != count:
        raise SystemExit(f"expected {count} occurrence(s), found {n}:\n{old[:200]}")
    src = src.replace(old, new)


# --- 1. docstring ------------------------------------------------------------
rep("""- supports CPU multiprocessing and optional NVIDIA CUDA/CuPy or Apple
  Metal/MPS acceleration with an automatic CPU fallback

Cesky prehled:""", """- supports CPU multiprocessing and optional NVIDIA CUDA/CuPy or Apple
  Metal/MPS acceleration with an automatic CPU fallback
- optional Fast Engine (package fast_engine):
  quality and star catalogues measured on CFA data, then tile-by-tile
  VNG + Keys integration in RAM with Winsorized or ESD rejection and no
  intermediate files

Cesky prehled:""")
rep("""- podporuje CPU multiprocessing a volitelnou NVIDIA CUDA/CuPy nebo Apple
  Metal/MPS akceleraci s automatickym fallbackem na CPU
""", """- podporuje CPU multiprocessing a volitelnou NVIDIA CUDA/CuPy nebo Apple
  Metal/MPS akceleraci s automatickym fallbackem na CPU
- volitelny Fast Engine (balicek fast_engine):
  kvalita a katalogy hvezd primo z CFA dat, pak integrace po dlazdicich
  v RAM (VNG + Keys, Winsorized nebo ESD) bez mezisouboru
""")
rep("""    optional Apple Silicon Metal/MPS acceleration / volitelna Apple Metal/MPS akcelerace:
    pip install torch
""", """    optional Apple Silicon Metal/MPS acceleration / volitelna Apple Metal/MPS akcelerace:
    pip install torch
    optional Fast Engine / volitelny Fast Engine (slozka fast_engine vedle tohoto souboru):
    pip install numba scipy psutil
""")

# --- 2. settings -------------------------------------------------------------
rep("""    use_gpu: bool = False                  # optional CUDA/CuPy or Apple Metal/MPS acceleration for stacking
""", """    use_gpu: bool = False                  # optional CUDA/CuPy or Apple Metal/MPS acceleration for stacking
    engine: str = "classic"                # classic | fast (Fast Engine, tile engine, FITS Bayer/mono lights)
    fast_engine_rejection: str = "auto"         # auto | winsorized | esd  (Fast Engine only)
""")

# --- 3. engine wrapper after stack_folder -------------------------------------
rep('''    if progress_callback:
        progress_callback(100, "Hotovo")
    return np.clip(result, 0, 1)



def apply_scnr_green(''', '''    if progress_callback:
        progress_callback(100, "Hotovo")
    return np.clip(result, 0, 1)


# ---------------------------------------------------------------------------
# Fast Engine (balíček fast_engine vedle tohoto souboru)
# ---------------------------------------------------------------------------
# Architektura podle technické zprávy z 30. 10. 2026: kvalita a katalogy hvězd se
# měří přímo na CFA datech bez debayeringu, registrace pracuje jen se
# souřadnicemi hvězd a výstup se skládá po dlaždicích v RAM (kosmetika, VNG a
# Keys warp v jednom průchodu, Winsorized nebo ESD, vážený průměr). Na disk se
# nezapisují žádné mezisnímky.

FAST_ENGINE_STATUS: Optional[Tuple[bool, str]] = None
FAST_ENGINE_WARMUP_STATE: Dict[str, Any] = {"started": False, "done": False, "seconds": None, "error": None}
FAST_ENGINE_SUPPORTED_ALIGN_MODES = {"translation", "ecc_affine", "star_affine"}


class FastEngineFallback(Exception):
    """Fast Engine cannot process this input; the classic pipeline is used."""


def fast_engine_status() -> Tuple[bool, str]:
    """(available, detail). Cached; never raises."""
    global FAST_ENGINE_STATUS
    if FAST_ENGINE_STATUS is None:
        try:
            import numba  # noqa: F401
            import fast_engine
            from fast_engine import engine as _fast_engine_module  # noqa: F401

            FAST_ENGINE_STATUS = (True, f"Fast Engine {fast_engine.__version__}, numba {numba.__version__}")
        except Exception as exc:
            FAST_ENGINE_STATUS = (False, f"{type(exc).__name__}: {exc}")
        log_debug(f"Fast Engine status: {FAST_ENGINE_STATUS}")
    return FAST_ENGINE_STATUS


def start_fast_engine_warmup() -> None:
    """Compile/load the Numba kernels in the background (first run ~20 s)."""
    if FAST_ENGINE_WARMUP_STATE["started"] or not fast_engine_status()[0]:
        return
    FAST_ENGINE_WARMUP_STATE["started"] = True

    def _run():
        try:
            from fast_engine import warmup

            FAST_ENGINE_WARMUP_STATE["seconds"] = warmup()
            log_debug(f"Fast Engine warm-up {FAST_ENGINE_WARMUP_STATE['seconds']:.2f}s")
        except Exception as exc:
            FAST_ENGINE_WARMUP_STATE["error"] = str(exc)
            log_debug(f"Fast Engine warm-up failed: {exc}")
        finally:
            FAST_ENGINE_WARMUP_STATE["done"] = True

    import threading

    threading.Thread(target=_run, name="fast-engine-warmup", daemon=True).start()


def fast_engine_unsupported_reason(settings: StackSettings) -> Optional[str]:
    cz = getattr(settings, "language", "cz") != "en"
    ok, detail = fast_engine_status()
    if not ok:
        return (f"Fast Engine není nainstalovaný ({detail})" if cz
                else f"Fast Engine is not installed ({detail})")
    if settings.align_mode not in FAST_ENGINE_SUPPORTED_ALIGN_MODES:
        return (f"režim zarovnání '{settings.align_mode}' Fast Engine nepodporuje" if cz
                else f"alignment mode '{settings.align_mode}' is not supported by Fast Engine")
    if getattr(settings, "mosaic_mode", False):
        return "Fast Engine mozaiku nepodporuje" if cz else "mosaic mode is not supported by Fast Engine"
    return None


def fast_engine_light_paths(folder: Path, settings: StackSettings) -> List[Path]:
    """Light frames for Fast Engine, respecting review/manual selections."""
    if getattr(settings, "preselected_paths", ()):
        paths = [Path(p) for p in settings.preselected_paths]
    else:
        paths = sequence_paths_for_folder(folder, settings.max_images, settings)
        paths = [p for p in paths if not looks_like_calibration_frame(p)]
    manual = set()
    for p in getattr(settings, "manual_excluded_paths", ()) or ():
        try:
            manual.add(str(Path(p).resolve()))
        except Exception:
            manual.add(str(p))
    out = []
    for p in paths:
        try:
            key = str(Path(p).resolve())
        except Exception:
            key = str(p)
        if key in manual:
            continue
        out.append(Path(p))
    fits_paths = [p for p in out if p.suffix.lower() in FITS_EXTENSIONS or p.suffix.lower() == ".fts"]
    if not fits_paths:
        cz = getattr(settings, "language", "cz") != "en"
        raise FastEngineFallback("ve složce nejsou FIT/FITS light snímky" if cz else "no FIT/FITS light frames in the folder")
    return fits_paths


def fast_engine_report_dir() -> Path:
    try:
        base = init_log_path().parent
    except Exception:
        base = Path.cwd()
    folder = base / "fast_engine_reports"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def stack_folder_fast_engine(folder: Path, settings: StackSettings, progress_callback=None) -> np.ndarray:
    """Stack with Fast Engine. Raises FastEngineFallback when the input needs
    the classic pipeline (RGB masters, unsupported FITS, ...)."""
    global LAST_STACK_SELECTION
    from fast_engine import EngineConfig, stack as fast_engine_stack
    from fast_engine.engine import Cancelled as FastEngineCancelled
    from fast_engine.fitsio import FrameFormatError

    try:
        from PySide6.QtCore import QThread as _QThread

        worker_thread = _QThread.currentThread()
    except Exception:
        worker_thread = None
    cz = getattr(settings, "language", "cz") != "en"
    CALIBRATION_SIGNATURE_CACHE.clear()
    set_bayer_pattern_override(getattr(settings, "bayer_pattern", "auto"))
    paths = fast_engine_light_paths(folder, settings)

    flat, bias, dark = load_calibration_frames(settings, progress_callback)
    for name, master in (("Flat", flat), ("Bias", bias), ("Dark", dark)):
        if master is not None and np.asarray(master).ndim != 2:
            raise FastEngineFallback(
                f"{name} master není 2D senzorový (CFA) snímek" if cz
                else f"{name} master is not a 2D sensor (CFA) frame")

    sigma = float(getattr(settings, "sigma", 3.0) or 3.0)
    reference = None
    if not getattr(settings, "auto_reference", True) and getattr(settings, "manual_reference_path", None):
        reference = settings.manual_reference_path
    elif getattr(settings, "preselected_reference_path", None):
        reference = settings.preselected_reference_path
    cfg = EngineConfig(
        rejection=getattr(settings, "fast_engine_rejection", "auto") or "auto",
        kappa_low=sigma,
        kappa_high=max(1.0, sigma - 0.5),
        engine="gpu" if getattr(settings, "use_gpu", False) else "cpu",
        bayer_pattern=getattr(settings, "bayer_pattern", "auto") or "auto",
        border_margin=int(getattr(settings, "star_border_margin", 16) or 16),
        max_shift=float(getattr(settings, "max_star_shift", 180) or 180),
    )

    phases_cz = (("Preparing kernels", "Fast Engine: příprava jader Numba"),
                 ("Inspecting frames", "Fast Engine: inspekce snímků na CFA"),
                 ("Registering", "Fast Engine: registrace podle hvězd"),
                 ("Integrating tile", "Fast Engine: integrace dlaždice"),
                 ("Integrating", "Fast Engine: integrace"),
                 ("Done", "Hotovo"))
    phases_en = (("Preparing kernels", "Fast Engine: preparing Numba kernels"),
                 ("Inspecting frames", "Fast Engine: inspecting frames on CFA"),
                 ("Registering", "Fast Engine: registering by stars"),
                 ("Integrating tile", "Fast Engine: integrating tile"),
                 ("Integrating", "Fast Engine: integrating"),
                 ("Done", "Done"))

    def engine_progress(fraction: float, message: str):
        text = message
        for src_text, dst_text in (phases_cz if cz else phases_en):
            if message.startswith(src_text):
                text = dst_text + message[len(src_text):]
                break
        if progress_callback:
            progress_callback(int(round(fraction * 99)), text)

    def cancel_requested() -> bool:
        return bool(worker_thread is not None and worker_thread.isInterruptionRequested())

    stamp = time.strftime("%Y%m%d_%H%M%S")
    report_path = fast_engine_report_dir() / f"fast_engine_{stamp}.json"
    try:
        result = fast_engine_stack(
            [str(p) for p in paths], cfg, flat=flat, bias=bias, dark=dark, reference=reference,
            report_path=str(report_path), progress=engine_progress, cancel=cancel_requested,
            log=lambda m: log_debug(f"Fast Engine: {m}"),
        )
    except FastEngineCancelled:
        raise ProcessingCancelled()
    except FrameFormatError as exc:
        raise FastEngineFallback(str(exc))

    rep = result.report
    log_debug(
        "Fast Engine done: "
        f"used={rep['frames_used']} rejected={rep['frames_rejected']} "
        f"method={rep['integration']['method']} engine={rep['integration']['engine']} "
        f"times={rep['timings_s']} report={report_path}"
    )

    def _res(p) -> str:
        try:
            return str(Path(p).resolve())
        except Exception:
            return str(p)

    all_paths = [_res(p) for p in sequence_paths_for_folder(folder, settings.max_images, settings)]
    used = [_res(p) for p in result.used_paths]
    used_set = set(used)
    quality_rejected = [_res(p) for p, why in result.rejected.items() if not why.startswith("registration")]
    align_rejected = [_res(p) for p, why in result.rejected.items() if why.startswith("registration")]
    weights = {}
    for row in rep.get("frames", []):
        if row.get("weight") is not None and row.get("path"):
            weights[_res(row["path"])] = float(row["weight"])
    LAST_STACK_SELECTION = {
        "folder": _res(folder),
        "all_paths": all_paths,
        "light_paths": all_paths,
        "selected_paths": [_res(p) for p in paths],
        "used_paths": used,
        "excluded_paths": [p for p in all_paths if p not in used_set],
        "quality_excluded_paths": quality_rejected,
        "alignment_rejected_paths": align_rejected,
        "manual_excluded_paths": list(getattr(settings, "manual_excluded_paths", ()) or ()),
        "reference_path": _res(result.anchor_path),
        "scores": weights,
        "quality_metrics": {},
        "quality_filter": True,
        "fast_engine_report": str(report_path),
        "fast_engine_peak_rss": int(rep.get("peak_rss_bytes") or 0),
        "fast_engine_rejected": dict(result.rejected),
    }
    if progress_callback:
        t = rep["timings_s"]
        integ = rep["integration"]
        summary = (
            f"Fast Engine: {rep['frames_used']} snímků, {integ['method']}, {integ['engine']}, "
            f"inspekce {t['inspection']:.1f} s, registrace {t['registration']:.1f} s, integrace {t['integration']:.1f} s"
            if cz else
            f"Fast Engine: {rep['frames_used']} frames, {integ['method']}, {integ['engine']}, "
            f"inspection {t['inspection']:.1f} s, registration {t['registration']:.1f} s, integration {t['integration']:.1f} s"
        )
        progress_callback(99, summary)
    img = result.as_hwc()
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    return np.clip(img, 0, 1).astype(np.float32)



def apply_scnr_green(''')

# --- 4. StackWorker.run -------------------------------------------------------
rep('''    def run(self):
        try:
            if self.use_multiprocessing and self.processes > 1:
                result = stack_folder_multiprocessing(''', '''    def run(self):
        try:
            if getattr(self.settings, "engine", "classic") == "fast":
                reason = fast_engine_unsupported_reason(self.settings)
                if reason is None:
                    try:
                        result = stack_folder_fast_engine(self.folder, self.settings, self._progress)
                        self.finished.emit(result)
                        return
                    except FastEngineFallback as exc:
                        reason = str(exc)
                cz = getattr(self.settings, "language", "cz") != "en"
                message = (f"Fast Engine nelze použít: {reason} — skládám klasicky" if cz
                           else f"Fast Engine cannot be used: {reason} — stacking with the classic engine")
                log_debug(message)
                self.progress.emit(0, message)
            if self.use_multiprocessing and self.processes > 1:
                result = stack_folder_multiprocessing(''')

# --- 5. translations ------------------------------------------------------------
rep('''            "stacking": "Skládání", "max_images": "Max. snímků", "sigma": "Sigma",''',
    '''            "stacking": "Skládání", "max_images": "Max. snímků", "sigma": "Sigma",
            "engine": "Engine", "rejection": "Odmítání",''')
rep('''            "stacking": "Stacking", "max_images": "Max. frames", "sigma": "Sigma",''',
    '''            "stacking": "Stacking", "max_images": "Max. frames", "sigma": "Sigma",
            "engine": "Engine", "rejection": "Rejection",''')
rep('''            "Skládání": "stacking", "Stacking": "stacking",
''', '''            "Skládání": "stacking", "Stacking": "stacking",
            "Engine": "engine",
            "Odmítání": "rejection", "Rejection": "rejection",
''')

# --- 6. widgets -------------------------------------------------------------------
rep('''        self.max_images_spin = ArrowSpinBox()
        self.max_images_spin.setRange(0, 100000)''', '''        self.engine_combo = ArrowComboBox()
        self.engine_combo.setMinimumContentsLength(18)
        self.engine_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.engine_combo.addItem("Klasický", "classic")
        self.engine_combo.addItem("Fast Engine", "fast")
        self.engine_combo.setCurrentIndex(0)

        self.fast_engine_rejection_combo = ArrowComboBox()
        self.fast_engine_rejection_combo.setMinimumContentsLength(18)
        self.fast_engine_rejection_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.fast_engine_rejection_combo.addItem("Auto (ESD od 25 snímků)", "auto")
        self.fast_engine_rejection_combo.addItem("Winsorized sigma clipping", "winsorized")
        self.fast_engine_rejection_combo.addItem("Generalized ESD", "esd")
        self.fast_engine_rejection_combo.setEnabled(False)

        self.max_images_spin = ArrowSpinBox()
        self.max_images_spin.setRange(0, 100000)''')
rep('''        add_setting_row("Skládání", self.stack_combo)
''', '''        add_setting_row("Engine", self.engine_combo)
        add_setting_row("Skládání", self.stack_combo)
        add_setting_row("Odmítání", self.fast_engine_rejection_combo)
''')

# --- 7. language refresh of the two combos ------------------------------------------
rep('''        self.stack_combo.setCurrentIndex(max(0, self.stack_combo.findData(stack_data)))
        self.stack_combo.blockSignals(False)
''', '''        self.stack_combo.setCurrentIndex(max(0, self.stack_combo.findData(stack_data)))
        self.stack_combo.blockSignals(False)
        self.refresh_engine_labels()

    def refresh_engine_labels(self):
        if not hasattr(self, "engine_combo"):
            return
        cz = self.language != "en"
        engine_data = self.engine_combo.currentData()
        items = ([("Klasický", "classic"), ("Fast Engine", "fast")] if cz
                 else [("Classic", "classic"), ("Fast Engine", "fast")])
        self.engine_combo.blockSignals(True)
        self.engine_combo.clear()
        for text, data in items:
            self.engine_combo.addItem(text, data)
        self.engine_combo.setCurrentIndex(max(0, self.engine_combo.findData(engine_data)))
        self.engine_combo.blockSignals(False)
        rej_data = self.fast_engine_rejection_combo.currentData()
        rej_items = ([("Auto (ESD od 25 snímků)", "auto"), ("Winsorized sigma clipping", "winsorized"), ("Generalized ESD", "esd")] if cz
                     else [("Auto (ESD from 25 frames)", "auto"), ("Winsorized sigma clipping", "winsorized"), ("Generalized ESD", "esd")])
        self.fast_engine_rejection_combo.blockSignals(True)
        self.fast_engine_rejection_combo.clear()
        for text, data in rej_items:
            self.fast_engine_rejection_combo.addItem(text, data)
        self.fast_engine_rejection_combo.setCurrentIndex(max(0, self.fast_engine_rejection_combo.findData(rej_data)))
        self.fast_engine_rejection_combo.blockSignals(False)
        ok, detail = fast_engine_status()
        if cz:
            tip = ("Fast Engine: kvalita a hvězdy se měří přímo na CFA datech, "
                   "registrace jen ze souřadnic hvězd a skládání po dlaždicích v RAM bez mezisouborů "
                   "(kosmetika, VNG debayering a Keys interpolace v jednom průchodu, vážený průměr). "
                   "Pro FIT/FITS Bayer i mono light snímky; Dark/Flat/Bias musí být 2D mastery. "
                   "Kometa, kalibrační režim a mozaika se automaticky skládají klasicky. "
                   "Sigma = kappa dole, horní kappa je o 0,5 nižší. Volba GPU přesune odmítání na CUDA/Metal.")
            if not ok:
                tip += f"\\n\\nNení k dispozici: {detail}\\nNainstaluj: pip install numba scipy psutil a vlož složku fast_engine vedle programu."
            rej_tip = ("Auto: Generalized ESD od 25 snímků (nejnižší šum, pomalejší), jinak Winsorized. "
                       "Winsorized je zhruba dvakrát rychlejší a vyřadí víc vzorků.")
        else:
            tip = ("Fast Engine: quality and stars are measured on CFA data, "
                   "registration uses star coordinates only and stacking runs tile by tile in RAM without "
                   "intermediate files (cosmetic correction, VNG debayering and Keys interpolation in one pass, "
                   "weighted mean). For FIT/FITS Bayer and mono lights; Dark/Flat/Bias must be 2D masters. "
                   "Comet, calibration and mosaic modes fall back to the classic engine. "
                   "Sigma = low kappa, high kappa is 0.5 lower. The GPU option moves rejection to CUDA/Metal.")
            if not ok:
                tip += f"\\n\\nNot available: {detail}\\nInstall: pip install numba scipy psutil and put the fast_engine folder next to the program."
            rej_tip = ("Auto: Generalized ESD from 25 frames (lowest noise, slower), Winsorized otherwise. "
                       "Winsorized is about twice as fast and rejects more samples.")
        self.engine_combo.setToolTip(tip)
        self.fast_engine_rejection_combo.setToolTip(rej_tip)
        self.on_engine_changed()

    def on_engine_changed(self, *_args):
        if not hasattr(self, "engine_combo"):
            return
        fast = self.engine_combo.currentData() == "fast"
        self.stack_combo.setEnabled(not fast)
        self.fast_engine_rejection_combo.setEnabled(fast)
        if fast:
            ok, detail = fast_engine_status()
            if ok:
                start_fast_engine_warmup()
            elif hasattr(self, "status_label"):
                self.status_label.setText(
                    f"Fast Engine není k dispozici: {detail}" if self.language != "en"
                    else f"Fast Engine is not available: {detail}")
''')

# connect after widgets exist (refresh_mode_labels is called later on language change)
rep('''        self.fast_engine_rejection_combo.setEnabled(False)

        self.max_images_spin''', '''        self.fast_engine_rejection_combo.setEnabled(False)
        self.engine_combo.currentIndexChanged.connect(self.on_engine_changed)

        self.max_images_spin''')

# --- 8. settings object + profiles ---------------------------------------------------
rep('''            use_gpu=self.gpu_check.isChecked(),
            language=self.language,
        )''', '''            use_gpu=self.gpu_check.isChecked(),
            engine=self.engine_combo.currentData() if hasattr(self, "engine_combo") else "classic",
            fast_engine_rejection=self.fast_engine_rejection_combo.currentData() if hasattr(self, "fast_engine_rejection_combo") else "auto",
            language=self.language,
        )''')
rep('''                "use_gpu": self.gpu_check.isChecked(),
                "completion_sound"''', '''                "use_gpu": self.gpu_check.isChecked(),
                "engine": self.engine_combo.currentData() if hasattr(self, "engine_combo") else "classic",
                "fast_engine_rejection": self.fast_engine_rejection_combo.currentData() if hasattr(self, "fast_engine_rejection_combo") else "auto",
                "completion_sound"''')
rep('''        set_check(self.gpu_check, "use_gpu", stack)
''', '''        set_check(self.gpu_check, "use_gpu", stack)
        if hasattr(self, "engine_combo"):
            engine_value = stack.get("engine", "classic")
            if engine_value == "fulgur":  # profiles saved by the first 3.1 build
                engine_value = "fast"
            set_combo_by_data(self.engine_combo, engine_value)
            set_combo_by_data(self.fast_engine_rejection_combo,
                              stack.get("fast_engine_rejection", stack.get("fulgur_rejection", "auto")))
            self.on_engine_changed()
''')

# --- 9. RAM figure in the summary uses the measured peak for Fast Engine -----------
rep('''        if result is not None:
            used_count = len(LAST_STACK_SELECTION.get("used_paths", [])) or 1
            mode = self.current_stack_settings().stack_mode
            LAST_STACK_SELECTION["estimated_used_ram_bytes"] = int(
                estimate_stack_bytes(tuple(np.asarray(result).shape), used_count) * stack_temp_factor(mode)
            )''', '''        if result is not None and LAST_STACK_SELECTION.get("fast_engine_peak_rss"):
            LAST_STACK_SELECTION["estimated_used_ram_bytes"] = int(LAST_STACK_SELECTION["fast_engine_peak_rss"])
        elif result is not None:
            used_count = len(LAST_STACK_SELECTION.get("used_paths", [])) or 1
            mode = self.current_stack_settings().stack_mode
            LAST_STACK_SELECTION["estimated_used_ram_bytes"] = int(
                estimate_stack_bytes(tuple(np.asarray(result).shape), used_count) * stack_temp_factor(mode)
            )''')

path.write_text(src, encoding="utf-8")
print("patched", path)
