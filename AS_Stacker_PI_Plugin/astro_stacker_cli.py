"""Command-line bridge for the Astro Stacker 3.3 Fast processing engine."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import dataclasses
import os
import sys
import traceback
import unicodedata
from pathlib import Path

CLI_VERSION = "3.3 Fast"


def ascii_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.encode("ascii", errors="replace").decode("ascii").replace("?", "-")


def english_progress_message(message: str) -> str:
    replacements = [
        ("Kvalita z cache", "Quality from cache"),
        ("Hodnotím kvalitu paralelně", "Scoring quality in parallel"),
        ("Hodnotim kvalitu paralelne", "Scoring quality in parallel"),
        ("Hodnotím kvalitu", "Scoring quality"),
        ("Hodnotim kvalitu", "Scoring quality"),
        ("Vybírám referenční snímek", "Selecting reference frame"),
        ("Zarovnávám paralelně", "Aligning in parallel"),
        ("Zarovnavam paralelne", "Aligning in parallel"),
        ("Dokoncuji paralelni alignment", "Finishing parallel alignment"),
        ("Zarovnáno z cache", "Aligned from cache"),
        ("Zarovnano z cache", "Aligned from cache"),
        ("Zarovnávám hvězdy", "Aligning stars"),
        ("Zarovnávám", "Aligning"),
        ("Zarovnavam", "Aligning"),
        ("CPU procesy omezeny kvuli RAM", "CPU processes limited by RAM"),
        ("CPU alignment procesy", "CPU alignment processes"),
        ("Skládám snímky na GPU", "Stacking frames on GPU"),
        ("Skladam snimky na GPU", "Stacking frames on GPU"),
        ("Posilam stack po blocich primo do GPU", "Sending stack tiles directly to GPU"),
        ("Skladam na GPU po blocich VRAM", "Stacking on GPU in VRAM tiles"),
        ("Skladam na GPU po blocich sdilene pameti", "Stacking on GPU in shared-memory tiles"),
        ("Mozaika: posilam stack po blocich primo do GPU", "Mosaic: sending stack tiles directly to GPU"),
        ("Mozaika: skládám paralelně na CPU po blocích RAM", "Mosaic: stacking in parallel on CPU in RAM tiles"),
        ("Mozaika: skladam paralelne na CPU po blocich RAM", "Mosaic: stacking in parallel on CPU in RAM tiles"),
        ("Mozaika: převádím snímky na plátno", "Mosaic: warping frames to canvas"),
        ("Mozaika: prevadim snimky na platno", "Mosaic: warping frames to canvas"),
        ("Skladam prumer na CPU po blocich RAM", "Stacking mean on CPU in RAM tiles"),
        ("Skladam prumer prubezne", "Stacking mean incrementally"),
        ("Skladam na CPU po blocich RAM", "Stacking on CPU in RAM tiles"),
        ("Skladam Bias master na CPU po blocich RAM", "Stacking Bias master on CPU in RAM tiles"),
        ("Skladam Flat master na CPU po blocich RAM", "Stacking Flat master on CPU in RAM tiles"),
        ("Skladam Dark master na CPU po blocich RAM", "Stacking Dark master on CPU in RAM tiles"),
        ("Skládám ručně vybranou složku", "Stacking manually selected folder"),
        ("Nacitam MasterBias z cache", "Loading MasterBias from cache"),
        ("Nacitam MasterFlat z cache", "Loading MasterFlat from cache"),
        ("Nacitam MasterDark z cache", "Loading MasterDark from cache"),
        ("Pripravuji stack v RAM", "Preparing stack in RAM"),
        ("RAM ochrana", "RAM protection"),
        ("nedostatek pameti pro cely stack", "not enough memory for the full stack"),
        ("skladam po castech", "stacking in tiles"),
        ("Skládám snímky", "Stacking frames"),
        ("Skladam snimky", "Stacking frames"),
        ("Skládám hvězdy", "Stacking stars"),
        ("Skládám", "Stacking"),
        ("Automatická kalibrace aktivní", "Automatic calibration active"),
        ("Načítám Flat Frame", "Loading Flat Frame"),
        ("Načítám Bias Frame", "Loading Bias Frame"),
        ("Načítám Dark Frame", "Loading Dark Frame"),
        ("Flat Frame aktivní, Bias Frame nepoužit", "Flat Frame active, Bias Frame not used"),
        ("používám Bias = 0", "using Bias = 0"),
        ("Dark Frame aktivní", "Dark Frame active"),
        ("odečítám Dark od Light snímků", "subtracting Dark from Light frames"),
        ("Konvertuji z Bayer masky", "Converting from Bayer pattern"),
        ("GPU vypocet selhal", "GPU computation failed"),
        ("pokracuji na CPU", "continuing on CPU"),
        ("skladam na CPU", "stacking on CPU"),
        ("GPU neni dostupne", "GPU is not available"),
        ("CuPy nelze nacist", "CuPy cannot be loaded"),
        ("PyTorch/MPS nelze nacist", "PyTorch/MPS cannot be loaded"),
        ("Vyřazuji bez platného star alignmentu", "Rejecting frame without valid star alignment"),
        ("Vyřazuji černý snímek bez hvězd", "Rejecting black frame without stars"),
        ("vlaken", "threads"),
        ("radku", "rows"),
        ("Hotovo", "Done"),
        ("Žádný snímek neprošel zarovnáním. Zkontroluj, zda složka Light neobsahuje Dark/Bias snímky nebo zda jsou ve snímcích detekovatelné hvězdy.", "No frame passed alignment. Check whether the Light folder contains Dark/Bias frames or whether detectable stars are present."),
        ("Star + Comet výstupy vyžadují označení komety v prvním i posledním snímku.", "Star + Comet outputs require marking the comet in both the first and last frame."),
        ("Ve složce nejsou žádné FIT/FITS ani RAW snímky. Vypni volbu Pouze RAW, pokud chceš skládat i PNG/JPG/TIFF/BMP.", "The folder contains no FIT/FITS or RAW frames. Disable RAW only if you also want to stack PNG/JPG/TIFF/BMP files."),
        ("Ve složce nejsou žádné podporované obrázky. Podporované formáty zahrnují XISF, FIT/FITS, CR2/CR3/RAW, TIFF, PNG, JPG a BMP.", "The folder contains no supported images. Supported formats include XISF, FIT/FITS, CR2/CR3/RAW, TIFF, PNG, JPG and BMP."),
        ("Pro XISF podporu nainstaluj", "Install for XISF support"),
        ("Ve složce nezbyly žádné light snímky. Zkontroluj, zda nejsou soubory označené jako Dark/Bias/Flat.", "No light frames remain in the folder. Check whether files are marked as Dark/Bias/Flat."),
        ("Pro FITS podporu nainstaluj", "Install for FITS support"),
        ("RAW podpora vyžaduje rawpy. Nainstaluj", "RAW support requires rawpy. Install"),
        ("Prázdný obrazový soubor.", "Empty image file."),
    ]
    for src, dst in replacements:
        message = message.replace(src, dst)
    return message


def progress(value: int, message: str) -> None:
    message = english_progress_message(message)
    print(f"[{int(value):3d}%] {ascii_text(message)}", flush=True)


def error_log_path(args=None) -> Path:
    if args is not None:
        try:
            output_dir = args.output_dir or (args.input / "astro_stacker_output")
            output_dir.mkdir(parents=True, exist_ok=True)
            return output_dir / "AS_stacker_cli_error.log"
        except Exception:
            pass
    return Path(__file__).resolve().with_name("AS_stacker_cli_error.log")


def run_log_path(args=None) -> Path:
    if args is not None:
        output_dir = args.output_dir or (args.input / "astro_stacker_output")
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir / "AS_stacker_cli_run.log"
    return Path(__file__).resolve().with_name("AS_stacker_cli_run.log")


def write_error_log(path: Path, text: str) -> None:
    try:
        path.write_text(text, encoding="utf-8")
    except Exception:
        pass


def build_settings(args: argparse.Namespace, stack_settings_cls):
    kwargs = {
        "align_mode": args.align,
        "stack_mode": args.stack,
        "sigma": args.sigma,
        "max_images": args.max_images,
        "raw_only": args.raw_only,
        "downscale_for_alignment": 0.5,
        "normalize_background": not args.no_normalize_background,
        "auto_reference": not args.no_auto_reference,
        "quality_filter": bool(args.quality_filter) and not args.no_quality_filter,
        "keep_percent": args.keep_percent,
        "max_star_shift": args.max_star_shift,
        "star_border_margin": args.star_border_margin,
        "strict_star_filter": not args.no_strict_star_filter,
        "satellite_trail_filter": args.satellite_trail,
        "bayer_pattern": args.bayer,
        "flat_frame_path": str(args.flat) if args.flat else None,
        "bias_frame_path": str(args.bias) if args.bias else None,
        "dark_frame_path": str(args.dark) if args.dark else None,
        "source_folder": str(args.input),
        "output_dir": str(args.output_dir) if args.output_dir else None,
        "use_gpu": args.gpu,
        "engine": args.engine,
        "fast_engine_rejection": args.fast_rejection,
        "use_aligned_cache": args.aligned_cache,
        "mosaic_mode": args.mosaic,
        "max_comet_shift": args.max_comet_shift,
        "comet_refine": not args.no_comet_refine,
        "comet_refine_patch": args.comet_refine_patch,
        "comet_refine_search": args.comet_refine_search,
        "manual_comet_xy": (
            (args.comet_start_x, args.comet_start_y)
            if args.comet_start_x is not None and args.comet_start_y is not None
            else None
        ),
        "manual_comet_reference_path": (
            str(args.comet_start_file) if args.comet_start_file else None
        ),
        "manual_comet_end_xy": (
            (args.comet_end_x, args.comet_end_y)
            if args.comet_end_x is not None and args.comet_end_y is not None
            else None
        ),
        "manual_comet_end_path": (
            str(args.comet_end_file) if args.comet_end_file else None
        ),
        "language": "en",
    }
    if dataclasses.is_dataclass(stack_settings_cls):
        allowed = {field.name for field in dataclasses.fields(stack_settings_cls)}
        kwargs = {key: value for key, value in kwargs.items() if key in allowed}
    return stack_settings_cls(**kwargs)


def auto_processes() -> int:
    cpu_count = max(1, os.cpu_count() or 1)
    if cpu_count <= 2:
        return 1
    return max(1, min(cpu_count - 1, int(round(cpu_count * 0.75))))


def output_path_for(args: argparse.Namespace) -> Path:
    output_dir = args.output_dir or (args.input / "astro_stacker_output")
    output_dir.mkdir(parents=True, exist_ok=True)
    name = args.output_name
    if not name.lower().endswith((".fit", ".fits")):
        name += ".fit"
    if not name.startswith("AS_"):
        name = "AS_" + name
    return output_dir / name


def configure_fast_engine_path(args: argparse.Namespace) -> None:
    """Make a separately distributed Fast Engine package importable by the CLI."""
    candidates = []
    if args.fast_engine_path:
        candidates.append(args.fast_engine_path)
    cli_dir = Path(__file__).resolve().parent
    candidates.extend((cli_dir / "fast_engine", cli_dir.parent / "fast_engine"))
    for candidate in candidates:
        candidate = Path(candidate).expanduser().resolve()
        package_dir = candidate if (candidate / "__init__.py").is_file() else candidate / "fast_engine"
        if (package_dir / "__init__.py").is_file() and (package_dir / "engine.py").is_file():
            parent = str(package_dir.parent)
            if parent not in sys.path:
                sys.path.insert(0, parent)
            cache_dir = Path.home() / ".cache" / "AstroStacker" / "numba"
            if sys.platform == "darwin":
                cache_dir = Path.home() / "Library" / "Caches" / "AstroStacker" / "numba"
            elif os.name == "nt":
                cache_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "AstroStacker" / "numba"
            cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("NUMBA_CACHE_DIR", str(cache_dir))
            return


def fast_engine_dependency_error(detail: str, interpreter: str, cli_path: Path) -> str:
    cli_dir = cli_path.resolve().parent
    requirements = cli_dir / "requirements.txt"
    if not requirements.is_file():
        requirements = cli_dir / "AS_Stacker_PI_Plugin" / "requirements.txt"
    if not requirements.is_file():
        requirements = cli_dir / "packaging" / "requirements-base.txt"
    package_dir = cli_dir / "fast_engine"
    return (
        "Fast Engine was selected, but it is unavailable in the Python interpreter "
        f"configured in PixInsight.\nReason: {detail}\n\n"
        f"Install dependencies with:\n\"{interpreter}\" -m pip install -r \"{requirements}\"\n\n"
        f"Ensure the complete Fast Engine package exists at \"{package_dir}\", or select its folder "
        "in the PixInsight wrapper's Fast Engine folder field.\n"
        "Fast Engine was not replaced by Classic; no stacking was started."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Astro Stacker command line engine for PixInsight wrappers.")
    parser.add_argument("--version", action="version", version=f"Astro Stacker CLI {CLI_VERSION}")
    parser.add_argument("input", type=Path, help="Folder with light frames.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output folder. Default: input/astro_stacker_output.")
    parser.add_argument("--output-name", default="AS_stack.fit", help="Output FIT/FITS name. AS_ prefix is added automatically.")
    parser.add_argument(
        "--align",
        choices=[
            "translation",
            "ecc_affine",
            "star_affine",
            "calibration",
            "comet",
            "comet_merge",
        ],
        default="star_affine",
    )
    parser.add_argument("--stack", choices=["mean", "median", "sigma", "high_rejection"], default="median")
    parser.add_argument("--engine", choices=["classic", "fast"], default="classic",
                        help="Stacking engine. Fast supports mono/Bayer 2D FIT/FITS sequences.")
    parser.add_argument("--fast-engine-path", type=Path, default=None,
                        help="Fast Engine package folder (optional; auto-detected beside the CLI or its parent).")
    parser.add_argument("--fast-rejection", choices=["auto", "winsorized", "esd"], default="auto",
                        help="Pixel rejection for the Fast Engine.")
    parser.add_argument("--sigma", type=float, default=2.5)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--raw-only", action="store_true", help="Use only XISF, FIT/FITS and camera RAW files; ignore JPG/PNG/BMP/TIFF previews.")
    parser.add_argument("--keep-percent", type=int, default=80)
    parser.add_argument("--max-star-shift", type=int, default=180)
    parser.add_argument("--star-border-margin", type=int, default=120)
    parser.add_argument("--bayer", default="auto", choices=["auto", "mono", "RGGB", "BGGR", "GRBG", "GBRG"])
    parser.add_argument("--flat", type=Path, default=None, help="Master Flat file or folder with individual Flat frames.")
    parser.add_argument("--bias", type=Path, default=None, help="Master Bias file or folder with individual Bias frames.")
    parser.add_argument("--dark", type=Path, default=None, help="Master Dark file or folder with individual Dark frames.")
    parser.add_argument("--comet-start-file", type=Path, default=None, help="First/reference frame containing the marked comet.")
    parser.add_argument("--comet-start-x", type=float, default=None, help="Comet X coordinate in the first/reference frame.")
    parser.add_argument("--comet-start-y", type=float, default=None, help="Comet Y coordinate in the first/reference frame.")
    parser.add_argument("--comet-end-file", type=Path, default=None, help="Last frame containing the marked comet.")
    parser.add_argument("--comet-end-x", type=float, default=None, help="Comet X coordinate in the last frame.")
    parser.add_argument("--comet-end-y", type=float, default=None, help="Comet Y coordinate in the last frame.")
    parser.add_argument("--max-comet-shift", type=int, default=800)
    parser.add_argument("--no-comet-refine", action="store_true")
    parser.add_argument("--comet-refine-patch", type=int, default=45)
    parser.add_argument("--comet-refine-search", type=int, default=90)
    parser.add_argument("--processes", type=int, default=0, help="CPU processes. 0 = auto.")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--aligned-cache", action="store_true", help="Enable aligned-frame cache for repeated runs.")
    parser.add_argument("--mosaic", action="store_true", help="Expand the output canvas to include all aligned frames.")
    parser.add_argument("--no-normalize-background", action="store_true")
    parser.add_argument("--no-auto-reference", action="store_true")
    parser.add_argument("--quality-filter", action="store_true", help="Use only the best frames. Default: off.")
    parser.add_argument("--no-quality-filter", action="store_true", help="Compatibility option; quality filter is already off by default.")
    parser.add_argument("--no-strict-star-filter", action="store_true")
    parser.add_argument("--satellite-trail", action="store_true", help="Detect satellite trails and mask their pixels during stacking.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.exists() or not args.input.is_dir():
        raise SystemExit(f"Input folder does not exist: {args.input}")
    if args.align in {"comet", "comet_merge"}:
        comet_values = (
            args.comet_start_file,
            args.comet_start_x,
            args.comet_start_y,
            args.comet_end_file,
            args.comet_end_x,
            args.comet_end_y,
        )
        if any(value is None for value in comet_values):
            raise SystemExit(
                "Comet modes require first and last frame paths plus X/Y coordinates."
            )
        for comet_path in (args.comet_start_file, args.comet_end_file):
            if comet_path is None or not comet_path.is_file():
                raise SystemExit(f"Comet marker frame does not exist: {comet_path}")

    if args.engine == "fast" and args.align in {"comet", "comet_merge", "calibration"}:
        raise SystemExit("Fast Engine supports translation/star/ECC alignment only; comet and calibration modes are unsupported.")
    if args.engine == "fast" and args.mosaic:
        raise SystemExit("Fast Engine does not support mosaic canvas mode.")
    if args.engine == "fast":
        configure_fast_engine_path(args)

    from astro_stacker_app import (
        StackSettings,
        find_reference_fits_header,
        save_stack_fits,
        stack_folder,
        stack_folder_multiprocessing,
    )
    import astro_stacker_app as engine

    engine_version = str(getattr(engine, "APP_VERSION", "unknown"))
    if engine_version != CLI_VERSION:
        progress(
            0,
            f"Warning: CLI version {CLI_VERSION} is using engine version {engine_version}.",
        )

    settings = build_settings(args, StackSettings)
    processes = args.processes if args.processes and args.processes > 1 else auto_processes()
    progress(0, f"Settings: align={settings.align_mode}, stack={settings.stack_mode}, sigma={settings.sigma}, "
                f"engine={settings.engine}, fast_rejection={settings.fast_engine_rejection}, "
                f"auto_ref={settings.auto_reference}, quality_filter={settings.quality_filter}, "
                f"raw_only={getattr(settings, 'raw_only', False)}, keep={settings.keep_percent}, max_star_shift={settings.max_star_shift}, "
                f"border={settings.star_border_margin}, strict={settings.strict_star_filter}, "
                f"satellite_trail={getattr(settings, 'satellite_trail_filter', False)}, "
                f"mosaic={getattr(settings, 'mosaic_mode', False)}, "
                f"bayer={settings.bayer_pattern}, normalize={settings.normalize_background}, "
                f"processes={'managed by Fast Engine' if settings.engine == 'fast' else processes}")
    actual_engine = settings.engine
    if settings.engine == "fast":
        available, detail = engine.fast_engine_status()
        if not available:
            raise SystemExit(fast_engine_dependency_error(detail, sys.executable, Path(__file__)))
        reason = engine.fast_engine_unsupported_reason(settings)
        if reason is None:
            try:
                result = engine.stack_folder_fast_engine(args.input, settings, progress)
            except engine.FastEngineFallback as exc:
                reason = str(exc)
        if reason is not None:
            progress(0, f"Fast Engine unavailable: {reason}; falling back to classic engine.")
            actual_engine = "classic (Fast requested; fallback)"
            settings.engine = "classic"
            if processes > 1:
                result = stack_folder_multiprocessing(args.input, settings, processes, progress)
            else:
                result = stack_folder(args.input, settings, progress)
    elif processes > 1:
        result = stack_folder_multiprocessing(args.input, settings, processes, progress)
    else:
        result = stack_folder(args.input, settings, progress)

    if result is None:
        if settings.align_mode == "comet_merge":
            output_dir = args.output_dir or (args.input / "astro_stacker_output")
            output_star = output_dir / "01_star_stack.fit"
            output_comet = output_dir / "02_comet_stack.fit"
            progress(100, f"Saved: {output_star}")
            progress(100, f"Saved: {output_comet}")
            return 0
        raise SystemExit("No single output was produced by this mode.")

    output_path = output_path_for(args)
    source_header = find_reference_fits_header(args.input, settings)
    stack_info = {
        "align_mode": settings.align_mode,
        "stack_mode": settings.stack_mode,
        "sigma": float(settings.sigma),
        "bayer_pattern": getattr(settings, "bayer_pattern", "auto"),
        "engine": actual_engine,
        "fast_rejection": args.fast_rejection if args.engine == "fast" else None,
    }
    save_stack_fits(output_path, result, source_header=source_header, stack_info=stack_info)
    selection = dict(getattr(engine, "LAST_STACK_SELECTION", {}) or {})
    get_alignment_stats = getattr(engine, "get_alignment_stats", None)
    stats = dict(get_alignment_stats() if callable(get_alignment_stats) else {})
    run_log = [
        f"Astro Stacker CLI {CLI_VERSION} run",
        f"Engine version: {engine_version}",
        f"Python: {sys.executable}",
        f"Input: {args.input}",
        f"Output: {output_path}",
        f"align={settings.align_mode}",
        f"stack={settings.stack_mode}",
        f"engine={actual_engine}",
        f"fast_rejection={args.fast_rejection if args.engine == 'fast' else 'n/a'}",
        f"sigma={settings.sigma}",
        f"auto_reference={settings.auto_reference}",
        f"quality_filter={settings.quality_filter}",
        f"raw_only={getattr(settings, 'raw_only', False)}",
        f"keep_percent={settings.keep_percent}",
        f"max_star_shift={settings.max_star_shift}",
        f"star_border_margin={settings.star_border_margin}",
        f"strict_star_filter={settings.strict_star_filter}",
        f"satellite_trail_filter={getattr(settings, 'satellite_trail_filter', False)}",
        f"bayer={settings.bayer_pattern}",
        f"normalize_background={settings.normalize_background}",
        f"processes={processes}",
        "",
        f"reference_path={selection.get('reference_path', '')}",
        f"used_count={len(selection.get('used_paths', []))}",
        f"excluded_count={len(selection.get('excluded_paths', []))}",
    ]
    if stats:
        run_log.extend(["", "alignment_stats:"])
        for key in sorted(stats):
            run_log.append(f"  {key}: {stats[key]}")
    try:
        run_log_path(args).write_text("\n".join(run_log) + "\n", encoding="utf-8")
    except Exception:
        pass
    progress(100, f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    parsed_args = None
    try:
        parsed_args = parse_args()
        # Reuse parsed arguments without parsing twice.
        original_parse_args = parse_args
        parse_args = lambda: parsed_args  # type: ignore[assignment]
        raise SystemExit(main())
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        if code:
            log_path = error_log_path(parsed_args)
            message = str(exc)
            if not message or message == str(code):
                message = "Astro Stacker CLI exited with an error."
            text = (
                "Astro Stacker CLI error\n"
                f"Python: {sys.executable}\n"
                f"Exit code: {code}\n\n"
                f"{message}\n"
            )
            write_error_log(log_path, text)
            print(text, file=sys.stderr, flush=True)
            print(f"Error log: {log_path}", file=sys.stderr, flush=True)
        raise
    except Exception:
        log_path = error_log_path(parsed_args)
        text = (
            "Astro Stacker CLI unhandled exception\n"
            f"Python: {sys.executable}\n\n"
            f"{traceback.format_exc()}"
        )
        write_error_log(log_path, text)
        print(text, file=sys.stderr, flush=True)
        print(f"Error log: {log_path}", file=sys.stderr, flush=True)
        raise SystemExit(1)
