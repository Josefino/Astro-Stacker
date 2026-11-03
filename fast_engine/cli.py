"""Command line: python -m fast_engine stack --input "M33 Subs" --output master.fits"""

from __future__ import annotations

import argparse
import sys
import time

from .config import EngineConfig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fast_engine", description="Fast tile-based astro stacking")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stack", help="stack a folder or list of FITS lights")
    s.add_argument("--input", "-i", nargs="+", required=True, help="folder or FITS files")
    s.add_argument("--output", "-o", required=True, help="master FITS path")
    s.add_argument("--report", help="JSON report path (default: <output>.json)")
    s.add_argument("--rejection", default="auto", choices=["auto", "winsorized", "esd", "mean"])
    s.add_argument("--kappa-low", type=float, default=3.0)
    s.add_argument("--kappa-high", type=float, default=2.5)
    s.add_argument("--engine", default="cpu", choices=["cpu", "gpu"])
    s.add_argument("--gpu-backend", default="auto", choices=["auto", "cupy", "cuda", "mps", "torch-cpu"])
    s.add_argument("--threads", type=int, default=0)
    s.add_argument("--bayer", default="auto", help="auto | mono | RGGB | BGGR | GRBG | GBRG")
    s.add_argument("--reference", help="anchor frame path")
    s.add_argument("--flat"), s.add_argument("--bias"), s.add_argument("--dark")
    s.add_argument("--no-weights", action="store_true")
    s.add_argument("--no-quality-rejection", action="store_true")
    s.add_argument("--no-cosmetic", action="store_true")
    s.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    from .engine import stack

    cfg = EngineConfig(rejection=args.rejection, kappa_low=args.kappa_low, kappa_high=args.kappa_high,
                       engine=args.engine, gpu_backend=args.gpu_backend, threads=args.threads,
                       bayer_pattern=args.bayer, weights=not args.no_weights,
                       quality_rejection=not args.no_quality_rejection, cosmetic=not args.no_cosmetic)
    masters = {}
    for name in ("flat", "bias", "dark"):
        path = getattr(args, name)
        if path:
            from astropy.io import fits
            import numpy as np

            with fits.open(path) as hdul:
                data = np.asarray(hdul[0].data, dtype=np.float32)
            if data.max() > 1.5:
                data = data / 65535.0
            masters[name] = data
    last = [0.0]

    def progress(frac, msg):
        now = time.perf_counter()
        if now - last[0] > 0.5 or frac >= 1.0:
            last[0] = now
            print(f"\r[{frac * 100:5.1f} %] {msg:<60}", end="", flush=True)

    report = args.report or (str(args.output).rsplit(".", 1)[0] + ".json")
    result = stack(args.input, cfg, reference=args.reference, output=args.output, report_path=report,
                   overwrite=args.overwrite, progress=progress, log=lambda m: print("\n" + m), **masters)
    print()
    t = result.report["timings_s"]
    print(f"frames used {result.report['frames_used']}, rejected {result.report['frames_rejected']}, "
          f"total {t['total']:.1f} s (inspection {t['inspection']:.1f}, registration {t['registration']:.1f}, "
          f"integration {t['integration']:.1f})")
    print(f"master: {args.output}\nreport: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
