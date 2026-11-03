from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class EngineConfig:
    # rejection
    rejection: str = "auto"          # auto | winsorized | esd | mean
    auto_esd_min_frames: int = 25    # Auto: ESD from this many frames, Winsorized below
    kappa_low: float = 3.0
    kappa_high: float = 2.5
    winsor_iterations: int = 3
    esd_alpha: float = 0.05
    esd_max_outliers: float = 0.30
    weights: bool = True             # w = 1 / (sigma_norm^2 * HFR^2)

    # compute
    engine: str = "cpu"              # cpu | gpu
    gpu_backend: str = "auto"        # auto | cupy | cuda | mps | torch-cpu (tests)
    threads: int = 0                 # 0 = all logical CPUs
    tile_candidates: tuple = (512, 256, 128)
    ram_cap_gib: float = 12.0
    halo: int = 8                    # cosmetic 4 + VNG 2 + Keys 2
    include_diagnostics: bool = True # rejection/coverage maps; disable for GUI to reduce output RAM

    # inspection
    grid_cells: int = 16
    grid_samples: int = 16
    detect_sigma: float = 6.0
    star_radius: int = 6
    saturation: float = 0.95
    max_candidates: int = 20000
    max_stars: int = 250
    min_catalogue: int = 10
    border_margin: int = 16          # full-resolution pixels ignored at the frame edge
    quality_rejection: bool = True
    hfr_kappa: float = 2.5            # limit = median + 2.5 * 1.4826 * MAD
    min_star_fraction: float = 0.45
    max_eccentricity: float = 0.60

    # registration
    match_tolerance: float = 1.5
    min_pairs: int = 10
    predict_radius: float = 6.0
    max_shift: float = 180.0
    ransac_hypotheses: int = 512
    refine_passes: int = 3
    triangle_stars: int = 30

    # cosmetic
    cosmetic: bool = True
    cosmetic_sigma: float = 5.0

    # input
    bayer_pattern: str = "auto"      # auto | mono | RGGB | BGGR | GRBG | GBRG

    def thread_count(self) -> int:
        return self.threads if self.threads and self.threads > 0 else max(1, os.cpu_count() or 1)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["tile_candidates"] = list(self.tile_candidates)
        return d

    def resolved_rejection(self, n_frames: int) -> str:
        r = (self.rejection or "auto").lower()
        if r in ("winsor", "winsorized"):
            return "winsorized"
        if r in ("esd", "mean"):
            return r
        return "esd" if n_frames >= self.auto_esd_min_frames else "winsorized"
