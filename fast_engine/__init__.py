"""Fast Engine - fast tile-based stacking engine for Astro Stacker.

Architecture after the technical report (30 Oct 2026):
quality and geometry are measured on CFA data without demosaicing, then the
output is integrated tile by tile in RAM - no intermediate files.
"""

__version__ = "1.0.0"

from .config import EngineConfig  # noqa: E402

__all__ = ["EngineConfig", "stack", "write_outputs", "warmup", "Cancelled", "StackResult", "__version__"]


def __getattr__(name):
    if name in ("stack", "write_outputs", "warmup", "Cancelled", "StackResult"):
        from . import engine

        return getattr(engine, name)
    raise AttributeError(name)
