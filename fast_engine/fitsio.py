"""FITS input without intermediate files.

Each frame is opened once as a read-only memory map of its raw data block.
Regions of interest are sliced straight out of the page cache and decoded
(big-endian -> float, BSCALE/BZERO, normalisation, calibration) inside a
Numba kernel, so a tile never costs more than the bytes it touches.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # astropy is only needed for header parsing and the compressed fallback
    from astropy.io import fits
except Exception:  # pragma: no cover
    fits = None

FITS_EXTENSIONS = {".fit", ".fits", ".fts"}
BAYER_PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")
_COLOR_INDEX = {"R": 0, "G": 1, "B": 2}

# decode modes understood by kernels.decode_roi
MODE_U8 = 0
MODE_I16 = 1
MODE_I32 = 2
MODE_F32 = 3
MODE_F64 = 4
MODE_FLOAT_INPUT = 5  # already decoded float32 (astropy fallback)


class FrameFormatError(ValueError):
    pass


def bayer_pattern_from_header(header) -> Optional[str]:
    if header is None:
        return None
    for key in ("BAYERPAT", "CFA_PAT", "CFAPAT", "COLORTYP", "CFA-PAT", "BAYER"):
        if key in header:
            value = str(header.get(key, "")).upper()
            m = re.search(r"(RGGB|BGGR|GRBG|GBRG)", value)
            if m:
                return m.group(1)
    return None


def cfa_table(pattern: Optional[str], xoff: int = 0, yoff: int = 0) -> np.ndarray:
    """2x2 colour table indexed [y & 1, x & 1] -> 0=R, 1=G, 2=B.

    For mono data the table is filled with 1 (a single "green" channel).
    XBAYROFF/YBAYROFF shift the pattern so that it is valid for array
    coordinates as stored in the file.
    """
    table = np.ones((2, 2), dtype=np.int64)
    if not pattern:
        return table
    pattern = pattern.upper()
    base = [[_COLOR_INDEX[pattern[0]], _COLOR_INDEX[pattern[1]]],
            [_COLOR_INDEX[pattern[2]], _COLOR_INDEX[pattern[3]]]]
    for y in range(2):
        for x in range(2):
            table[y, x] = base[(y + yoff) & 1][(x + xoff) & 1]
    return table


def parse_date_obs(header) -> Optional[float]:
    """DATE-OBS (ISO) -> POSIX seconds, or None."""
    if header is None:
        return None
    for key in ("DATE-OBS", "DATE-BEG", "DATE_OBS"):
        value = header.get(key)
        if not value:
            continue
        text = str(value).strip().replace("Z", "")
        for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
            try:
                stamp = _dt.datetime.strptime(text[:26], fmt)
                return stamp.replace(tzinfo=_dt.timezone.utc).timestamp()
            except ValueError:
                continue
    return None


@dataclass
class FrameSource:
    """One light frame, opened read-only and lazily memory-mapped."""

    path: Path
    width: int
    height: int
    mode: int
    bscale: float
    bzero: float
    norm_offset: float
    norm_scale: float  # normalised = (physical - norm_offset) * norm_scale
    data_offset: int
    bytes_per_pixel: int
    pattern: Optional[str]
    cfa: np.ndarray
    header: object
    time: Optional[float]
    exposure: float
    compressed: bool = False
    _raw: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def is_bayer(self) -> bool:
        return self.pattern is not None

    def raw_u8(self) -> np.ndarray:
        """2D uint8 view (height, width * bytes_per_pixel) of the data block."""
        if self._raw is None:
            if self.compressed:
                raise FrameFormatError("compressed frame has no raw byte view")
            self._raw = np.memmap(
                self.path, dtype=np.uint8, mode="r", offset=self.data_offset,
                shape=(self.height, self.width * self.bytes_per_pixel),
            )
        return self._raw

    def roi(self, y0: int, y1: int, x0: int, x1: int) -> Tuple[np.ndarray, int]:
        """Return (array, mode) for the ROI; uint8 bytes or float32 fallback."""
        if not self.compressed:
            bpp = self.bytes_per_pixel
            return np.asarray(self.raw_u8()[y0:y1, x0 * bpp:x1 * bpp]).view(np.ndarray), self.mode
        with fits.open(self.path, memmap=True) as hdul:
            hdu = _image_hdu(hdul)
            sect = np.asarray(hdu.section[y0:y1, x0:x1], dtype=np.float32)
        return np.ascontiguousarray(sect), MODE_FLOAT_INPUT

    def close(self) -> None:
        raw = self._raw
        self._raw = None
        if raw is not None:
            mm = getattr(raw, "_mmap", None)
            del raw
            try:
                if mm is not None:
                    mm.close()
            except Exception:
                pass


def _image_hdu(hdul):
    for hdu in hdul:
        if getattr(hdu, "data", None) is not None and getattr(hdu, "header", None) is not None:
            if int(hdu.header.get("NAXIS", 0) or 0) >= 2:
                return hdu
    raise FrameFormatError("no 2D image HDU")


def _normalisation(bitpix: int, bscale: float, bzero: float) -> Tuple[float, float]:
    """Match Astro Stacker's normalize_sensor_mosaic_to_float()."""
    if bitpix == 8:
        return 0.0, 1.0 / 255.0
    if bitpix == 16:
        if bscale == 1.0 and abs(bzero - 32768.0) < 0.5:  # unsigned 16-bit
            return 0.0, 1.0 / 65535.0
        return -32768.0, 1.0 / 65535.0
    if bitpix == 32:
        if bscale == 1.0 and abs(bzero - 2147483648.0) < 0.5:
            return 0.0, 1.0 / 4294967295.0
        return -2147483648.0, 1.0 / 4294967295.0
    return 0.0, 1.0  # float data: decided per sequence by caller



def _parse_card_value(text: str):
    text = text.strip()
    if text.startswith("'"):
        out = []
        i = 1
        while i < len(text):
            ch = text[i]
            if ch == "'":
                if i + 1 < len(text) and text[i + 1] == "'":
                    out.append("'")
                    i += 2
                    continue
                break
            out.append(ch)
            i += 1
        return "".join(out).rstrip()
    value = text.split("/", 1)[0].strip()
    if value == "T":
        return True
    if value == "F":
        return False
    try:
        if any(c in value for c in ".EeDd"):
            return float(value.replace("D", "E").replace("d", "e"))
        return int(value)
    except ValueError:
        return value


def read_primary_header_fast(path: Path) -> Tuple[Dict[str, object], int]:
    """Minimal FITS primary-header reader (much faster than astropy for
    thousands of frames). Returns (cards, data_offset)."""
    cards: Dict[str, object] = {}
    offset = 0
    with open(path, "rb") as fh:
        while True:
            block = fh.read(2880)
            if len(block) < 2880:
                raise FrameFormatError(f"{Path(path).name}: truncated FITS header")
            offset += 2880
            text = block.decode("ascii", errors="replace")
            for k in range(36):
                card = text[k * 80:(k + 1) * 80]
                key = card[:8].strip()
                if key == "END":
                    return cards, offset
                if card[8:10] == "= " and key and key not in cards:
                    cards[key] = _parse_card_value(card[10:])
            if offset > 2880 * 200:
                raise FrameFormatError(f"{Path(path).name}: header without END")


def open_frame(path: Path, pattern_override: str = "auto") -> FrameSource:
    """Fast path: plain primary-HDU 2D image read by the minimal parser;
    anything else (extensions, tile compression) goes through astropy."""
    path = Path(path)
    try:
        cards, offset = read_primary_header_fast(path)
    except FrameFormatError:
        cards, offset = {}, 0
    naxis = int(cards.get("NAXIS", 0) or 0)
    plain_2d = cards.get("SIMPLE") is True and (naxis == 2 or (naxis == 3 and int(cards.get("NAXIS3", 0) or 0) == 1))
    if not plain_2d:
        return _open_frame_astropy(path, pattern_override)
    return _make_frame(path, cards, offset, False, pattern_override)


def _make_frame(path: Path, header, data_offset: int, compressed: bool, pattern_override: str) -> FrameSource:
    def g(key, default=0):
        v = header.get(key, default)
        return default if v is None or v == "" else v

    width = int(g("ZNAXIS1", g("NAXIS1")) if compressed else g("NAXIS1"))
    height = int(g("ZNAXIS2", g("NAXIS2")) if compressed else g("NAXIS2"))
    bitpix = int(g("ZBITPIX", g("BITPIX", 16)) if compressed else g("BITPIX", 16))
    bscale = float(g("BSCALE", 1.0) or 1.0)
    bzero = float(g("BZERO", 0.0) or 0.0)
    modes = {8: (MODE_U8, 1), 16: (MODE_I16, 2), 32: (MODE_I32, 4), -32: (MODE_F32, 4), -64: (MODE_F64, 8)}
    if bitpix not in modes:
        raise FrameFormatError(f"{path.name}: unsupported BITPIX {bitpix}")
    if width < 64 or height < 64:
        raise FrameFormatError(f"{path.name}: image too small ({width}x{height})")
    mode, bpp = modes[bitpix]
    off, scale = _normalisation(bitpix, bscale, bzero)

    override = str(pattern_override or "auto").strip()
    if override.upper() in BAYER_PATTERNS:
        pattern = override.upper()
    elif override.lower() == "mono":
        pattern = None
    else:
        pattern = bayer_pattern_from_header(header)
    xoff = int(g("XBAYROFF", 0) or 0)
    yoff = int(g("YBAYROFF", 0) or 0)
    exposure = float(g("EXPTIME", g("EXPOSURE", 0.0)) or 0.0)
    return FrameSource(
        path=path, width=width, height=height, mode=mode, bscale=bscale, bzero=bzero,
        norm_offset=off, norm_scale=scale, data_offset=data_offset, bytes_per_pixel=bpp,
        pattern=pattern, cfa=cfa_table(pattern, xoff, yoff), header=header,
        time=parse_date_obs(header), exposure=exposure, compressed=compressed,
    )


def _open_frame_astropy(path: Path, pattern_override: str = "auto") -> FrameSource:
    if fits is None:
        raise FrameFormatError("astropy is required for FITS support")
    path = Path(path)
    with fits.open(path, memmap=False, lazy_load_hdus=True, ignore_missing_end=True) as hdul:
        try:
            hdul.verify("silentfix")
        except Exception:
            pass
        hdu = None
        index = 0
        for index, candidate in enumerate(hdul):
            hdr = candidate.header
            if int(hdr.get("NAXIS", 0) or 0) == 2:
                hdu = candidate
                break
            if candidate.is_image and int(hdr.get("NAXIS", 0) or 0) == 3 and int(hdr.get("NAXIS3", 0) or 0) == 1:
                hdu = candidate
                break
        if hdu is None:
            raise FrameFormatError(f"{path.name}: no 2D image (RGB or cube data is not supported by Fast Engine)")
        header = hdu.header.copy()
        compressed = bool(getattr(hdu, "_has_data", True)) and hdu.__class__.__name__ == "CompImageHDU"
        info = hdul.fileinfo(index)
        data_offset = int(info["datLoc"]) if info else 0

    return _make_frame(path, header, data_offset, compressed, pattern_override)


def list_fits(folder: Path) -> List[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in FITS_EXTENSIONS and p.is_file())


@dataclass
class Calibration:
    """Calibration prepared once for kernels: out = (x - sub) * mul.

    Masters are 2D CFA arrays in the same normalised 0..1 units as the lights
    (exactly what Astro Stacker's load_calibration_frames() returns for Bayer
    data). Formula matches calibrate_sensor_mosaic():
        (light - (dark or bias)) / ((flat - bias) / median(flat - bias))
    """

    sub: np.ndarray  # float32 (H, W) or (0, 0)
    mul: np.ndarray  # float32 (H, W) or (0, 0)

    @property
    def active(self) -> bool:
        return self.sub.size > 0 or self.mul.size > 0

    @staticmethod
    def none() -> "Calibration":
        empty = np.zeros((0, 0), dtype=np.float32)
        return Calibration(empty, empty)

    @staticmethod
    def from_masters(shape: Tuple[int, int], flat=None, bias=None, dark=None) -> "Calibration":
        def prep(arr, name):
            if arr is None:
                return None
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 3 and a.shape[-1] == 1:
                a = a[..., 0]
            if a.ndim != 2:
                raise FrameFormatError(f"{name} master must be a 2D sensor (CFA) frame for Fast Engine")
            if a.shape != tuple(shape):
                raise FrameFormatError(f"{name} master has shape {a.shape}, lights are {tuple(shape)}")
            return a

        flat, bias, dark = prep(flat, "Flat"), prep(bias, "Bias"), prep(dark, "Dark")
        subtract = dark if dark is not None else bias
        sub = np.ascontiguousarray(subtract, dtype=np.float32) if subtract is not None else np.zeros((0, 0), np.float32)
        if flat is not None:
            den = flat - (bias if bias is not None else 0.0)
            med = float(np.median(den))
            if abs(med) < 1e-8:
                med = float(np.mean(den)) or 1.0
            den = den / med
            eps = max(1e-6, float(np.percentile(np.abs(den), 5)) * 0.1)
            den = np.where(np.abs(den) < eps, eps, den)
            mul = np.ascontiguousarray(1.0 / den, dtype=np.float32)
        else:
            mul = np.zeros((0, 0), np.float32)
        return Calibration(sub, mul)


def float_scale_for_sequence(frame: FrameSource) -> float:
    """For floating-point FITS choose the 0..1 scale the way Astro Stacker does."""
    if frame.mode not in (MODE_F32, MODE_F64):
        return frame.norm_scale
    with fits.open(frame.path, memmap=True) as hdul:
        data = np.asarray(_image_hdu(hdul).data[::7, ::7], dtype=np.float64)
    hi = float(np.nanmax(data)) if data.size else 1.0
    if hi <= 1.000001:
        return 1.0
    return 1.0 / (65535.0 if hi <= 65535.0 else hi)
