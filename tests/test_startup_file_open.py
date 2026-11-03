import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if "cv2" not in sys.modules:
    sys.modules["cv2"] = types.SimpleNamespace()

from astro_stacker_app import normalize_open_paths


class NormalizeOpenPathsTest(unittest.TestCase):
    def test_ignores_flags_and_keeps_supported_files(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            fit_path = tmp_path / "image.fit"
            fit_path.write_bytes(b"fake")
            text_path = tmp_path / "notes.txt"
            text_path.write_text("not a supported image", encoding="utf-8")

            paths = normalize_open_paths(["--flag", str(fit_path), str(text_path), "-x"])

            self.assertEqual(paths, [fit_path])

    def test_accepts_pathlike_objects(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            fit_path = tmp_path / "image.fits"
            fit_path.write_bytes(b"fake")

            paths = normalize_open_paths([fit_path])

            self.assertEqual(paths, [fit_path])


if __name__ == "__main__":
    unittest.main()
