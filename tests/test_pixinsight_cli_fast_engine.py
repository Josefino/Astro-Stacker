from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "AS_Stacker_PI_Plugin"))

import astro_stacker_cli as cli  # noqa: E402
from astro_stacker_app import StackSettings  # noqa: E402


def test_pixinsight_cli_parses_fast_engine_options(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "astro_stacker_cli.py",
            str(tmp_path),
            "--engine",
            "fast",
            "--fast-rejection",
            "esd",
            "--fast-engine-path",
            str(tmp_path / "fast_engine"),
        ],
    )

    args = cli.parse_args()
    settings = cli.build_settings(args, StackSettings)

    assert settings.engine == "fast"
    assert settings.fast_engine_rejection == "esd"
    assert args.fast_engine_path == tmp_path / "fast_engine"


def test_fast_engine_path_auto_detects_repository_sibling(monkeypatch, tmp_path):
    cli_dir = tmp_path / "AS_Stacker_PI_Plugin"
    package = tmp_path / "fast_engine"
    cli_dir.mkdir()
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "engine.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(cli, "__file__", str(cli_dir / "astro_stacker_cli.py"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    args = type("Args", (), {"fast_engine_path": None})()

    cli.configure_fast_engine_path(args)

    assert str(tmp_path) in sys.path


def test_missing_fast_engine_dependency_message_points_to_selected_python(tmp_path):
    cli_path = tmp_path / "AS_Stacker_PI_Plugin" / "astro_stacker_cli.py"
    cli_path.parent.mkdir(parents=True)
    (cli_path.parent / "requirements.txt").write_text("numba\n", encoding="utf-8")
    message = cli.fast_engine_dependency_error(
        "ModuleNotFoundError: No module named 'numba'",
        "/custom/venv/bin/python3",
        cli_path,
    )

    assert "/custom/venv/bin/python3\" -m pip install -r" in message
    assert "AS_Stacker_PI_Plugin/requirements.txt" in message
    assert "Fast Engine was not replaced by Classic" in message

    root_dir = tmp_path / "root-project"
    root_dir.mkdir()
    root_cli = root_dir / "astro_stacker_cli.py"
    root_message = cli.fast_engine_dependency_error("missing numba", "/python", root_cli)
    assert "packaging/requirements-base.txt" in root_message


def test_pixinsight_wrapper_passes_fast_options_without_source_probe():
    script = (Path(__file__).resolve().parents[1] / "AS_Stacker_PI_Plugin" / "AS_Stacker_PI.js").read_text(
        encoding="utf-8"
    )

    assert 'var engineValues = [ "classic", "fast" ];' in script
    assert '"--engine", engineValues[this.dialog.engineCombo.currentItem]' in script
    assert '"--fast-rejection", rejectionValues[this.dialog.fastRejectionCombo.currentItem]' in script
    assert "readASStackerTextFile" not in script
    assert "The selected CLI does not contain the Fast Engine options." not in script
