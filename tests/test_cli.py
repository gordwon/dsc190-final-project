from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from typer.testing import CliRunner

from mangaprep.cli import app

runner = CliRunner()


def make_input(tmp_path: Path) -> Path:
    inp = tmp_path / "inp"
    inp.mkdir()
    for i in range(3):
        img = np.full((300, 220), 240 - i * 10, dtype=np.uint8)
        cv2.rectangle(img, (20, 20), (200, 280), 30, 2)
        Image.fromarray(img).save(inp / f"p{i+1}.png")
    return inp


def test_help() -> None:
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    assert "Usage:" in res.stdout
    assert "--dry-run" in res.stdout


def test_version() -> None:
    res = runner.invoke(app, ["--version"])
    assert res.exit_code == 0
    assert res.stdout.strip()


def test_dry_run(tmp_path: Path) -> None:
    inp = make_input(tmp_path)
    res = runner.invoke(app, [str(inp), "--dry-run"])
    assert res.exit_code == 0
    assert "profile" in res.stdout


def test_full_run_cbz(tmp_path: Path) -> None:
    inp = make_input(tmp_path)
    out = tmp_path / "out.cbz"
    res = runner.invoke(app, [str(inp), "-o", str(out), "--cbz", "--workers", "1"])
    assert res.exit_code == 0, res.stdout + res.stderr
    assert out.exists()
    with zipfile.ZipFile(out) as zf:
        assert len(zf.namelist()) == 3


def test_bad_input_exits_nonzero(tmp_path: Path) -> None:
    res = runner.invoke(app, [str(tmp_path / "missing"), "-o", str(tmp_path / "out")])
    assert res.exit_code != 0


def test_two_up_options(tmp_path: Path) -> None:
    inp = make_input(tmp_path)
    res = runner.invoke(app, ["--help"])
    assert "--two-up" in res.stdout
    # No lid on these pages: each scan holds one page, processed as usual.
    res = runner.invoke(app, [str(inp), "--two-up", "--dry-run", "--workers", "1"])
    assert res.exit_code == 0, res.stdout + res.stderr
    res = runner.invoke(app, [str(inp), "--two-up", "--two-up-first", "middle", "--dry-run"])
    assert res.exit_code != 0


def test_dewarp_flag(tmp_path: Path) -> None:
    res = runner.invoke(app, ["--help"])
    assert "--dewarp" in res.stdout
    inp = make_input(tmp_path)
    res = runner.invoke(app, [str(inp), "--dry-run", "--dewarp", "--workers", "1"])
    assert res.exit_code == 0, res.stdout
    assert "warp" in res.stdout
