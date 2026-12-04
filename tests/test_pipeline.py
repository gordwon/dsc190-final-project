from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from mangaprep.pipeline import Config, run


def hash_dir(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(folder).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def make_page(path: Path, idx: int) -> None:
    img = np.full((500, 350), 230 - idx * 5, dtype=np.uint8)
    cv2.rectangle(img, (30, 30), (320, 470), 20, 2)
    cv2.putText(img, str(idx), (120, 260), cv2.FONT_HERSHEY_SIMPLEX, 3, 40, 5)
    if idx == 2:
        # skewed
        m = cv2.getRotationMatrix2D((175, 250), 1.5, 1.0)
        img = cv2.warpAffine(img, m, (350, 500), borderValue=230)
    if idx == 3:
        # scanner border
        canvas = np.full((560, 410), 30, dtype=np.uint8)
        canvas[30:530, 30:380] = img
        img = canvas
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)


def make_spread(path: Path) -> None:
    img = np.full((500, 900), 240, dtype=np.uint8)
    img[:, 448:452] = 220
    cv2.rectangle(img, (40, 40), (430, 460), 30, 3)
    cv2.rectangle(img, (470, 40), (860, 460), 30, 3)
    Image.fromarray(img).save(path)


def build_input(tmp_path: Path) -> Path:
    inp = tmp_path / "inp"
    for i in range(1, 6):
        make_page(inp / f"p{i}.png", i)
    make_spread(inp / "p6_spread.png")
    return inp


def test_pipeline_workers_deterministic_and_non_mutating(tmp_path: Path) -> None:
    inp = build_input(tmp_path)
    before = hash_dir(inp)
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    cfg1 = Config(input=str(inp), output=str(out1), mode="bw", workers=1, split_spreads=True)
    cfg2 = Config(input=str(inp), output=str(out2), mode="bw", workers=2, split_spreads=True)
    r1 = run(cfg1)
    r2 = run(cfg2)
    assert hash_dir(inp) == before
    assert [p.name for p in r1.outputs] == [p.name for p in r2.outputs]
    assert len(r1.outputs) == len(r2.outputs)
    for a, b in zip(r1.outputs, r2.outputs):
        assert a.read_bytes() == b.read_bytes()


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    inp = build_input(tmp_path)
    out = tmp_path / "dry"
    cfg = Config(input=str(inp), output=str(out), dry_run=True)
    res = run(cfg)
    assert res.outputs == []
    assert not out.exists()


def test_cbz_output_sequential(tmp_path: Path) -> None:
    inp = build_input(tmp_path)
    out = tmp_path / "book.cbz"
    cfg = Config(input=str(inp), output=str(out), cbz=True, workers=1)
    res = run(cfg)
    assert res.outputs and res.outputs[0].exists()
    with zipfile.ZipFile(res.outputs[0]) as zf:
        names = zf.namelist()
    assert names == sorted(names)
    assert names[0].startswith("page_0001")


def test_debug_vis_creates_files(tmp_path: Path) -> None:
    inp = build_input(tmp_path)
    out = tmp_path / "out"
    cfg = Config(input=str(inp), output=str(out), debug_vis=True, workers=1)
    run(cfg)
    dbg = out / "debug"
    assert dbg.exists()
    assert list(dbg.glob("debug_*.jpg"))
