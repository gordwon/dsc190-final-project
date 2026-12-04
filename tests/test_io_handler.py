from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mangaprep.io_handler import (
    InputError,
    discover_images,
    natural_sorted,
    open_input,
    safe_extract_zip,
    write_cbz,
    write_folder,
    write_pdf,
)


def make_image(path: Path, color=(255, 255, 255), size=(40, 60)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def test_natural_sorted() -> None:
    paths = [Path("page_10.png"), Path("page_2.png"), Path("page_1.png")]
    assert [p.name for p in natural_sorted(paths)] == ["page_1.png", "page_2.png", "page_10.png"]


def test_discover_images_ignores_non_images_and_special_dirs(tmp_path: Path) -> None:
    make_image(tmp_path / "b.png")
    make_image(tmp_path / "a.jpg")
    (tmp_path / "notes.txt").write_text("ignore")
    make_image(tmp_path / ".hidden" / "secret.png")
    make_image(tmp_path / "__MACOSX" / "junk.png")
    make_image(tmp_path / "sub" / "c.webp")
    found = discover_images(tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in found] == ["a.jpg", "b.png", "sub/c.webp"]


def test_open_input_folder_and_single_image(tmp_path: Path) -> None:
    img = make_image(tmp_path / "one.png")
    with open_input(img) as pages:
        assert pages == [img]
    folder = tmp_path / "book"
    make_image(folder / "2.png")
    make_image(folder / "1.png")
    with open_input(folder) as pages:
        assert [p.name for p in pages] == ["1.png", "2.png"]


def test_open_input_cbz_extracts_and_cleans_temp(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    make_image(src_dir / "1.png", color=(255, 0, 0))
    cbz = tmp_path / "book.cbz"
    with zipfile.ZipFile(cbz, "w") as zf:
        zf.write(src_dir / "1.png", "1.png")
    original = cbz.read_bytes()
    with open_input(cbz) as pages:
        assert len(pages) == 1
        temp_dir = pages[0].parent
        assert temp_dir.exists()
        assert pages[0].read_bytes()
    assert not temp_dir.exists()
    assert cbz.read_bytes() == original


def test_safe_extract_zip_rejects_zip_slip(tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../evil.png", b"bad")
    with pytest.raises(InputError, match="Unsafe"):
        safe_extract_zip(archive, tmp_path / "out")


def test_open_input_missing_and_unsupported(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="does not exist"):
        with open_input(tmp_path / "missing"):
            pass
    bad = tmp_path / "notes.txt"
    bad.write_text("nope")
    with pytest.raises(InputError, match="Unsupported"):
        with open_input(bad):
            pass
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(InputError, match="No supported images"):
        with open_input(empty):
            pass


def test_cbz_roundtrip_and_write_folder(tmp_path: Path) -> None:
    imgs = [make_image(tmp_path / f"img{i}.png", color=(i, i, i)) for i in range(1, 4)]
    out_dir = tmp_path / "out"
    written = write_folder(imgs, out_dir)
    assert [p.name for p in written] == ["page_0001.png", "page_0002.png", "page_0003.png"]
    cbz = tmp_path / "out.cbz"
    write_cbz(written, cbz)
    with zipfile.ZipFile(cbz) as zf:
        assert zf.namelist() == ["page_0001.png", "page_0002.png", "page_0003.png"]
        assert zf.getinfo("page_0001.png").compress_type == zipfile.ZIP_STORED


def test_write_pdf_has_header_and_page_count(tmp_path: Path) -> None:
    imgs = [make_image(tmp_path / f"p{i}.png") for i in range(3)]
    out = tmp_path / "out.pdf"
    write_pdf(imgs, out)
    data = out.read_bytes()
    assert data.startswith(b"%PDF")
    # Count page objects, excluding the Pages tree node.
    page_count = len(re.findall(br"/Type\s*/Page(?!s)\b", data))
    assert page_count == 3


import re
