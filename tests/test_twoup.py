"""Two pages on one scan (--two-up)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from mangaprep.geometry import Box, rotate_90
from mangaprep.pipeline import Config, run
from mangaprep.twoup import find_two_pages, raw_box, two_up_order

from test_page_detect import PAGE_H, PAGE_W, make_page


def marked_page(n: int) -> np.ndarray:
    """A manga-like page with `n` black squares along its top margin."""
    page = make_page(seed=n)
    for k in range(n):
        x = 80 + k * 60
        cv2.rectangle(page, (x, 15), (x + 35, 45), (0, 0, 0), -1)
    return page


def marks(img: np.ndarray) -> int:
    """Count the black squares in a rendered page's top margin."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    band = g[: int(h * 0.04), : int(w * 0.9)] < 100
    cols = band.sum(axis=0) > band.shape[0] * 0.3
    return int(np.count_nonzero(np.diff(cols.astype(np.int8)) == 1) + cols[0])


def glass(first: np.ndarray, second: np.ndarray, tilt: float = 0.0) -> np.ndarray:
    """Two upright pages side by side on a white lid, the left one in the
    corner, with a strip of lid between them; then turned sideways as a
    flatbed scans it (the user fixes that with --rotate 270)."""
    ch, cw = PAGE_H + 120, 2 * PAGE_W + 300
    img = np.full((ch, cw, 3), 255, np.uint8)
    img[0:PAGE_H, 0:PAGE_W] = first
    x = PAGE_W + 140
    img[60:60 + PAGE_H, x:x + PAGE_W] = second
    if tilt:
        x0 = PAGE_W + 70  # rotate the right-hand page within its half of the glass
        m = cv2.getRotationMatrix2D((x - x0 + PAGE_W / 2, 60 + PAGE_H / 2), tilt, 1.0)
        img[:, x0:] = cv2.warpAffine(np.ascontiguousarray(img[:, x0:]), m, (cw - x0, ch), borderValue=(255, 255, 255))
    return rotate_90(img, 1)  # 90 clockwise: --rotate 270 turns it back


def test_find_two_pages_splits_in_the_lid_gap() -> None:
    img = rotate_90(glass(marked_page(1), marked_page(2)), 3)
    small = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
    regions = find_two_pages(small)
    assert len(regions) == 2
    cut = regions[0].x1
    assert regions[1].x0 == cut and regions[0].x0 == 0 and regions[1].x1 == small.shape[1]
    # In the strip of lid between the pages, not through either.
    assert PAGE_W // 2 < cut < (PAGE_W + 140) // 2


def test_find_two_pages_tilted_page() -> None:
    img = rotate_90(glass(marked_page(1), marked_page(2), tilt=2.0), 3)
    regions = find_two_pages(img)
    assert len(regions) == 2
    assert PAGE_W < regions[0].x1 < PAGE_W + 140


def test_one_page_and_dust_is_one_region() -> None:
    img = np.full((PAGE_H + 100, 2 * PAGE_W + 300, 3), 255, np.uint8)
    img[0:PAGE_H, 0:PAGE_W] = make_page()
    cv2.circle(img, (PAGE_W + 500, 400), 6, (80, 80, 80), -1)  # dust
    cv2.rectangle(img, (PAGE_W + 300, 900), (PAGE_W + 380, 960), (200, 220, 240), -1)  # scrap
    assert find_two_pages(img) == [Box(0, 0, img.shape[1], img.shape[0])]


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_raw_box_inverts_rotation(k: int) -> None:
    raw = np.arange(7 * 5).reshape(7, 5)  # h=7, w=5
    up = rotate_90(raw, k)
    b = Box(1, 2, 3, 6) if up.shape[0] >= 6 else Box(1, 1, 6, 4)
    r = raw_box(b, k, raw.shape[1], raw.shape[0])
    assert sorted(up[b.y0:b.y1, b.x0:b.x1].ravel()) == sorted(raw[r.y0:r.y1, r.x0:r.x1].ravel())


def test_two_up_order() -> None:
    # Fronts (1, 3) then backs (2, 4); a lone sheet at the end.
    assert two_up_order([2, 2, 2, 2]) == [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 0), (2, 1), (3, 1)]
    assert two_up_order([2, 2, 1, 1]) == [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 0)]
    assert two_up_order([2, 2, 2]) == [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (2, 1)]
    assert two_up_order([2, 1], "sequential") == [(0, 0), (0, 1), (1, 0)]


def _write(d: Path, name: str, img: np.ndarray) -> None:
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / name), img)


def test_two_up_volume_in_page_order(tmp_path: Path) -> None:
    inp = tmp_path / "inp"
    # Two sheets: fronts are pages 1 and 3, backs are pages 2 and 4.
    _write(inp, "scan_001.png", glass(marked_page(1), marked_page(3)))
    _write(inp, "scan_002.png", glass(marked_page(2), marked_page(4), tilt=-0.6))
    out = tmp_path / "out"
    run(Config(input=str(inp), output=str(out), rotate=270, two_up=True, workers=2))
    pages = sorted(out.glob("page_*.png"))
    assert [marks(cv2.imread(str(p))) for p in pages] == [1, 2, 3, 4]
    for p in pages:
        h, w = cv2.imread(str(p)).shape[:2]
        assert abs(w - PAGE_W) < 40 and abs(h - PAGE_H) < 40


def test_two_up_first_right_and_sequential(tmp_path: Path) -> None:
    inp = tmp_path / "inp"
    _write(inp, "scan_001.png", glass(marked_page(2), marked_page(1)))
    out = tmp_path / "out"
    run(Config(input=str(inp), output=str(out), rotate=270, two_up=True, two_up_first="right", two_up_order="sequential"))
    assert [marks(cv2.imread(str(p))) for p in sorted(out.glob("page_*.png"))] == [1, 2]


def test_two_up_matches_one_page_scan(tmp_path: Path) -> None:
    """A page cut from a two-up scan comes out like the same page scanned alone."""
    first, second = marked_page(1), marked_page(2)
    two = glass(first, second)
    one = two.copy()
    one[: one.shape[0] // 2] = 255  # the right-hand page only (scan is sideways)
    _write(tmp_path / "two", "s.png", two)
    _write(tmp_path / "one", "s.png", one)
    run(Config(input=str(tmp_path / "two"), output=str(tmp_path / "o2"), rotate=270, two_up=True, two_up_order="sequential"))
    run(Config(input=str(tmp_path / "one"), output=str(tmp_path / "o1"), rotate=270))
    a = cv2.imread(str(tmp_path / "o1" / "page_0001.png"), 0)
    b = cv2.imread(str(tmp_path / "o2" / "page_0002.png"), 0)
    # The cut-out region is smaller than the whole scan, so the page is found
    # at a finer scale: the crop may be a few px larger, never smaller.
    for n in (0, 1):
        assert 0 <= b.shape[n] - a.shape[n] <= 0.02 * a.shape[n]
    # Same pixels: compare the middle of the page at the best alignment.
    h, w = a.shape[0] - 40, a.shape[1] - 40
    core = b[20:20 + h, 20:20 + w].astype(int)
    diff = min(
        float(np.abs(a[20 + dy:20 + dy + h, 20 + dx:20 + dx + w].astype(int) - core).mean())
        for dy in range(-12, 13, 1) for dx in range(-12, 13, 1)
    )
    assert diff < 2.0
