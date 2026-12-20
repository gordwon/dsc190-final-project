"""Pages placed anywhere on a flatbed glass with a white lid.

Regression tests for corner-placed scans: the page covers well under half of
the sheet, sits in a corner (running off the glass on two sides), is tilted by
a fraction of a degree, and the lid has dust specks.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from mangaprep.geometry import (
    Box,
    content_skew,
    find_page,
    inscribed_box,
    rotate_keep_size,
)
from mangaprep.pipeline import Config, analyze, apply_geometry, run

CREAM = (190, 225, 245)  # BGR of yellowed manga paper
PAGE_W, PAGE_H = 900, 1350


def make_page(seed: int = 0) -> np.ndarray:
    """A manga-like page: cream paper, panel borders, screentone, text."""
    rng = np.random.default_rng(seed)
    page = np.empty((PAGE_H, PAGE_W, 3), np.uint8)
    page[:] = CREAM
    # Screentone over the whole page, as a regular dot grid in one panel and
    # paper grain everywhere (texture used to pull skew estimates to 0).
    grain = rng.normal(0, 6, (PAGE_H, PAGE_W, 1))
    page = np.clip(page.astype(np.float32) + grain, 0, 255).astype(np.uint8)
    for y in range(470, 760, 6):
        for x in range(70, 830, 6):
            cv2.circle(page, (x, y), 1, (60, 60, 60), -1)
    panels = [(60, 60, 840, 440), (60, 460, 840, 770), (60, 790, 440, 1290), (460, 790, 840, 1290)]
    for x0, y0, x1, y1 in panels:
        cv2.rectangle(page, (x0, y0), (x1, y1), (20, 20, 20), 4)
    for i in range(8):
        x = 700 - i * 30
        cv2.line(page, (x, 100), (x, 300), (30, 30, 30), 3)
    cv2.circle(page, (300, 1000), 120, (25, 25, 25), 5)
    return page


def place_on_glass(
    page: np.ndarray,
    corner: str = "bl",
    tilt: float = -0.5,
    canvas: tuple[int, int] = (2550, 1980),  # (w, h): page covers ~24%
    dust: bool = True,
) -> np.ndarray:
    """Put `page` in a corner of a white lid, rotated by `tilt` degrees (CCW)."""
    cw, ch = canvas
    img = np.full((ch, cw, 3), 255, np.uint8)
    ph, pw = page.shape[:2]
    if corner == "bl":  # runs off the glass at left and bottom, like the real scans
        x0, y0 = -12, ch - ph + 15
    elif corner == "tr":
        x0, y0 = cw - pw - 40, 30
    else:
        raise ValueError(corner)
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    w = min(pw - sx0, cw - dx0)
    h = min(ph - sy0, ch - dy0)
    img[dy0:dy0 + h, dx0:dx0 + w] = page[sy0:sy0 + h, sx0:sx0 + w]
    if tilt:
        # Rotate about the page center: lid fills what the page uncovers.
        cx, cy = x0 + pw / 2.0, y0 + ph / 2.0
        m = cv2.getRotationMatrix2D((cx, cy), tilt, 1.0)
        img = cv2.warpAffine(img, m, (cw, ch), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    if dust:
        rng = np.random.default_rng(7)
        for _ in range(12):
            x, y = int(rng.integers(1100, cw - 20)), int(rng.integers(20, ch - 20))
            cv2.circle(img, (x, y), int(rng.integers(1, 4)), (90, 90, 90), -1)
        cv2.line(img, (2000, 300), (2016, 303), (120, 120, 120), 2)  # lint
    return img


def _write(tmp_path: Path, img: np.ndarray, name: str = "p1.png") -> Path:
    d = tmp_path / "inp"
    d.mkdir(exist_ok=True)
    cv2.imwrite(str(d / name), img)
    return d


@pytest.mark.parametrize("corner", ["bl", "tr"])
def test_find_page_in_corner_ignores_dust(corner: str) -> None:
    img = place_on_glass(make_page(), corner=corner)
    pf = find_page(img)
    assert pf is not None
    b = pf.box
    # The page box must be page-sized (dust on the lid must not grow it).
    assert PAGE_W - 40 <= b.width <= PAGE_W + 30
    assert PAGE_H - 40 <= b.height <= PAGE_H + 30
    if corner == "bl":
        assert b.x0 <= 2 and b.y1 >= img.shape[0] - 2
        assert b.x1 < 1000
    else:
        assert b.x0 > 1500 and b.y0 < 60
    assert pf.bg_bgr == (255, 255, 255)
    # Paper edges against the lid give the tilt: page rotated -0.5 needs +0.5.
    assert pf.edge_angle is not None and abs(pf.edge_angle - 0.5) < 0.1


def test_find_page_ignores_dark_glass_edge_strip() -> None:
    """A page pushed into the glass corner touches the scanner's dark edge
    strip; the strip must not stretch the page box to the scan edge."""
    img = place_on_glass(make_page(), corner="bl", dust=False)
    ch = img.shape[0]
    top = ch - PAGE_H + 15  # where the page starts
    img[:top + 5, :8] = (40, 40, 40)  # dark band down the left glass edge, joined to the page
    img[:5, :300] = (40, 40, 40)  # and along the top edge in that corner
    pf = find_page(img)
    assert pf is not None
    b = pf.box
    assert abs(b.y0 - top) < 30, b
    assert PAGE_H - 40 <= b.height <= PAGE_H + 30
    assert "top" in pf.edge_sides and pf.edge_angle is not None and abs(pf.edge_angle - 0.5) < 0.1


def test_find_page_none_without_lid() -> None:
    # Already-cropped page: nothing but paper at the border.
    assert find_page(make_page()) is None
    # White paper with a dark framed panel: its margin looks like a white lid,
    # but the page must not be cropped to the frame.
    white = np.full((1400, 1000, 3), 250, np.uint8)
    cv2.rectangle(white, (80, 80), (920, 1320), (40, 40, 40), -1)
    cv2.rectangle(white, (300, 300), (700, 900), (250, 250, 250), -1)
    assert find_page(white) is None


def test_content_skew_not_pulled_to_zero_by_texture() -> None:
    page = cv2.cvtColor(make_page(), cv2.COLOR_BGR2GRAY)
    tilted = rotate_keep_size(page, -0.4, border_value=int(np.median(page)))
    inner = tilted[60:-60, 60:-60]
    est = content_skew(inner, center=0.0)
    assert est is not None and abs(est - 0.4) < 0.08


def test_inscribed_box_excludes_wedges() -> None:
    mask = np.zeros((400, 300), np.uint8)
    pts = cv2.boxPoints(((150, 200), (200, 300), 2.0)).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1)
    b = inscribed_box(mask.astype(bool), coverage=0.99)
    sub = mask[b.y0:b.y1, b.x0:b.x1]
    assert sub.mean() > 0.995
    assert b.width > 180 and b.height > 280


def test_corner_page_found_deskewed_cropped_not_spread(tmp_path: Path) -> None:
    img = place_on_glass(make_page(), corner="bl", tilt=-0.5)
    inp = _write(tmp_path, img)
    cfg = Config(input=str(inp), output=str(tmp_path / "out"), split_spreads=True, workers=1)
    plan = analyze(sorted(inp.iterdir()), cfg)
    a, box = plan.pages[0], plan.consensus[0]
    assert a.page_found
    assert not a.is_spread
    assert abs(a.skew - 0.5) < 0.12
    # Crop keeps the page (nothing of the art cut off) ...
    assert box.width >= PAGE_W - 60 and box.height >= PAGE_H - 60
    assert box.width <= PAGE_W and box.height <= PAGE_H
    # ... and, after deskew, has no lid strip or white wedge at any edge.
    crop = apply_geometry(img, a.__dict__, box, cfg)[0]
    assert len(apply_geometry(img, a.__dict__, box, cfg)) == 1
    lid = (crop[..., 0] > 235)  # cream paper has B ~190, the lid 255
    edges = [lid[:3], lid[-3:], lid[:, :3], lid[:, -3:]]
    for e in edges:
        assert e.mean() < 0.01
    # Paper color is measured from the page, not the lid.
    r, g, b = a.paper_rgb_before
    assert b < 225 and r > b + 25

    res = run(cfg)
    assert len(res.outputs) == 1
    out = cv2.imread(str(res.outputs[0]))
    assert out.shape[1] < out.shape[0]  # portrait page, not the landscape sheet


def test_page_detect_can_be_disabled(tmp_path: Path) -> None:
    img = place_on_glass(make_page(), corner="tr", tilt=0.0, dust=False)
    inp = _write(tmp_path, img)
    cfg = Config(input=str(inp), output=None, dry_run=True, page_detect=False)
    plan = analyze(sorted(inp.iterdir()), cfg)
    assert not plan.pages[0].page_found
