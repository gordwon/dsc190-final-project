"""Page-curl and perspective correction (`--dewarp`).

Sample images are synthetic manga pages (see test_page_detect.make_page)
bent toward the binding, photographed at an angle, or laid flat, on a white
scanner lid or a dark wooden table. Straightness is measured on the printed
panel borders, which are straight on the real page.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from mangaprep.dewarp import Warp, apply_warp, find_sheet, find_warp, trace_outline
from mangaprep.geometry import find_page, page_mask
from mangaprep.pipeline import Config, analyze, apply_geometry, run

from test_page_detect import PAGE_H, PAGE_W, make_page, place_on_glass


# ---------------------------------------------------------------------------
# Sample images
# ---------------------------------------------------------------------------


def curl(page: np.ndarray, amount: float = 40.0, width: float = 0.35, side: str = "right") -> np.ndarray:
    """Bend a page toward the binding: its edges pinch in near `side`.

    A flatbed scan of a bound book looks like this: the page lifts off the
    glass near the spine, so the top and bottom edges (and every horizontal
    panel border) curve toward the middle there.
    """
    h, w = page.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = xx / (w - 1) if side == "right" else 1 - xx / (w - 1)
    f = np.clip((t - (1 - width)) / width, 0, 1) ** 2
    cy = (h - 1) / 2.0
    sy = cy + (yy - cy) / (1 - amount / cy * f)
    return cv2.remap(page, xx, sy, cv2.INTER_LINEAR, borderValue=(255, 255, 255))


def tilt_quad(w: int, h: int, k: float = 0.06) -> np.ndarray:
    """Corners of a page photographed with its top tipped away from the camera."""
    return np.float32([[w * k, h * 0.02], [w * (1 - k * 0.3), 0], [w, h], [0, h * 0.99]])


def perspective(page: np.ndarray, k: float = 0.06) -> np.ndarray:
    h, w = page.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    m = cv2.getPerspectiveTransform(src, tilt_quad(w, h, k))
    return cv2.warpPerspective(page, m, (w, h), borderValue=(255, 255, 255))


def on_table(page: np.ndarray, size: tuple[int, int] = (1500, 1900), k: float = 0.08) -> np.ndarray:
    """A phone photo: the page in perspective on a dark wood-grain table."""
    cw, ch = size
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:ch, 0:cw]
    grain = 12 * np.sin(xx / 9.0 + 3 * np.sin(yy / 60.0)) + rng.normal(0, 5, (ch, cw))
    table = np.dstack([40 + grain, 60 + grain, 95 + grain]).clip(0, 255).astype(np.uint8)
    h, w = page.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    ox, oy = (cw - w) / 2.0, (ch - h) / 2.0
    dst = tilt_quad(w, h, k) + np.float32([ox, oy])
    m = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, m, (cw, ch))
    inside = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, (cw, ch)) > 127
    out = table.copy()
    out[inside] = warped[inside]
    return out


def _write(tmp_path: Path, img: np.ndarray, name: str = "p1.png") -> Path:
    d = tmp_path / "inp"
    d.mkdir(exist_ok=True)
    cv2.imwrite(str(d / name), img)
    return d


def border_rows(img: np.ndarray, lo: float, hi: float, x_lo: float = 0.12, x_hi: float = 0.88) -> np.ndarray:
    """Row of the darkest line within rows lo..hi (fractions), per column strip.

    Used on the top and bottom panel borders, which run the width of the page.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    y0, y1 = int(lo * h), int(hi * h)
    rows = []
    for x in np.linspace(x_lo * w, x_hi * w, 25).astype(int):
        strip = gray[y0:y1, max(0, x - 3):x + 4].astype(np.float32).mean(axis=1)
        i = int(np.argmin(strip))
        # Centroid of the ink across the line's thickness, not its darkest
        # row, which jumps between rows of a 4 px line.
        lo_i, hi_i = max(0, i - 6), min(len(strip), i + 7)
        ink = np.clip(float(np.median(strip)) - strip[lo_i:hi_i], 0, None)
        rows.append(y0 + lo_i + float(np.sum(ink * np.arange(hi_i - lo_i)) / max(float(ink.sum()), 1e-6)))
    return np.array(rows, np.float64)


def bend(img: np.ndarray) -> float:
    """Largest spread, in px, of the top and bottom panel borders' rows."""
    top = border_rows(img, 0.0, 0.12)
    # The bottom border of panels 3 and 4 (gap between them at ~49%).
    bottom = np.r_[border_rows(img, 0.88, 1.0, 0.12, 0.45), border_rows(img, 0.88, 1.0, 0.56, 0.88)]
    return float(max(np.ptp(top), np.ptp(bottom)))


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def _lid_mask(img: np.ndarray) -> np.ndarray:
    pf = find_page(img)
    assert pf is not None
    return page_mask(img, pf.bg_lab, pf.tol)


@pytest.mark.parametrize("tilt", [0.0, -0.5, 1.5])
def test_flat_page_needs_no_warp(tilt: float) -> None:
    # A flat page, however it lies on the glass, is left to plain deskew.
    img = place_on_glass(make_page(), corner="tr", tilt=tilt)
    assert find_warp(_lid_mask(img)) is None


def test_flat_page_in_corner_needs_no_warp() -> None:
    # Running off the glass on two sides: the glass edge is straight too.
    img = place_on_glass(make_page(), corner="bl", tilt=-0.5)
    assert find_warp(_lid_mask(img)) is None


def test_curl_detected() -> None:
    img = place_on_glass(curl(make_page()), corner="tr", tilt=-0.5)
    w = find_warp(_lid_mask(img))
    assert w is not None and "curl" in w.kind
    # The flattened page is page-sized, not sheet-sized.
    assert abs(w.size[0] - PAGE_W) < 0.05 * PAGE_W
    assert abs(w.size[1] - PAGE_H) < 0.05 * PAGE_H


def test_perspective_detected() -> None:
    img = place_on_glass(perspective(make_page()), corner="tr", tilt=0.0)
    w = find_warp(_lid_mask(img))
    assert w is not None and w.kind.startswith("perspective")


def test_outline_corners_follow_the_page() -> None:
    page = perspective(make_page())
    img = place_on_glass(page, corner="tr", tilt=0.0, dust=False)
    edges = trace_outline(_lid_mask(img))
    assert edges is not None
    top, bottom, _, _ = edges
    ox, oy = img.shape[1] - PAGE_W - 40, 30  # where place_on_glass put the page
    expect = tilt_quad(PAGE_W, PAGE_H) + np.float32([ox, oy])
    got = np.array([top[0], top[-1], bottom[-1], bottom[0]])
    assert np.max(np.linalg.norm(got - expect, axis=1)) < 6.0


def test_torn_notch_does_not_bend_the_outline() -> None:
    # A bite out of the top edge is an outlier, not a curl.
    page = make_page()
    img = place_on_glass(page, corner="tr", tilt=0.0, dust=False)
    x0 = img.shape[1] - PAGE_W - 40
    cv2.ellipse(img, (x0 + 450, 30), (40, 25), 0, 0, 360, (255, 255, 255), -1)
    assert find_warp(_lid_mask(img)) is None


def test_warp_roundtrip_and_scale() -> None:
    img = place_on_glass(curl(make_page()), corner="tr", tilt=-0.5)
    w = find_warp(_lid_mask(img))
    assert w is not None
    back = Warp.from_dict(w.to_dict())
    assert back.size == w.size and back.kind == w.kind
    np.testing.assert_allclose(back.top, w.top)
    half = w.scaled(0.5)
    np.testing.assert_allclose(half.left, w.left * 0.5)
    assert abs(half.size[0] - w.size[0] / 2) <= 1


def test_apply_warp_flattens_curl_and_perspective() -> None:
    samples = (
        curl(make_page()), curl(make_page(), amount=12),
        # Strong curl, bent right up to the corners: the corners must come
        # from a straight continuation of the edge, not a cubic overshoot.
        curl(make_page(), amount=60), curl(make_page(), amount=60, side="left"),
        perspective(make_page()),
    )
    for distorted in samples:
        img = place_on_glass(distorted, corner="tr", tilt=-0.5, dust=False)
        w = find_warp(_lid_mask(img))
        assert w is not None
        flat = apply_warp(img, w, fill=(255, 255, 255))
        assert bend(distorted) > 4  # the sample really is bent
        assert bend(flat) <= 1.5


def test_apply_warp_gray_and_chunked() -> None:
    img = place_on_glass(curl(make_page()), corner="tr", tilt=-0.5, dust=False)
    w = find_warp(_lid_mask(img))
    assert w is not None
    whole = apply_warp(img, w, fill=255, chunk=10_000)
    strips = apply_warp(img, w, fill=255, chunk=97)
    assert np.array_equal(whole, strips)
    gray = apply_warp(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), w, fill=255)
    assert gray.shape == whole.shape[:2]


def test_find_sheet_on_table() -> None:
    img = on_table(make_page())
    found = find_sheet(img)
    assert found is not None
    mask, bg = found
    assert 0.3 < mask.mean() < 0.6
    assert bg[2] > bg[0]  # brown wood, not paper
    w = find_warp(mask)
    assert w is not None and w.kind.startswith("perspective")


def test_find_sheet_none_for_cropped_page() -> None:
    # An already-cropped page fills the frame: nothing to trace.
    assert find_sheet(make_page()) is None
    # Dark art running off one edge of a cropped page is not a table.
    page = make_page()
    page[:, :120] = 30
    assert find_sheet(page) is None


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def test_dewarp_off_by_default(tmp_path: Path) -> None:
    img = place_on_glass(curl(make_page()), corner="tr", tilt=-0.5)
    inp = _write(tmp_path, img)
    plan = analyze(sorted(inp.iterdir()), Config(input=str(inp), dry_run=True))
    assert plan.pages[0].warp is None


def test_dewarp_leaves_flat_pages_alone(tmp_path: Path) -> None:
    img = place_on_glass(make_page(), corner="bl", tilt=-0.5)
    inp = _write(tmp_path, img)
    pages = sorted(inp.iterdir())
    off = analyze(pages, Config(input=str(inp), dry_run=True))
    on = analyze(pages, Config(input=str(inp), dry_run=True, dewarp=True))
    assert on.pages[0].warp is None
    assert on.consensus == off.consensus
    assert on.pages[0].skew == off.pages[0].skew


@pytest.mark.parametrize("kind", ["curl", "perspective"])
def test_pipeline_flattens_page_on_lid(tmp_path: Path, kind: str) -> None:
    distorted = curl(make_page()) if kind == "curl" else perspective(make_page())
    img = place_on_glass(distorted, corner="tr", tilt=-0.5)
    inp = _write(tmp_path, img)
    cfg = Config(input=str(inp), output=str(tmp_path / "out"), dewarp=True, split_spreads=True)
    plan = analyze(sorted(inp.iterdir()), cfg)
    a, box = plan.pages[0], plan.consensus[0]
    assert a.warp is not None and a.page_found and not a.is_spread
    crop = apply_geometry(img, a.__dict__, box, cfg)[0]
    # Page-sized, panel borders straight, no lid left at any edge.
    assert abs(crop.shape[1] - PAGE_W) < 0.06 * PAGE_W
    assert abs(crop.shape[0] - PAGE_H) < 0.06 * PAGE_H
    assert bend(crop) <= 1.5
    lid = crop[..., 0] > 235  # cream paper has B ~190, the lid 255
    for e in (lid[:3], lid[-3:], lid[:, :3], lid[:, -3:]):
        assert e.mean() < 0.02

    # Without --dewarp the same scan keeps its bend.
    plain_cfg = Config(input=str(inp), output=str(tmp_path / "plain"))
    plain = analyze(sorted(inp.iterdir()), plain_cfg)
    assert bend(apply_geometry(img, plain.pages[0].__dict__, plain.consensus[0], plain_cfg)[0]) > 10

    res = run(cfg)
    out = cv2.imread(str(res.outputs[0]))
    assert out.shape[0] > out.shape[1]
    assert bend(out) <= 1.5


@pytest.mark.parametrize("sample", ["curl-left", "curl-right", "perspective"])
@pytest.mark.parametrize("amount", [20, 60])
def test_off_glass_page_never_made_worse(tmp_path: Path, sample: str, amount: int) -> None:
    # Real flatbed layout: the page runs off the glass at left and bottom.
    # A clipped side hides its bend, so the page must be left to plain
    # deskew, never flattened from the visible edges alone (which bends it
    # the other way).
    page = make_page()
    if sample == "perspective":
        distorted = perspective(page, k=0.03 if amount == 20 else 0.06)
    else:
        distorted = curl(page, amount=amount, side=sample.split("-")[1])
    img = place_on_glass(distorted, corner="bl", tilt=-0.5)
    inp = _write(tmp_path, img)
    pages = sorted(inp.iterdir())
    off_cfg = Config(input=str(inp), dry_run=True)
    on_cfg = Config(input=str(inp), dry_run=True, dewarp=True)
    off, on = analyze(pages, off_cfg), analyze(pages, on_cfg)
    a = on.pages[0]
    assert a.warp is None
    assert "runs off the glass" in a.warp_skip
    assert on.consensus == off.consensus and a.skew == off.pages[0].skew
    before = apply_geometry(img, off.pages[0].__dict__, off.consensus[0], off_cfg)[0]
    after = apply_geometry(img, a.__dict__, on.consensus[0], on_cfg)[0]
    assert np.array_equal(before, after)


def test_pipeline_print_rotated_on_paper(tmp_path: Path) -> None:
    # Print rotated 0.4 deg on curled paper: the outline flattens the paper,
    # the panel borders still decide the final rotation.
    page = make_page()
    printed = cv2.warpAffine(page, cv2.getRotationMatrix2D((PAGE_W / 2, PAGE_H / 2), -0.4, 1.0),
                             (PAGE_W, PAGE_H), borderMode=cv2.BORDER_REPLICATE)
    img = place_on_glass(curl(printed), corner="tr", tilt=0.0)
    inp = _write(tmp_path, img)
    cfg = Config(input=str(inp), output=str(tmp_path / "out"), dewarp=True)
    a = analyze(sorted(inp.iterdir()), cfg).pages[0]
    assert a.warp is not None
    assert a.skew_source == "content" and abs(a.skew - 0.4) < 0.15


def test_pipeline_phone_photo_on_table(tmp_path: Path) -> None:
    img = on_table(make_page())
    inp = _write(tmp_path, img)
    cfg = Config(input=str(inp), output=str(tmp_path / "out"), dewarp=True, profile_preset="phone")
    plan = analyze(sorted(inp.iterdir()), cfg)
    a = plan.pages[0]
    assert a.warp is not None
    crop = apply_geometry(img, a.__dict__, plan.consensus[0], cfg)[0]
    assert abs(crop.shape[1] / crop.shape[0] - PAGE_W / PAGE_H) < 0.03
    assert bend(crop) <= 1.5
    # No table wood left at any edge: wood is dark, the paper is not.
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    for e in (g[:3], g[-3:], g[:, :3], g[:, -3:]):
        assert np.mean(e < 120) < 0.02


def test_dewarp_workers_match_and_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inp = _write(tmp_path, place_on_glass(curl(make_page()), corner="tr", tilt=-0.5), "p1.png")
    _write(tmp_path, place_on_glass(make_page(1), corner="bl", tilt=0.3), "p2.png")
    outs = []
    for workers in (1, 2):
        res = run(Config(input=str(inp), output=str(tmp_path / f"out{workers}"), dewarp=True, workers=workers))
        outs.append([p.read_bytes() for p in res.outputs])
    assert outs[0] == outs[1]
    _write(tmp_path, place_on_glass(curl(make_page(2)), corner="bl", tilt=-0.5), "p3.png")
    capsys.readouterr()
    run(Config(input=str(inp), dry_run=True, dewarp=True, debug_vis=True, output=str(tmp_path / "dbg")))
    text = capsys.readouterr().out
    assert "curl" in text
    # A curled page that runs off the glass is reported, not silently flat.
    assert " skip " in text
    assert "not dewarped: page 3: page runs off the glass" in text
    assert (tmp_path / "dbg" / "debug" / "debug_0001.jpg").exists()
