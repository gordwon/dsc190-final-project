from __future__ import annotations

import cv2
import pytest
import numpy as np

from mangaprep.geometry import Box, consensus_box, content_box, downscale, rotate_90, trim_borders, rotate_keep_size


def test_box_ops() -> None:
    b = Box(10, 20, 110, 220)
    assert b.width == 100 and b.height == 200
    assert b.pad(5, 200, 300) == Box(5, 15, 115, 225)
    assert b.clamp(100, 100) == Box(10, 20, 100, 100)
    assert b.scale(2.0) == Box(20, 40, 220, 440)


def test_downscale() -> None:
    img = np.zeros((2000, 1000, 3), dtype=np.uint8)
    small, scale = downscale(img, max_side=1000)
    assert small.shape[:2] == (1000, 500)
    assert abs(scale - 0.5) < 1e-6


def test_content_box_white_page_black_border() -> None:
    img = np.zeros((500, 400), dtype=np.uint8)
    img[40:460, 30:370] = 245
    box = content_box(img)
    assert abs(box.x0 - 30) <= 8
    assert abs(box.y0 - 40) <= 8
    assert abs(box.x1 - 370) <= 8
    assert abs(box.y1 - 460) <= 8


def test_content_box_dark_scanner_bed() -> None:
    img = np.full((600, 500), 30, dtype=np.uint8)
    img[50:550, 60:440] = 240
    # add some content
    img[120:500, 100:400] = 245
    img[150:180, 120:360] = 20
    box = content_box(img)
    assert box.x0 >= 45 and box.x0 <= 75
    assert box.y0 >= 35 and box.y0 <= 65
    assert box.x1 >= 425 and box.x1 <= 455
    assert box.y1 >= 535 and box.y1 <= 565


def test_consensus_ignores_outlier_bleed() -> None:
    normal = Box(30, 40, 370, 560)
    boxes = [normal for _ in range(9)]
    sizes = [(400, 600) for _ in range(9)]
    # Outlier: dark bleed reaches edge on right/bottom
    boxes.append(Box(30, 40, 400, 600))
    sizes.append((400, 600))
    res = consensus_box(boxes, sizes, min_pages=3, trim=0.1, outlier_tol=0.08)
    # Normal pages should remain close to normal
    for b in res[:9]:
        assert abs(b.x0 - 30) <= 3
        assert abs(b.y0 - 40) <= 3
        assert abs(b.x1 - 370) <= 12
        assert abs(b.y1 - 560) <= 12
    # Outlier page should not distort the volume; it may keep its own bleed
    # as long as it stays within tolerance of consensus.
    out = res[-1]
    assert out.x1 >= 368  # within tol of consensus, not shrunken
    assert out.y1 >= 558


def test_consensus_few_pages_uses_per_page() -> None:
    boxes = [Box(10, 10, 90, 90), Box(20, 20, 80, 80)]
    sizes = [(100, 100), (100, 100)]
    res = consensus_box(boxes, sizes, min_pages=3)
    assert res == boxes


def test_rotate_90() -> None:
    img = np.zeros((10, 20, 3), dtype=np.uint8)
    img[0, 0] = [1, 2, 3]
    r = rotate_90(img, 1)
    assert r.shape[:2] == (20, 10)
    assert rotate_90(img, 0).shape == img.shape


def test_trim_borders_removes_strips_and_corner() -> None:
    img = np.full((400, 300, 3), 245, dtype=np.uint8)
    img[:, :9] = (200, 180, 255)  # lavender left 3%
    img[:, -6:] = (180, 210, 230)  # tan right 2%
    # dark triangular corner top-right
    for y in range(80):
        img[y, 260 + y//2:] = 30
    t = trim_borders(img, skew_angle=0.0, profile_preset="flatbed")
    assert t.left >= 9
    assert t.right >= 6
    assert t.detected
    kept = img[t.top:400 - t.bottom, t.left:300 - t.right]
    assert kept.min() > 100  # dark corner gone
    lab = cv2.cvtColor(kept, cv2.COLOR_BGR2LAB).astype(np.float32)
    assert np.abs(lab[..., 1:] - 128).max() < 6  # no lavender/tan left


def test_trim_borders_ignores_content_near_edges() -> None:
    # Like a cover with a column of lettering near the left edge, a title
    # near the top, and a panel border near the bottom: none is a strip.
    img = np.full((600, 400, 3), 235, dtype=np.uint8)
    cv2.rectangle(img, (6, 40), (60, 330), (60, 30, 225), -1)  # red lettering
    cv2.putText(img, "TITLE", (250, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    cv2.rectangle(img, (20, 400), (380, 575), (20, 20, 20), 3)  # panel border
    t = trim_borders(img, skew_angle=0.0, profile_preset="phone")
    assert not t.detected
    assert (t.left, t.top, t.right, t.bottom) == (6, 9, 6, 9)  # 1.5% safety only


def test_trim_borders_full_bleed_minimal() -> None:
    img = np.full((400, 300, 3), 120, dtype=np.uint8)
    noise = np.random.default_rng(0).integers(-5, 6, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16)+noise,0,255).astype(np.uint8)
    t = trim_borders(img, skew_angle=0.0, profile_preset="flatbed", edge_trim_pct=0.5)
    assert t.left <= int(300*0.02)
    assert t.right <= int(300*0.02)
    assert t.top <= int(400*0.02)
    assert t.bottom <= int(400*0.02)


def test_trim_borders_handles_deskew_wedge() -> None:
    img = np.full((400, 300), 245, dtype=np.uint8)
    rotated = rotate_keep_size(img, 1.5, border_value=30)
    t = trim_borders(rotated, skew_angle=1.5, profile_preset="flatbed")
    cropped = rotated[t.top:400-t.bottom, t.left:300-t.right]
    assert np.min(cropped) > 100


def make_flatbed_scan(lid: tuple[int, int, int], angle: float = 0.0, seed: int = 0) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Aged manga page on a scanner lid/bed with uneven margins and noise.

    Returns the scan (BGR) and the lid margins (l, t, r, b) in pixels.
    """
    rng = np.random.default_rng(seed)
    H, W = 1400, 1000
    ml, mt, mr, mb = 30, 25, 55, 45
    scan = np.full((H, W, 3), lid, dtype=np.float32)
    ph, pw = H - mt - mb, W - ml - mr
    page = np.full((ph, pw, 3), (196, 214, 226), dtype=np.float32)  # aged paper
    # Edge yellowing and a soft shadow along the bound (left) side.
    xx = np.arange(pw, dtype=np.float32)
    page *= (1.0 - 0.10 * np.exp(-xx / 25.0))[None, :, None]
    # Panels: borders 40px inside the page edge, gray tone and black fill.
    cv2.rectangle(page, (40, 40), (pw - 40, ph // 2), (25, 25, 25), 4)
    cv2.rectangle(page, (40, ph // 2 + 30), (pw - 40, ph - 40), (25, 25, 25), 4)
    page[80:300, 80:400] *= 0.55
    page[ph // 2 + 80:ph - 120, 300:600] = 20
    scan[mt:mt + ph, ml:ml + pw] = page
    scan += rng.normal(0, 3.0, scan.shape)
    scan = np.clip(scan, 0, 255).astype(np.uint8)
    scan = cv2.GaussianBlur(scan, (3, 3), 0)
    if angle:
        scan = rotate_keep_size(scan, angle, border_value=tuple(int(v) for v in lid))
    return scan, (ml, mt, mr, mb)


@pytest.mark.parametrize("lid", [(248, 248, 248), (190, 190, 190), (18, 18, 18)], ids=["white-lid", "gray-lid", "black-bed"])
@pytest.mark.parametrize("angle", [0.0, 0.6])
def test_trim_borders_flatbed_lid(lid: tuple[int, int, int], angle: float) -> None:
    scan, margins = make_flatbed_scan(lid, angle)
    t = trim_borders(scan, skew_angle=angle, profile_preset="flatbed")
    got = (t.left, t.top, t.right, t.bottom)
    assert t.detected
    for g, m, dim in zip(got, margins, (1000, 1400, 1000, 1400)):
        assert g >= m, (got, margins)  # lid removed
        assert g <= m + 40 + 0.01 * dim, (got, margins)  # page content kept (panels start 40px in)
    kept = scan[t.top:1400 - t.bottom, t.left:1000 - t.right].astype(np.float32)
    ring = np.concatenate([kept[:3].reshape(-1, 3), kept[-3:].reshape(-1, 3),
                           kept[:, :3].reshape(-1, 3), kept[:, -3:].reshape(-1, 3)])
    lid_like = np.linalg.norm(ring - np.array(lid, np.float32), axis=1) < 12
    assert lid_like.mean() < 0.01  # no lid strip along any kept edge
