from __future__ import annotations

import numpy as np

from mangaprep.geometry import Box, consensus_box, content_box, downscale, rotate_90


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
