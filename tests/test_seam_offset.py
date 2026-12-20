"""Spread halves cropped separately are lined up at the seam."""

from __future__ import annotations

import numpy as np

from mangaprep.spreads import join_pages, seam_offset


def _art(h: int = 1200, w: int = 1600, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 255, np.uint8)
    for y in rng.integers(50, h - 50, 25):
        img[y:y + int(rng.integers(3, 12)), :] = int(rng.integers(0, 120))
    return img


def test_seam_offset_finds_shift_and_join_removes_it() -> None:
    art = _art()
    left, right = art[:, :800], art[:, 800:]
    shifted = np.vstack([right[30:], np.full((30, 800), 255, np.uint8)])  # right half cropped 30 rows lower
    assert seam_offset(left, shifted) == 30
    joined = join_pages(shifted, left, "rtl")  # rtl: first (earlier) page goes on the right
    assert joined.shape[0] == 1200 - 30
    assert np.array_equal(joined[:, :800], left[30:])


def test_seam_offset_zero_for_aligned_or_blank() -> None:
    art = _art()
    assert seam_offset(art[:, :800], art[:, 800:]) == 0
    blank = np.full((1200, 800), 255, np.uint8)
    assert seam_offset(blank, blank) == 0


def test_seam_offset_repeating_art_takes_nearest_repeat() -> None:
    """Evenly spaced lines repeat every period; the true small shift wins."""
    h, period = 1600, 60
    img = np.full((h, 1200), 255, np.uint8)
    for y in range(20, h, period):
        img[y:y + 6, :] = 30
    left = img[:, :600]
    right = np.vstack([img[3:, 600:], np.full((3, 600), 255, np.uint8)])
    assert seam_offset(left, right) == 3


def test_inner_margin_trims_bare_paper_sliver() -> None:
    from mangaprep.spreads import inner_margin
    page = np.full((800, 1000), 90, np.uint8)  # dark art up to the edge
    page[:, -12:] = 245  # bare paper along the cut
    assert inner_margin(page, "right") == 12
    assert inner_margin(page, "left") == 0
    light = np.full((800, 1000), 250, np.uint8)
    assert inner_margin(light, "right") == 0
