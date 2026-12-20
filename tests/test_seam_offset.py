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
