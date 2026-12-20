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


def test_inner_margin_ignores_blank_patch_in_one_band() -> None:
    from mangaprep.spreads import inner_margin
    page = np.full((900, 1000), 90, np.uint8)
    page[:300, -25:] = 245  # white gutter margin in the top panel only
    assert inner_margin(page, "right") == 0
    tone = np.full((900, 1000), 120, np.uint8)
    tone[400:560, -20:] = 252  # white balloon touching the seam
    assert inner_margin(tone, "right") == 0


def test_inner_margin_trims_wedge_shared_by_two_bands() -> None:
    from mangaprep.spreads import inner_margin
    page = np.full((900, 1000), 90, np.uint8)
    for y in range(900):  # blank wedge 18 px wide at the top narrowing to 3
        page[y, 1000 - (18 - y * 15 // 899):] = 250
    assert 8 <= inner_margin(page, "right") <= 14


def test_match_seam_tone_evens_step_but_leaves_different_art() -> None:
    from mangaprep.spreads import match_seam_tone
    left = np.full((900, 800), 130, np.uint8)
    right = np.full((900, 800), 140, np.uint8)
    l2, r2 = match_seam_tone(left, right)
    assert abs(int(l2[450, -1]) - int(r2[450, 0])) <= 2
    assert l2[450, 0] == 130 and r2[450, -1] == 140  # far from the seam: untouched
    diff_r = np.full((900, 800), 160, np.uint8)  # 30 levels: different art
    l3, r3 = match_seam_tone(left, diff_r)
    assert np.array_equal(l3, left) and np.array_equal(r3, diff_r)


def test_blank_strip_thin_lid_strip_vs_balloon() -> None:
    from mangaprep.spreads import blank_strip
    page = np.full((1200, 1000), 150, np.uint8)
    page[900:, -6:] = 254  # thin lid strip at the seam, lower part only
    assert blank_strip(page, "right") == 6
    balloon = np.full((1200, 1000), 150, np.uint8)
    balloon[100:400, -200:] = 254  # white balloon reaching the seam
    assert blank_strip(balloon, "right") == 0
