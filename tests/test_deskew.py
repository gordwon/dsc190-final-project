from __future__ import annotations

import cv2
import numpy as np
import pytest

from mangaprep.geometry import estimate_skew, rotate_keep_size, rotate_90


def draw_rect_page(angle: float = 0.0) -> np.ndarray:
    img = np.full((500, 400), 245, dtype=np.uint8)
    cv2.rectangle(img, (60, 60), (340, 440), 20, 3)
    for y in range(100, 420, 30):
        cv2.line(img, (80, y), (320, y), 30, 2)
    if angle:
        img = rotate_keep_size(img, angle, border_value=245)
    return img


def test_estimate_skew_within_tolerance() -> None:
    img = draw_rect_page(angle=1.7)
    est = estimate_skew(img, max_angle=5.0)
    # cv2 positive rotation is CCW; horizontal lines in a CCW-rotated image tilt
    # by -angle in image coordinates, so correction is rotate by -est.
    assert abs(est + 1.7) < 0.3


def test_deskew_reduces_residual() -> None:
    img = draw_rect_page(angle=-2.0)
    est = estimate_skew(img)
    corrected = rotate_keep_size(img, est, border_value=245)
    residual = estimate_skew(corrected)
    assert abs(residual) < 0.3


def test_no_lines_returns_zero() -> None:
    img = np.full((300, 300), 245, dtype=np.uint8)
    assert estimate_skew(img) == 0.0


def test_large_angle_ignored() -> None:
    img = draw_rect_page(angle=8.0)
    assert abs(estimate_skew(img, max_angle=5.0)) < 0.5


def test_rotate_90_shape_orientation() -> None:
    img = np.zeros((10, 20), dtype=np.uint8)
    img[0, 0] = 255
    r = rotate_90(img, 1)
    assert r.shape == (20, 10)
    assert r[0, 9] == 255


def draw_manga_page(slanted_divider: bool = False) -> np.ndarray:
    """Page on a gray lid: panel grid, text columns, optional slanted divider."""
    img = np.full((1000, 720), 190, dtype=np.uint8)  # lid
    img[30:970, 25:695] = 235  # page
    cv2.rectangle(img, (60, 60), (660, 460), 20, 3)
    cv2.rectangle(img, (60, 490), (660, 940), 20, 3)
    for x in range(420, 640, 28):  # vertical text columns
        for y in range(90, 300, 22):
            cv2.rectangle(img, (x, y), (x + 14, y + 14), 30, -1)
    if slanted_divider:
        # Deliberately slanted divider (~4 deg), common in manga layouts.
        cv2.line(img, (330, 60), (360, 460), 20, 3)
    return img


@pytest.mark.parametrize("angle", [0.3, -0.6, 1.2, -2.5])
def test_estimate_skew_small_flatbed_angles(angle: float) -> None:
    img = rotate_keep_size(draw_manga_page(), angle, border_value=190)
    assert abs(estimate_skew(img) + angle) <= 0.06


def test_slanted_panel_divider_is_not_skew() -> None:
    assert estimate_skew(draw_manga_page(slanted_divider=True)) == 0.0
    img = rotate_keep_size(draw_manga_page(slanted_divider=True), 0.8, border_value=190)
    assert abs(estimate_skew(img) + 0.8) <= 0.1


def test_diagonal_stripes_do_not_trigger_rotation() -> None:
    # A striped cover: strong straight edges, none of them page-aligned.
    img = np.full((1000, 700), 240, dtype=np.uint8)
    for k in range(-1000, 1700, 120):
        pts = np.array([[k, 0], [k + 60, 0], [k + 60 - 577, 1000], [k - 577, 1000]], np.int32)
        cv2.fillPoly(img, [pts], 90)
    assert estimate_skew(img) == 0.0
