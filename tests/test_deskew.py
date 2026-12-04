from __future__ import annotations

import cv2
import numpy as np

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
