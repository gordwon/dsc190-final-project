from __future__ import annotations

import cv2
import numpy as np

from mangaprep.geometry import find_gutter_x, is_spread, split_spread


def make_spread(w: int = 1200, h: int = 800) -> np.ndarray:
    img = np.full((h, w), 245, dtype=np.uint8)
    img[:, w // 2 - 2 : w // 2 + 2] = 230
    cv2.rectangle(img, (80, 80), (w // 2 - 60, h - 80), 30, 3)
    cv2.rectangle(img, (w // 2 + 60, 80), (w - 80, h - 80), 30, 3)
    return img


def test_spread_detected_and_split_rtl_ltr() -> None:
    img = make_spread()
    assert is_spread(img, aspect_threshold=1.2)
    gx = find_gutter_x(img)
    assert abs(gx - img.shape[1] // 2) < 20
    first, second = split_spread(img, gx, reading_order="rtl")
    assert abs(first.shape[1] - second.shape[1]) <= 4
    assert np.mean(first) < 250  # has content
    left, right = split_spread(img, gx, reading_order="ltr")
    assert left.shape == second.shape
    assert right.shape == first.shape


def test_portrait_not_flagged() -> None:
    img = np.full((1200, 800), 245, dtype=np.uint8)
    cv2.rectangle(img, (80, 80), (720, 1120), 30, 3)
    assert not is_spread(img, aspect_threshold=1.2)
