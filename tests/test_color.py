from __future__ import annotations

import numpy as np
import cv2

from mangaprep.color import (
    PageStats,
    classify_page,
    compute_profile,
    flatten_background,
    normalize,
    normalize_bw,
)


def make_gradient_page(w: int = 300, h: int = 400) -> np.ndarray:
    x = np.linspace(180, 240, w, dtype=np.uint8)
    img = np.tile(x, (h, 1))
    cv2.rectangle(img, (80, 100), (220, 120), 20, -1)
    return img


def make_halftone(size: int = 400) -> np.ndarray:
    img = np.full((size, size), 240, dtype=np.uint8)
    for y in range(0, size, 8):
        for x in range(0, size, 8):
            cv2.circle(img, (x + 4, y + 4), 2, 60, -1)
    return img


def test_flatten_background_reduces_gradient() -> None:
    img = make_gradient_page()
    before = np.std(img[20:60, :].mean(axis=0))
    flat = flatten_background(img, 1.0)
    after = np.std(flat[20:60, :].mean(axis=0))
    assert after < before * 0.4


def test_flatten_background_ignores_large_dark_region() -> None:
    yy, xx = np.mgrid[0:400, 0:300]
    img = np.clip(210 + (xx / 299.0) * 35 + (yy / 399.0) * 10, 0, 255).astype(np.uint8)
    img[80:280, 60:210] = 10
    before = img.copy()
    flat = flatten_background(img, 1.0)
    black_mask = before <= 15
    assert float(np.mean(flat[black_mask])) <= float(np.mean(before[black_mask])) + 1.0
    paper = before > 180
    before_std = float(np.std(before[paper]))
    after_std = float(np.std(flat[paper]))
    assert after_std < before_std * 0.30


def test_bw_normalization_preserves_screentone() -> None:
    img = make_halftone()
    profile = compute_profile([PageStats(245, 10, (245, 245, 245), "bw")])
    out = normalize_bw(img, profile)
    assert out.shape == img.shape
    assert out.dtype == img.dtype
    # Screentones should keep substantial local variation.
    assert np.std(out) > np.std(img) * 0.80


def test_bw_levels_white_and_black() -> None:
    yy, xx = np.mgrid[0:300, 0:300]
    paper = np.clip(190 + xx / 299.0 * 35, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(paper, cv2.COLOR_GRAY2BGR)
    img[:, :, 0] = np.clip(img[:, :, 0].astype(np.int16) - 8, 0, 255).astype(np.uint8)  # yellow tint in BGR
    img[:, :, 2] = np.clip(img[:, :, 2].astype(np.int16) + 5, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (30, 30), (120, 120), (20, 20, 20), -1)
    profile = compute_profile([PageStats(245, 10, (245, 245, 245), "bw")])
    out = normalize_bw(img, profile)
    paper_out = out[200:280, 200:280]
    assert float(np.mean(paper_out)) >= 250
    ink_out = out[40:110, 40:110]
    assert float(np.mean(ink_out)) <= 15


def test_bw_volume_consistency() -> None:
    base = make_gradient_page()
    dark = np.clip(base.astype(np.int16) - 30, 0, 255).astype(np.uint8)
    light = np.clip(base.astype(np.int16) + 10, 0, 255).astype(np.uint8)
    profile = compute_profile([
        PageStats(245, 10, (245, 245, 245), "bw"),
        PageStats(200, 20, (245, 245, 245), "bw"),
    ])
    n_dark = normalize(dark, "bw", profile)
    n_light = normalize(light, "bw", profile)
    p_dark = float(np.median(n_dark[n_dark >= np.percentile(n_dark, 70)]))
    p_light = float(np.median(n_light[n_light >= np.percentile(n_light, 70)]))
    assert abs(p_dark - p_light) <= 4


def test_classify_yellowed_bw_as_bw() -> None:
    # Yellowed paper background + black text
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    img[:] = (180, 235, 245)  # BGR yellowish
    cv2.putText(img, "TEXT", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 4)
    assert classify_page(img) == "bw"


def test_classify_color_page() -> None:
    img = np.full((200, 300, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (140, 180), (30, 30, 220), -1)
    cv2.rectangle(img, (160, 20), (280, 180), (220, 40, 40), -1)
    assert classify_page(img) == "color"


def test_volume_profile_makes_pages_similar() -> None:
    dark = make_gradient_page()
    dark = np.clip(dark.astype(np.int16) - 40, 0, 255).astype(np.uint8)
    light = make_gradient_page()
    profile = compute_profile([
        PageStats(245, 10, (245, 245, 245), "bw"),
        PageStats(200, 20, (245, 245, 245), "bw"),
    ])
    n_dark = normalize(dark, "bw", profile)
    n_light = normalize(light, "bw", profile)
    assert abs(float(np.median(n_dark)) - float(np.median(n_light))) < 15


def test_normalize_output_shape_dtype() -> None:
    img = make_gradient_page()
    profile = compute_profile([PageStats(245, 10, (245, 245, 245), "bw")])
    out = normalize(img, "auto", profile)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
