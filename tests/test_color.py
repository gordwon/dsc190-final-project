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


def test_classify_unevenly_yellowed_bw_as_bw() -> None:
    # Phone scan: tint drifts from neutral gray to strong yellow-tan across the
    # page, with large black areas and mid-gray tone.
    yy, xx = np.mgrid[0:400, 0:300].astype(np.float32)
    t = xx / 299.0
    img = np.zeros((400, 300, 3), dtype=np.float32)
    img[..., 0] = 215 - 60 * t  # B drops -> yellow
    img[..., 1] = 215 - 10 * t
    img[..., 2] = 215 + 15 * t
    img[100:250, 40:200] *= 0.08  # black hair/clothing
    img[300:360, 60:260] *= 0.55  # screentone gray
    assert classify_page(np.clip(img, 0, 255).astype(np.uint8)) == "bw"


def test_classify_small_red_accent_on_yellow_paper_as_color() -> None:
    img = np.zeros((400, 300, 3), dtype=np.uint8)
    img[:] = (170, 215, 235)
    cv2.rectangle(img, (40, 40), (100, 120), (60, 30, 225), -1)  # ~4% red
    cv2.putText(img, "TEXT", (30, 300), cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 4)
    assert classify_page(img) == "color"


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


def test_color_preserves_red_and_neutralizes_paper() -> None:
    img = np.full((300, 300, 3), 245, dtype=np.uint8)
    # yellow-tinted white background
    img[:] = (210, 240, 245)  # BGR
    # red stripes
    for x in range(0, 300, 60):
        img[:, x:x+20] = (60, 30, 225)  # BGR ~ red
    profile = compute_profile([PageStats(245, 10, (245,245,245), "color")])
    out = normalize(img, "color", profile)
    # white stripes
    white = out[:, 30:50]
    wr, wg, wb = [float(np.median(white[:,:,i])) for i in [2,1,0]]
    assert wr >= 248 and wg >= 248 and wb >= 248
    assert max(wr,wg,wb) - min(wr,wg,wb) <= 4
    # red stripe chroma/hue
    red_in = img[:, 0:20]
    red_out = out[:, 0:20]
    lin = cv2.cvtColor(red_in, cv2.COLOR_BGR2LAB).astype(np.float32)
    lout = cv2.cvtColor(red_out, cv2.COLOR_BGR2LAB).astype(np.float32)
    cin = np.sqrt((lin[:,:,1]-128)**2 + (lin[:,:,2]-128)**2).mean()
    cout = np.sqrt((lout[:,:,1]-128)**2 + (lout[:,:,2]-128)**2).mean()
    assert cout >= cin * 0.95
    hin = np.degrees(np.arctan2(lin[:,:,2].mean()-128, lin[:,:,1].mean()-128))
    hout = np.degrees(np.arctan2(lout[:,:,2].mean()-128, lout[:,:,1].mean()-128))
    dh = abs((hout-hin+180)%360-180)
    assert dh <= 5
    # no teal halo near boundary: check ring around boundary
    ring = out[:, 18:23]
    lring = cv2.cvtColor(ring, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_mean = float(np.mean(lring[:,:,1]))
    b_mean = float(np.mean(lring[:,:,2]))
    assert a_mean >= 120  # not strongly green
    assert b_mean >= 120  # not strongly blue


def test_color_paper_reaches_white_under_uneven_light() -> None:
    # Dim yellowed paper with a lighting gradient; the 99th percentile sits
    # well above the paper level, which used to leave paper gray.
    light = 0.85 + 0.12 * (np.mgrid[0:300, 0:300][1] / 299.0)
    img = np.zeros((300, 300, 3), dtype=np.float32)
    img[:] = (190, 220, 232)
    img *= light[..., None]
    for x in range(0, 300, 60):
        img[:, x:x + 20] = (60, 30, 225)
    img[10:14, :] = 255  # specular glare line pushes the 99th percentile up
    img = np.clip(img, 0, 255).astype(np.uint8)
    profile = compute_profile([PageStats(245, 10, (245, 245, 245), "color")])
    out = normalize(img, "color", profile)
    for x0 in (30, 150, 270):
        white = out[40:290, x0:x0 + 20]
        rgb = [float(np.median(white[:, :, i])) for i in (2, 1, 0)]
        assert min(rgb) >= 248, rgb
        assert max(rgb) - min(rgb) <= 4, rgb


def test_normalize_output_shape_dtype() -> None:
    img = make_gradient_page()
    profile = compute_profile([PageStats(245, 10, (245, 245, 245), "bw")])
    out = normalize(img, "auto", profile)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
