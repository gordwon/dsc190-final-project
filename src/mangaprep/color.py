"""Tone normalization and page classification.

The goal is to make paper/background consistent across a volume without
destroying screentones or line art. Heavy operations use downscaled estimates.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PageStats:
    paper_white: float
    black_point: float
    paper_rgb: tuple[float, float, float]
    mode: str


@dataclass(frozen=True)
class VolumeProfile:
    bw_paper_white: float
    bw_black_point: float
    color_paper_rgb: tuple[float, float, float]
    bw_black_median: float = 10.0


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def estimate_background(gray_or_channel: np.ndarray, ksize: int | None = None) -> np.ndarray:
    """Estimate smooth paper/background illumination robustly.

    Uses tiled 90th-percentile luminance on a downscaled copy, rejects
    ink-dominated tiles, fills them from neighbors, then smooths and upsamples.
    This prevents large dark regions from contaminating the background and
    lifting blacks during flattening.
    """
    g = gray_or_channel
    if g.ndim != 2:
        g = _to_gray(g)
    h, w = g.shape[:2]
    work = g.astype(np.float32)
    max_side = 600
    scale = 1.0
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        work = cv2.resize(g, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA).astype(np.float32)
    wh, ww = work.shape[:2]
    tile = max(8, int(min(wh, ww) / 20))
    ty = max(1, int(np.ceil(wh / tile)))
    tx = max(1, int(np.ceil(ww / tile)))
    tiles = np.zeros((ty, tx), dtype=np.float32)
    for iy in range(ty):
        for ix in range(tx):
            y0, y1 = iy * tile, min(wh, (iy + 1) * tile)
            x0, x1 = ix * tile, min(ww, (ix + 1) * tile)
            block = work[y0:y1, x0:x1]
            bright = block[block >= 90]
            if bright.size >= block.size * 0.2:
                tiles[iy, ix] = float(np.percentile(bright, 90))
            else:
                tiles[iy, ix] = 0.0  # mark for fill

    # Reject ink-dominated/empty tiles.
    filled = tiles.copy()
    valid = filled > 0
    if np.any(valid):
        fill_val = float(np.median(filled[valid]))
    else:
        fill_val = float(np.median(work))
    filled[~valid] = fill_val
    for _ in range(10):
        changed = False
        new_filled = filled.copy()
        for iy in range(ty):
            for ix in range(tx):
                vals = []
                for ny in range(max(0, iy - 1), min(ty, iy + 2)):
                    for nx in range(max(0, ix - 1), min(tx, ix + 2)):
                        if ny == iy and nx == ix:
                            continue
                        vals.append(filled[ny, nx])
                if not vals:
                    continue
                neigh_med = float(np.median(vals))
                if filled[iy, ix] < 0.8 * neigh_med or not valid[iy, ix]:
                    new_filled[iy, ix] = max(new_filled[iy, ix], neigh_med)
                    if not valid[iy, ix]:
                        valid[iy, ix] = True
                        changed = True
                    elif filled[iy, ix] < 0.8 * neigh_med:
                        changed = True
        filled = new_filled
        if not changed:
            break
    global_tile_med = float(np.median(filled))
    filled = np.maximum(filled, 0.7 * global_tile_med)

    # Smooth tile map and upsample.
    tile_img = filled.astype(np.float32)
    sigma = max(1.0, min(ty, tx) / 6.0)
    tile_img = cv2.GaussianBlur(tile_img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    bg_small = cv2.resize(tile_img, (ww, wh), interpolation=cv2.INTER_CUBIC)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=max(1.0, tile / 1.5), sigmaY=max(1.0, tile / 1.5))
    bg_small = np.maximum(bg_small, 0.7 * global_tile_med)
    # Don't let dark image content pull bg down: where original is dark, push bg toward global.
    if scale != 1.0:
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        bg = bg_small
    bg = np.maximum(bg, 0.7 * global_tile_med)
    return np.clip(bg, 1, 255).astype(np.uint8)


def flatten_background(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Remove uneven lighting with a luminance gain field.

    Gain is global_median_bg/bg clamped to [0.9,1.6] and applied equally to
    all channels, so dark ink is never lifted by background contamination.
    """
    if strength <= 0:
        return img.copy()
    if img.ndim == 2:
        gray = img
    elif img.shape[2] == 4:
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    bg = estimate_background(gray).astype(np.float32)
    global_med = float(np.median(bg))
    gain = global_med / np.clip(bg, 1.0, 255.0)
    gain = np.clip(gain, 0.9, 1.6)
    gain = cv2.GaussianBlur(gain.astype(np.float32), (0, 0), sigmaX=max(3.0, min(gray.shape[:2]) / 40.0))
    if strength < 1.0:
        gain = 1.0 + (gain - 1.0) * strength
    dark_mask = gray.astype(np.float32) < 90.0
    if img.ndim == 2:
        out = np.clip(img.astype(np.float32) * gain, 0, 255)
        out[dark_mask] = np.minimum(out[dark_mask], img.astype(np.float32)[dark_mask])
        return out.astype(np.uint8)
    if img.shape[2] == 4:
        bgr = img[:, :, :3].astype(np.float32)
        alpha = img[:, :, 3:4]
        bgr = np.clip(bgr * gain[..., None], 0, 255)
        bgr[dark_mask] = np.minimum(bgr[dark_mask], img[:, :, :3].astype(np.float32)[dark_mask])
        return np.concatenate([bgr, alpha.astype(np.float32)], axis=2).astype(np.uint8)
    out = np.clip(img.astype(np.float32) * gain[..., None], 0, 255)
    out[dark_mask] = np.minimum(out[dark_mask], img.astype(np.float32)[dark_mask])
    return out.astype(np.uint8)


def classify_page(img: np.ndarray) -> str:
    """Classify page as bw or color while ignoring yellowed paper.

    Paper tint varies across a phone scan (yellowing, uneven light), so a single
    global paper color leaves residual tint that looks like color. Instead the
    local paper tint (a smooth a*/b* field estimated from bright pixels) is
    subtracted, and the page is color only if a meaningful fraction of pixels
    still has strong chroma relative to its surrounding paper.
    """
    if img.ndim == 2:
        return "bw"
    bgr = img[:, :, :3] if img.shape[2] == 4 else img
    h, w = bgr.shape[:2]
    scale = min(1.0, 600.0 / max(h, w))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l = lab[:, :, 0]
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    bright = (l >= np.percentile(l, 60)).astype(np.float32)
    sigma = max(bgr.shape[:2]) / 15.0
    weight = cv2.GaussianBlur(bright, (0, 0), sigma) + 1e-3
    local_a = cv2.GaussianBlur(a * bright, (0, 0), sigma) / weight
    local_b = cv2.GaussianBlur(b * bright, (0, 0), sigma) / weight
    local_l = cv2.GaussianBlur(l * bright, (0, 0), sigma) / weight
    # Paper tint is a reflectance effect: darker ink on tinted paper carries
    # proportionally less of the tint, so scale the expected tint by lightness.
    k = np.clip(l / np.maximum(local_l, 1.0), 0.0, 1.0)
    chroma = np.sqrt((a - k * local_a) ** 2 + (b - k * local_b) ** 2)
    frac = float(np.mean(chroma > 25.0))
    return "color" if frac > 0.005 else "bw"


def compute_page_stats(img: np.ndarray) -> PageStats:
    """Collect per-page stats used for volume-wide normalization."""
    mode = classify_page(img)
    gray = _to_gray(img)
    flat = flatten_background(gray, 1.0)
    paper_white = float(np.percentile(flat, 99.5))
    black_point = float(np.percentile(flat, 0.5))
    if img.ndim == 2:
        paper_rgb = (paper_white, paper_white, paper_white)
    else:
        bgr = img[:, :, :3]
        bright_thr = np.percentile(_to_gray(bgr), 70)
        mask = _to_gray(bgr) >= bright_thr
        if np.any(mask):
            vals = bgr[mask].reshape(-1, 3)
            med = np.median(vals, axis=0)
            paper_rgb = (float(med[2]), float(med[1]), float(med[0]))
        else:
            paper_rgb = (255.0, 255.0, 255.0)
    return PageStats(paper_white=paper_white, black_point=black_point, paper_rgb=paper_rgb, mode=mode)


def compute_profile(stats_list: list[PageStats]) -> VolumeProfile:
    """Aggregate page stats into robust volume medians."""
    if not stats_list:
        return VolumeProfile(245.0, 10.0, (245.0, 245.0, 245.0), 10.0)
    bw = [s for s in stats_list if s.mode == "bw"] or stats_list
    color = [s for s in stats_list if s.mode == "color"] or stats_list
    bw_paper = float(np.median([s.paper_white for s in bw]))
    bw_black = float(np.median([s.black_point for s in bw]))
    color_paper = tuple(float(np.median([s.paper_rgb[i] for s in color])) for i in range(3))
    return VolumeProfile(bw_paper_white=bw_paper, bw_black_point=bw_black, color_paper_rgb=color_paper, bw_black_median=bw_black)  # type: ignore


def _percentile_lut(src_black: float, src_white: float, dst_black: float, dst_white: float, gamma: float) -> np.ndarray:
    xs = np.arange(256, dtype=np.float32)
    if src_white <= src_black + 1:
        src_white = src_black + 1
    t = (xs - src_black) / (src_white - src_black)
    t = np.clip(t, 0, 1)
    if gamma and abs(gamma - 1.0) > 1e-3:
        t = np.power(t, 1.0 / gamma)
    ys = dst_black + t * (dst_white - dst_black)
    return np.clip(ys, 0, 255).astype(np.uint8)


def _apply_s_curve(x: np.ndarray, strength: float) -> np.ndarray:
    """Gentle S-curve with toe for deeper shadows; x in [0,1]."""
    if abs(strength - 1.0) < 1e-3:
        y = x
    else:
        # Sigmoid-like contrast around midtone.
        k = 1.0 + 2.5 * (strength - 1.0)
        y = 1.0 / (1.0 + np.exp(-k * (x - 0.5)))
        y0 = 1.0 / (1.0 + np.exp(-k * (0.0 - 0.5)))
        y1 = 1.0 / (1.0 + np.exp(-k * (1.0 - 0.5)))
        y = (y - y0) / (y1 - y0 + 1e-6)
    # Toe: darken below ~25% so ink lands deeper.
    toe = np.clip(x / 0.25, 0.0, 1.0)
    toe = toe * toe
    y = y * (0.55 + 0.45 * toe)
    return np.clip(y, 0.0, 1.0)


def normalize_bw(
    img: np.ndarray,
    profile: VolumeProfile,
    gamma: float = 1.0,
    contrast: float = 1.15,
    threshold: int | None = None,
    paper_white: int = 255,
) -> np.ndarray:
    """Normalize B/W page: robust flatten, levels, gamma, gentle S-curve.

    Paper is mapped near paper_white while ink/screentones are preserved.
    No 1-bit thresholding unless explicitly requested.
    """
    gray = _to_gray(img)
    flat = flatten_background(gray, 1.0).astype(np.float32)
    # Paper level: the brightest 30% of a page is paper on most pages, but on
    # a page covered mostly in grey tone it is the tone, which would then be
    # stretched to white. Take only pixels near the page's top level.
    top = float(np.percentile(flat, 99.0))
    p = float(np.median(flat[flat >= max(np.percentile(flat, 70), 0.9 * top)]))
    in_white = 0.93 * p
    in_black = float(np.percentile(flat, 0.3))
    vol_black = float(getattr(profile, "bw_black_median", profile.bw_black_point))
    in_black = float(np.clip(in_black, vol_black - 15.0, vol_black + 15.0))
    if in_white <= in_black + 1:
        in_white = in_black + 1
    x = np.clip((flat - in_black) / (in_white - in_black), 0.0, 1.0)
    if gamma and abs(gamma - 1.0) > 1e-3:
        x = np.power(x, 1.0 / max(gamma, 1e-3))
    x = _apply_s_curve(x, contrast)
    out = np.clip(x * float(paper_white), 0, 255).astype(np.uint8)
    if threshold is not None:
        t = int(np.clip(threshold, 0, 255))
        _, out = cv2.threshold(out, t, 255, cv2.THRESH_BINARY)
    return out


def normalize_color(
    img: np.ndarray,
    profile: VolumeProfile,
    gamma: float = 1.0,
    contrast: float = 1.15,
    paper_white: int = 255,
    saturation: float = 1.15,
    whiten: bool = True,
) -> np.ndarray:
    """Normalize color page while preserving saturated ink.

    Illumination is corrected from luminance only (same gain on all channels).
    White balance uses only bright low-chroma paper-like pixels, with clamped
    gains and no gray-world on red-dominant pages.
    """
    bgr = img[:, :, :3].copy() if img.shape[2] == 4 else img.copy()
    # Luminance-only illumination flattening: apply same gain to all channels.
    gray = _to_gray(bgr)
    flat = flatten_background(gray, 1.0).astype(np.float32)
    gain = flat / np.clip(gray.astype(np.float32), 1.0, 255.0)
    gain = np.clip(gain, 0.9, 1.6)
    gain = cv2.GaussianBlur(gain, (0, 0), sigmaX=25, sigmaY=25)
    bgr_f = np.clip(bgr.astype(np.float32) * gain[..., None], 0, 255)

    # White balance from paper-like pixels only.
    lab = cv2.cvtColor(bgr_f.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    l, a, b = cv2.split(lab)
    chroma = np.sqrt((a - 128.0) ** 2 + (b - 128.0) ** 2)
    bright_thr = np.percentile(l, 75)
    paper_mask = (l >= bright_thr) & (chroma < 20.0)
    if np.mean(paper_mask) < 0.03:
        wb_gains = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    else:
        means = bgr_f[paper_mask].reshape(-1, 3).mean(axis=0)
        target = float(np.mean(means))
        wb_gains = np.clip(target / np.maximum(means, 1.0), 0.85, 1.2).astype(np.float32)
    bgr_f = np.clip(bgr_f * wb_gains.reshape(1, 1, 3), 0, 255)

    # Tone in LAB.
    lab = cv2.cvtColor(bgr_f.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    l, a, b = cv2.split(lab)
    chroma = np.sqrt((a - 128.0) ** 2 + (b - 128.0) ** 2)
    # White point from paper-like pixels (bright, near-neutral after WB) so
    # paper lands at paper_white; grain just above the level clips to white.
    paper_like = (l >= np.percentile(l, 75)) & (chroma < 12.0)
    if np.mean(paper_like) >= 0.03:
        src_white = 0.97 * float(np.median(l[paper_like]))
    else:
        src_white = float(np.percentile(l, 99.0))
    dark_mask_l = l <= np.percentile(l, 5)
    low_chroma_dark = dark_mask_l & (chroma < 30)
    src_black = float(np.percentile(l[low_chroma_dark], 5)) if np.any(low_chroma_dark) else float(np.percentile(l, 0.3))
    src_black = float(np.clip(src_black, 0, 40))
    dst_white = float(paper_white) * 100.0 / 255.0
    if src_white <= src_black + 1:
        src_white = src_black + 1
    l = (l - src_black) / (src_white - src_black) * (dst_white - 2.0) + 2.0
    l = np.clip(l, 0, 100)
    if gamma and abs(gamma - 1.0) > 1e-3:
        l = np.power(l / 100.0, 1.0 / max(gamma, 1e-3)) * 100.0
    # Mild S-curve on L only
    x = l / 100.0
    x = _apply_s_curve(x, contrast)
    l = np.clip(x * 100.0, 0, 100)

    # Neutral snap: only near-neutral pixels, after WB, to remove yellow tint.
    if whiten:
        # Full snap below chroma 12, untouched above 25, smooth ramp between.
        snap = np.clip((25.0 - chroma) / (25.0 - 12.0), 0.0, 1.0)
        snap = snap * snap * (3.0 - 2.0 * snap)
        a = 128.0 + (a - 128.0) * (1.0 - snap)
        b = 128.0 + (b - 128.0) * (1.0 - snap)

    # Saturation boost, but never reduce already-saturated pixels.
    chroma2 = np.sqrt((a - 128.0) ** 2 + (b - 128.0) ** 2)
    sat_scale = np.where(chroma2 > 2.0, float(saturation), 1.0)
    a = 128.0 + (a - 128.0) * sat_scale
    b = 128.0 + (b - 128.0) * sat_scale
    # Clip chroma gently by scaling back into displayable range.
    # OpenCV 8-bit LAB: L in [0,255] maps to [0,100], a/b in [0,255].
    l8 = np.clip(l * 255.0 / 100.0, 0, 255)
    lab_out = np.clip(np.stack([l8, a, b], axis=2), 0, 255).astype(np.uint8)
    out = cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR)
    return out


def normalize(
    img: np.ndarray,
    mode: str,
    profile: VolumeProfile,
    *,
    gamma: float = 1.0,
    contrast: float = 1.15,
    threshold: int | None = None,
    paper_white: int = 255,
    saturation: float = 1.15,
    whiten: bool = True,
) -> np.ndarray:
    """Dispatch normalization by mode."""
    if mode == "auto":
        mode = classify_page(img)
    if mode == "bw":
        return normalize_bw(img, profile, gamma=gamma, contrast=contrast, threshold=threshold, paper_white=paper_white)
    if mode == "color":
        return normalize_color(img, profile, gamma=gamma, contrast=contrast, paper_white=paper_white, saturation=saturation, whiten=whiten)
    raise ValueError(f"Unknown mode: {mode}")
