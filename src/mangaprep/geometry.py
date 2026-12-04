"""Geometric analysis and transforms.

Detection runs on downscaled copies for speed, then boxes/angles are mapped
back to full-resolution images. Crop uses robust statistics so one outlier
page does not distort the whole volume.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return max(0, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(0, self.y1 - self.y0)

    def clamp(self, w: int, h: int) -> "Box":
        x0 = min(max(0, self.x0), w)
        y0 = min(max(0, self.y0), h)
        x1 = min(max(x0, self.x1), w)
        y1 = min(max(y0, self.y1), h)
        return Box(x0, y0, x1, y1)

    def pad(self, px: int, w: int, h: int) -> "Box":
        return Box(self.x0 - px, self.y0 - px, self.x1 + px, self.y1 + px).clamp(w, h)

    def scale(self, f: float) -> "Box":
        return Box(
            int(round(self.x0 * f)),
            int(round(self.y0 * f)),
            int(round(self.x1 * f)),
            int(round(self.y1 * f)),
        )


def downscale(img: np.ndarray, max_side: int = 1400) -> tuple[np.ndarray, float]:
    """Downscale so longest side is max_side; returns (image, scale_factor)."""
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return img.copy(), 1.0
    scale = max_side / float(long_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA), scale


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def content_box(gray_small: np.ndarray) -> Box:
    """Detect likely page/content bounds on a downscaled grayscale image.

    Uses border sampling and dual foreground cues (Otsu + deviation from paper)
    to handle white pages, dark scanner beds, and mild shadows.
    """
    h, w = gray_small.shape[:2]
    if h == 0 or w == 0:
        return Box(0, 0, 0, 0)
    full = Box(0, 0, w, h)
    strip = max(2, int(round(min(h, w) * 0.02)))
    border = np.concatenate(
        [
            gray_small[:strip, :].ravel(),
            gray_small[-strip:, :].ravel(),
            gray_small[:, :strip].ravel(),
            gray_small[:, -strip:].ravel(),
        ]
    )
    border_med = float(np.median(border))
    paper_est = float(
        np.median(
            gray_small[
                int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)
            ]
        )
    )

    blur = cv2.GaussianBlur(gray_small, (5, 5), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Otsu gives white foreground on dark background in some cases; normalize so
    # "content-like" pixels are white.
    if np.mean(otsu) > 127:
        otsu = cv2.bitwise_not(otsu)

    # Deviation from paper catches dark content on light paper; invert for dark bed.
    paper_u8 = np.uint8(np.clip(paper_est, 0, 255))
    dev = cv2.absdiff(gray_small, np.full_like(gray_small, paper_u8))
    dev_thr = max(12, int(np.percentile(dev, 75) * 0.7))
    _, dev_mask = cv2.threshold(dev, dev_thr, 255, cv2.THRESH_BINARY)

    if border_med < 100 and paper_est > 140:
        # Dark scanner bed around light page: non-bed is candidate page/content.
        _, bed_mask = cv2.threshold(gray_small, min(180, border_med + 50), 255, cv2.THRESH_BINARY)
        mask = bed_mask
    else:
        mask = cv2.bitwise_or(otsu, dev_mask)

    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area < h * w * 0.001:
            continue
        touches = x == 0 or y == 0 or x + cw >= w or y + ch >= h
        thin = cw < w * 0.03 or ch < h * 0.03
        if touches and thin:
            continue
        keep[labels == i] = 255

    ys, xs = np.where(keep > 0)
    if len(xs) == 0 or len(ys) == 0:
        return full
    box = Box(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1).clamp(w, h)
    if box.width * box.height < 0.05 * w * h:
        return full
    # If we only found a small content island, include nearby content by
    # expanding to all foreground bbox; crop should be conservative.
    all_ys, all_xs = np.where(mask > 0)
    if len(all_xs):
        broad = Box(int(all_xs.min()), int(all_ys.min()), int(all_xs.max()) + 1, int(all_ys.max()) + 1)
        # Prefer broad when it looks like a page on dark bed; otherwise keep tight.
        if border_med < 100 and paper_est > 140:
            box = broad
    return box.clamp(w, h)


def _box_to_margins(box: Box, w: int, h: int) -> tuple[float, float, float, float]:
    return (
        box.x0 / max(1, w),
        box.y0 / max(1, h),
        (w - box.x1) / max(1, w),
        (h - box.y1) / max(1, h),
    )


def _margins_to_box(m: tuple[float, float, float, float], w: int, h: int) -> Box:
    l, t, r, b = m
    return Box(
        int(round(l * w)),
        int(round(t * h)),
        int(round(w - r * w)),
        int(round(h - b * h)),
    ).clamp(w, h)


def consensus_box(
    boxes: list[Box],
    sizes: list[tuple[int, int]],
    *,
    min_pages: int = 3,
    trim: float = 0.1,
    outlier_tol: float = 0.08,
) -> list[Box]:
    """Compute robust per-page crop boxes from per-page detections.

    Margins are normalized so slightly different page sizes compare fairly.
    Median/trimmed median resists bleed/shadow outliers; per-page boxes are
    clamped to consensus ± tolerance so one page cannot distort the volume.
    """
    if len(boxes) != len(sizes):
        raise ValueError("boxes and sizes must have same length")
    if not boxes:
        return []
    if len(boxes) < min_pages:
        return [b.clamp(w, h) for b, (w, h) in zip(boxes, sizes)]

    margins = np.array([_box_to_margins(b, w, h) for b, (w, h) in zip(boxes, sizes)], dtype=float)
    # Trimmed median for robustness.
    if trim > 0 and len(margins) >= 5:
        lo = int(np.floor(len(margins) * trim))
        hi = int(np.ceil(len(margins) * (1 - trim)))
        hi = max(hi, lo + 1)
        sorted_m = np.sort(margins, axis=0)
        consensus = np.median(sorted_m[lo:hi], axis=0)
    else:
        consensus = np.median(margins, axis=0)

    result: list[Box] = []
    for m, (w, h) in zip(margins, sizes):
        # Clamp to consensus ± tolerance so outlier bleed/shadow pages cannot
        # distort the volume frame. This may crop into true full-bleed art at
        # the extreme edge, which is the safer default for batch cleanup.
        clamped = np.clip(m, consensus - outlier_tol, consensus + outlier_tol)
        result.append(_margins_to_box(tuple(float(x) for x in clamped), w, h))
    return result


def rotate_90(img: np.ndarray, k: int) -> np.ndarray:
    """Rotate image by k*90 degrees clockwise for k in {0,1,2,3} mapping."""
    k = k % 4
    if k == 0:
        return img.copy()
    # User-facing degrees are 0/90/180/270 clockwise; numpy rot90 is CCW.
    return np.rot90(img, k=-k).copy()


def estimate_skew(gray_small: np.ndarray, max_angle: float = 5.0) -> float:
    """Estimate small page skew using robust Hough line angles.

    Uses median angle of near-horizontal/vertical long lines so diagonal art or
    screentones do not dominate. Returns 0 when evidence is weak.
    """
    if gray_small.ndim != 2:
        gray_small = _to_gray(gray_small)
    h, w = gray_small.shape[:2]
    blur = cv2.GaussianBlur(gray_small, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 150, apertureSize=3)
    min_len = int(min(h, w) * 0.15)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 1800,
        threshold=80,
        minLineLength=max(20, min_len),
        maxLineGap=10,
    )
    if lines is None:
        return 0.0
    angles: list[float] = []
    for line in lines:
        coords = line[0] if line.ndim == 2 else line
        x1, y1, x2, y2 = [int(v) for v in coords]
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = (dx * dx + dy * dy) ** 0.5
        if length < min_len:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        # Normalize to near horizontal or vertical.
        while angle > 45:
            angle -= 90
        while angle < -45:
            angle += 90
        if abs(angle) <= max_angle:
            angles.append(angle)
    if len(angles) < 5:
        return 0.0
    med = float(np.median(angles))
    if abs(med) < 0.1:
        return 0.0
    return med


def rotate_keep_size(img: np.ndarray, angle: float, border_value: int | tuple[int, int, int] = 255) -> np.ndarray:
    """Rotate image by small angle, filling exposed wedges with paper color."""
    if abs(angle) < 1e-3:
        return img.copy()
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        img,
        m,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def is_spread(
    img_small: np.ndarray,
    *,
    aspect_threshold: float = 1.2,
    gutter_check: bool = True,
    median_single_aspect: float | None = None,
) -> bool:
    """Detect two-page spread by aspect ratio, optionally confirmed by gutter."""
    gray = _to_gray(img_small)
    h, w = gray.shape[:2]
    aspect = w / max(1, h)
    ref = median_single_aspect if median_single_aspect else 0.707
    landscape = aspect >= aspect_threshold and aspect >= ref * 1.25
    if not landscape:
        return False
    if not gutter_check:
        return True
    gutter_score = _gutter_score(gray)
    if gutter_score >= 0.0:
        return True
    return aspect >= aspect_threshold * 1.3


def _gutter_profile(gray: np.ndarray) -> tuple[np.ndarray, int, int]:
    h, w = gray.shape[:2]
    center = w // 2
    band = max(2, int(w * 0.15))
    lo = max(0, center - band)
    hi = min(w, center + band)
    region = gray[:, lo:hi].astype(np.float32)
    if region.size == 0:
        return np.array([0.0]), center, center
    col_mean = region.mean(axis=0)
    # Smooth to avoid tiny noise peaks.
    k = max(3, (len(col_mean) // 20) * 2 + 1)
    col_smooth = cv2.GaussianBlur(col_mean.reshape(1, -1), (k, 1), 0).ravel()
    norm = (col_smooth - col_smooth.min()) / (np.ptp(col_smooth) + 1e-6)
    # Gutter can be bright seam or dark fold; use distance from local neighborhood.
    bright = norm
    dark = 1.0 - norm
    edges = cv2.Canny(region.astype(np.uint8), 50, 150)
    edge_density = edges.astype(np.float32).mean(axis=0)
    edge_density = cv2.GaussianBlur(edge_density.reshape(1, -1), (k, 1), 0).ravel()
    edge_density = (edge_density - edge_density.min()) / (np.ptp(edge_density) + 1e-6)
    score = np.maximum(bright, dark) * 0.7 + (1.0 - edge_density) * 0.3
    return score, lo, hi


def _gutter_score(gray: np.ndarray) -> float:
    score, _, _ = _gutter_profile(gray)
    if score.size == 0:
        return 0.0
    mid = score[len(score) // 2 - max(1, len(score) // 10) : len(score) // 2 + max(1, len(score) // 10)]
    return float(np.max(mid) - np.median(score))


def find_gutter_x(img_small: np.ndarray) -> int:
    """Locate gutter seam near horizontal center."""
    gray = _to_gray(img_small)
    h, w = gray.shape[:2]
    center = w // 2
    score, lo, hi = _gutter_profile(gray)
    if score.size == 0:
        return center
    # Prefer center if score is flat/ambiguous.
    idx = int(np.argmax(score))
    best = float(score[idx])
    med = float(np.median(score))
    if best - med < 0.02:
        return center
    # pick peak closest to center among near-best peaks; prefer tightest cluster
    near = np.where(score >= best - 0.1)[0]
    if len(near):
        xs = lo + near
        # choose the point with highest score among those closest to center
        dist = np.abs(xs - center)
        min_dist = np.min(dist)
        cand = near[dist == min_dist]
        idx = int(cand[np.argmax(score[cand])])
    return int(np.clip(lo + idx, lo, hi - 1))


def split_spread(
    img: np.ndarray, gutter_x: int, reading_order: str = "rtl"
) -> tuple[np.ndarray, np.ndarray]:
    """Split spread into two pages in reading order."""
    h, w = img.shape[:2]
    gx = int(np.clip(gutter_x, 1, w - 1))
    left = img[:, :gx]
    right = img[:, gx:]
    if reading_order == "rtl":
        return right.copy(), left.copy()
    if reading_order == "ltr":
        return left.copy(), right.copy()
    raise ValueError(f"Unknown reading_order: {reading_order}")


@dataclass(frozen=True)
class Trim:
    left: int = 0
    top: int = 0
    right: int = 0
    bottom: int = 0


def _delta_e_lab(lab1: np.ndarray, lab2: np.ndarray) -> float:
    # Approximate deltaE in OpenCV LAB units scaled to perceptual-ish range.
    d = lab1.astype(np.float32) - lab2.astype(np.float32)
    # OpenCV LAB: L*255/100, a,b 0-255 centered at 128
    d[..., 0] *= 100.0 / 255.0
    return float(np.sqrt(np.mean(np.sum(d * d, axis=-1))))


def trim_borders(
    img_small: np.ndarray,
    skew_angle: float = 0.0,
    profile_preset: str = "flatbed",
    edge_trim_pct: float | None = None,
) -> Trim:
    """Detect background strips/page edges on a downscaled image.

    Scans inward up to 8% per edge looking for a color step (deltaE>6) between
    outer and inner line bands. Also includes deskew wedge safety trim.
    """
    h, w = img_small.shape[:2]
    if h < 20 or w < 20:
        return Trim()
    default_pct = 0.005 if profile_preset == "flatbed" else 0.015
    pct = default_pct if edge_trim_pct is None else max(0.0, edge_trim_pct) / 100.0
    safety_x = int(round(w * pct))
    safety_y = int(round(h * pct))
    wedge_x = int(np.ceil(abs(np.tan(np.radians(skew_angle))) * h))
    wedge_y = int(np.ceil(abs(np.tan(np.radians(skew_angle))) * w))
    safety_x = max(safety_x, wedge_x)
    safety_y = max(safety_y, wedge_y)

    bgr = img_small if img_small.ndim == 3 else cv2.cvtColor(img_small, cv2.COLOR_GRAY2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    max_x = max(1, int(w * 0.08))
    max_y = max(1, int(h * 0.08))
    band = 6
    margin = max(2, int(min(h, w) * 0.003))

    def scan_left() -> int:
        for x in range(band, max_x - band):
            outer = lab[:, max(0, x - band):x, :]
            inner = lab[:, x:min(w, x + band), :]
            if outer.size == 0 or inner.size == 0:
                continue
            if _delta_e_lab(outer.reshape(-1, 3).mean(axis=0), inner.reshape(-1, 3).mean(axis=0)) > 6.0:
                return min(max_x, x + band + margin)
        return 0

    def scan_right() -> int:
        for x in range(band, max_x - band):
            xr = w - x
            outer = lab[:, xr:min(w, xr + band), :]
            inner = lab[:, max(0, xr - band):xr, :]
            if outer.size == 0 or inner.size == 0:
                continue
            if _delta_e_lab(outer.reshape(-1, 3).mean(axis=0), inner.reshape(-1, 3).mean(axis=0)) > 6.0:
                return min(max_x, x + band + margin)
        return 0

    def scan_top() -> int:
        for y in range(band, max_y - band):
            outer = lab[max(0, y - band):y, :, :]
            inner = lab[y:min(h, y + band), :, :]
            if outer.size == 0 or inner.size == 0:
                continue
            if _delta_e_lab(outer.reshape(-1, 3).mean(axis=0), inner.reshape(-1, 3).mean(axis=0)) > 6.0:
                return min(max_y, y + band + margin)
        return 0

    def scan_bottom() -> int:
        for y in range(band, max_y - band):
            yb = h - y
            outer = lab[yb:min(h, yb + band), :, :]
            inner = lab[max(0, yb - band):yb, :, :]
            if outer.size == 0 or inner.size == 0:
                continue
            if _delta_e_lab(outer.reshape(-1, 3).mean(axis=0), inner.reshape(-1, 3).mean(axis=0)) > 6.0:
                return min(max_y, y + band + margin)
        return 0

    left = max(safety_x, scan_left())
    right = max(safety_x, scan_right())
    top = max(safety_y, scan_top())
    bottom = max(safety_y, scan_bottom())
    # avoid trimming too much
    left = min(left, w // 4)
    right = min(right, w // 4)
    top = min(top, h // 4)
    bottom = min(bottom, h // 4)
    if left + right >= w - 10:
        left = right = safety_x
    if top + bottom >= h - 10:
        top = bottom = safety_y
    return Trim(left=left, top=top, right=right, bottom=bottom)
