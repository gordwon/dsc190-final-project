"""Geometric analysis and transforms.

Detection runs on downscaled copies for speed, then boxes/angles are mapped
back to full-resolution images. Crop uses robust statistics so one outlier
page does not distort the whole volume.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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


def _taper(shape: tuple[int, int], frac: float = 0.25) -> np.ndarray:
    """Separable Tukey window: flat center, raised-cosine falloff to 0."""
    def tukey(n: int) -> np.ndarray:
        w = np.ones(n, np.float32)
        m = max(1, int(round(n * frac)))
        ramp = 0.5 * (1 - np.cos(np.pi * (np.arange(m) + 0.5) / m))
        w[:m] = ramp
        w[n - m:] = ramp[::-1]
        return w
    h, w = shape
    return np.outer(tukey(h), tukey(w))


def _projection_scores(edges: np.ndarray, angle: float) -> tuple[float, float]:
    """Sharpness of row and column projections of `edges` rotated by angle."""
    h, w = edges.shape
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    r = cv2.warpAffine(edges, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    rows = r.sum(axis=1, dtype=np.float64)
    cols = r.sum(axis=0, dtype=np.float64)
    return float(np.dot(rows, rows)), float(np.dot(cols, cols))


def skew_evidence(gray_small: np.ndarray, max_angle: float = 5.0) -> float | None:
    """Estimate page skew in degrees by projection-profile search.

    Rotates the edge map through candidate angles and keeps the one whose row
    and column projections are sharpest: panel borders, page edges and text
    columns all line up at once. Accurate to a few hundredths of a degree,
    which matters for flatbed scans where residual skew is usually 0.2-1 deg.
    The result is the correction: rotate_keep_size(img, result) straightens
    the page. Returns None when evidence is weak or the best angle lies at
    the search limit (true skew outside +/- max_angle).
    """
    if gray_small.ndim != 2:
        gray_small = _to_gray(gray_small)
    h, w = gray_small.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    if scale < 1.0:
        gray_small = cv2.resize(gray_small, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    work_side = float(max(gray_small.shape[:2]))
    blur = cv2.GaussianBlur(gray_small, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 150) > 0
    # Keep only edges oriented near horizontal/vertical (within the search
    # range plus margin): diagonal art, speed lines and striped covers would
    # otherwise create false peaks.
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    theta = np.degrees(np.arctan2(gy, gx)) % 90.0
    off_axis = np.minimum(theta, 90.0 - theta)
    edges &= off_axis <= max_angle + 2.0
    if np.count_nonzero(edges) < 0.0005 * edges.size:
        return None
    # Slight blur widens the alignment peak so the coarse grid cannot step
    # over it; padding keeps rotation from clipping edge mass (which would
    # bias every estimate toward 0).
    edges = cv2.GaussianBlur(edges.astype(np.float32), (0, 0), 1.5)
    pad = int(np.ceil(np.sin(np.radians(max_angle + 1.0)) * max(edges.shape) / 2.0)) + 2
    edges = cv2.copyMakeBorder(edges, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    # Real skew tilts horizontal and vertical structure together; a
    # deliberately slanted panel line only affects one axis. Score rows and
    # columns separately, normalize each, and require both to agree.
    coarse_step = 0.2
    coarse = np.arange(-max_angle, max_angle + 1e-6, coarse_step)
    rc = np.array([_projection_scores(edges, a) for a in coarse])
    norm = np.median(rc, axis=0)
    if np.any(norm <= 0):
        return None
    scores = (rc[:, 0] / norm[0]) * (rc[:, 1] / norm[1])
    i = int(np.argmax(scores))
    # Gates below were calibrated on synthetic flatbed scans (page edge on a
    # lid: prominence > 7, sharpness ~3) and real already-cropped phone pages
    # (content-only evidence is weak and noisy). Below them, leaving the page
    # alone beats rotating it the wrong way.
    base = float(np.median(scores))
    if scores[i] / base < 1.3:
        return None
    if abs(coarse[i]) > max_angle - coarse_step / 2:
        return None  # best at the limit: real skew is out of range
    # True alignment is a narrow spike; italic logos and broad diagonal art
    # give a wide hump. Compare the peak with the scores ~1 degree away at
    # 1000 px; shorter lines give proportionally wider peaks.
    k = int(round(min(3.0, 1000.0 / work_side) / coarse_step))
    side = [scores[j] for j in (i - k, i + k) if 0 <= j < len(scores)]
    if side and scores[i] / float(np.mean(side)) < 1.25:
        return None
    # Each axis that carries signal must itself peak at the chosen angle. A
    # slanted panel divider can win the column axis, but at its angle the
    # row structure (panel borders, page edges) is misaligned.
    for ax in (0, 1):
        curve = rc[:, ax] / norm[ax]
        if curve.max() < 1.03:
            continue  # no structure on this axis
        lo, hi = max(0, i - k), min(len(curve), i + k + 1)
        if curve[i] < 0.97 * float(curve[lo:hi].max()):
            return None
    fine = np.arange(coarse[i] - coarse_step, coarse[i] + coarse_step + 1e-6, 0.02)
    frc = np.array([_projection_scores(edges, a) for a in fine])
    fscores = (frc[:, 0] / norm[0]) * (frc[:, 1] / norm[1])
    best = float(fine[int(np.argmax(fscores))])
    return round(best, 2)


def estimate_skew(gray_small: np.ndarray, max_angle: float = 5.0) -> float:
    """Skew correction in degrees, 0 when evidence is weak or below 0.05 deg.

    The result is the correction: rotate_keep_size(img, result) straightens
    the page. See skew_evidence for the method.
    """
    best = skew_evidence(gray_small, max_angle)
    return 0.0 if best is None or abs(best) < 0.05 else best


def content_skew(
    gray: np.ndarray,
    center: float = 0.0,
    half_range: float = 1.2,
    *,
    min_prominence: float = 0.05,
    min_drop: float = 0.1,
) -> float | None:
    """Skew of printed content (panel borders, text) inside a known page.

    For use on the page interior once the paper has been found: `center` is
    the paper-edge angle, and printed content is never rotated far from its
    paper, so only `center +/- half_range` is searched. Within that window
    rows (horizontal lines) and columns (vertical lines) are scored
    separately, because pasted-up panels and balloon text often disagree by a
    few tenths of a degree; an axis counts only with a clear, isolated peak.

    The edge map is tapered toward its border. With a hard rectangular window
    the projections of a uniformly textured page (screentone, paper grain)
    have sharp sides only at exactly 0 deg, which makes a spurious peak there
    and pulls real skew toward 0.
    Returns the correction angle, or None without clear evidence.
    """
    if gray.ndim != 2:
        gray = _to_gray(gray)
    h, w = gray.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 150) > 0
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    theta = np.degrees(np.arctan2(gy, gx)) % 90.0
    off_axis = np.minimum(theta, 90.0 - theta)
    edges &= off_axis <= abs(center) + half_range + 2.0
    if np.count_nonzero(edges) < 0.0005 * edges.size:
        return None
    em = cv2.GaussianBlur(edges.astype(np.float32), (0, 0), 1.5) * _taper(edges.shape)
    reach = abs(center) + half_range + 1.0
    pad = int(np.ceil(np.sin(np.radians(reach)) * max(em.shape) / 2.0)) + 2
    em = cv2.copyMakeBorder(em, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    step = 0.05
    angles = np.arange(center - half_range, center + half_range + 1e-9, step)
    rc = np.array([_projection_scores(em, a) for a in angles])
    k = int(round(0.4 / step))
    found: list[tuple[float, float]] = []  # (angle, strength)
    for ax in (0, 1):
        curve = rc[:, ax] / max(float(rc[:, ax].min()), 1e-9)
        i = int(np.argmax(curve))
        if i in (0, len(curve) - 1):
            continue  # rising into the window edge: no peak inside
        prom = float(curve[i] - 1.0)
        side = max(float(curve[max(0, i - k)]), float(curve[min(len(curve) - 1, i + k)]))
        drop = (float(curve[i]) - side) / max(prom, 1e-9)
        if prom < min_prominence or drop < min_drop:
            continue
        fine = np.arange(angles[i] - step, angles[i] + step + 1e-9, 0.01)
        fs = [_projection_scores(em, a)[ax] for a in fine]
        found.append((float(fine[int(np.argmax(fs))]), prom * drop))
    if not found:
        return None
    if len(found) == 2 and abs(found[0][0] - found[1][0]) <= 0.3:
        wsum = found[0][1] + found[1][1]
        return round((found[0][0] * found[0][1] + found[1][0] * found[1][1]) / wsum, 2)
    # One clear axis, or two that disagree (pasted-up panels): trust the
    # stronger, which is usually the horizontal panel borders.
    return round(max(found, key=lambda t: t[1])[0], 2)


def rotate_keep_size(img: np.ndarray, angle: float, border_value: int | tuple[int, int, int] = 255) -> np.ndarray:
    """Rotate image by small angle, filling exposed wedges with paper color."""
    if abs(angle) < 1e-3:
        return img.copy()
    h, w = img.shape[:2]
    if isinstance(border_value, (int, float)) and img.ndim == 3:
        # A bare scalar would fill only the first channel (blue wedges).
        border_value = (border_value,) * img.shape[2]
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
    detected: bool = False  # True when a real strip/corner step was found


def _edge_step(
    lab: np.ndarray,
    max_depth: int,
    *,
    band: int = 7,
    segments: int = 8,
    threshold: float = 7.0,
    min_frac: float = 0.75,
    uniform_tol: float = 10.0,
    skip: int = 0,
    paper: np.ndarray | None = None,
) -> int:
    """Find a background-to-page step (lid, bed, table) scanning from row 0.

    `lab` is oriented so the edge is row 0. Rows are split into `segments`
    and reduced to per-segment median colors. A step counts only if the
    outermost band is roughly uniform along the edge, differs from the page
    `paper` color (so a page's own margin is never trimmed), and at least
    `min_frac` of the segments find a persistent change at about the same
    depth (a straight edge). Content near the border (lettering, panel lines,
    washes, diagonal art) fails one of these. `skip` rows at the edge (fill
    wedge, safety inset) are ignored. Returns the step row, or 0 if none.
    """
    if skip:
        y = _edge_step(lab[skip:], max_depth - skip, band=band, segments=segments,
                       threshold=threshold, min_frac=min_frac, uniform_tol=uniform_tol, paper=paper)
        return y + skip if y else 0
    rows, cols = lab.shape[:2]
    depth = min(max_depth, rows)
    if depth < 3 * band + 1 or cols < segments:
        return 0
    edges = np.linspace(0, cols, segments + 1).astype(int)
    strip = lab[:depth]
    med = np.stack([np.median(strip[:, a:b], axis=1) for a, b in zip(edges[:-1], edges[1:])], axis=1)
    med[..., 0] *= 100.0 / 255.0  # OpenCV L -> L*; a/b are already ~1:1
    # A background strip starts at the edge, so each segment's outermost band
    # is its reference (this tolerates shading along the edge).
    outer = np.median(med[:band], axis=0)  # (segments, 3)
    # Background (lid, bed, table) is roughly uniform along the edge; art and
    # lettering are not.
    ref = np.median(outer, axis=0)
    if np.mean(np.linalg.norm(outer - ref, axis=1) <= uniform_tol) < min_frac:
        return 0
    # The page's own margin is the same color as its paper; a lid, bed or
    # table is not.
    if paper is not None and float(np.linalg.norm(ref - paper)) <= threshold:
        return 0
    # Per segment, the first row where the color departs from the reference
    # and stays departed for two bands (a thin line near the edge does not).
    positions = []
    for j in range(segments):
        for y in range(band, depth - 2 * band):
            in1 = np.median(med[y:y + band, j], axis=0)
            in2 = np.median(med[y + band:y + 2 * band, j], axis=0)
            if (np.linalg.norm(in1 - outer[j]) > threshold
                    and np.linalg.norm(in2 - outer[j]) > threshold):
                # A lid/bed edge is sharp: right before it the color still
                # matches the reference. A shadow or wash has drifted.
                pre = np.median(med[y - band:y, j], axis=0)
                if np.linalg.norm(pre - outer[j]) < threshold / 2:
                    positions.append(y)
                break
    if len(positions) < min_frac * segments:
        return 0
    # A real page edge is a straight line parallel to the border, so the
    # segments must agree on where it is; washes and diagonal art do not.
    pos = np.sort(np.array(positions))
    core = pos[: int(np.ceil(min_frac * segments))]
    if core[-1] - core[0] > band + 0.015 * cols:
        return 0
    return int(core[-1])


def _corner_fill(lab: np.ndarray, corner: str) -> tuple[int, int] | None:
    """Detect a uniform wedge (dark table corner, rotated fill) at a corner.

    Flood-fills from the corner over similar colors; accepts a small,
    triangle-like region that differs from what surrounds it. Returns the
    region's (width, height) or None.
    """
    h, w = lab.shape[:2]
    work = cv2.medianBlur(lab, 5)
    if corner in ("tr", "br"):
        work = work[:, ::-1]
    if corner in ("bl", "br"):
        work = work[::-1, :]
    work = np.ascontiguousarray(work)
    mask = np.zeros((h + 2, w + 2), np.uint8)
    flags = 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    cv2.floodFill(work, mask, (0, 0), (0, 0, 0), (16, 10, 10), (16, 10, 10), flags)
    region = mask[1:-1, 1:-1] > 0
    ys, xs = np.nonzero(region)
    if len(xs) == 0:
        return None
    rw, rh = int(xs.max()) + 1, int(ys.max()) + 1
    area = int(region.sum())
    if area < 0.002 * h * w:
        return None
    if min(rw / w, rh / h) > 0.15 or max(rw / w, rh / h) > 0.35:
        return None
    fill = area / float(rw * rh)
    if not 0.25 <= fill <= 0.8:
        return None
    ring = cv2.dilate(region.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~region
    if not np.any(ring):
        return None
    inside = np.median(work[region].astype(np.float32), axis=0)
    outside = np.median(work[ring].astype(np.float32), axis=0)
    d = inside - outside
    d[0] *= 100.0 / 255.0
    if float(np.linalg.norm(d)) <= 6.0:
        return None
    return rw, rh


def trim_borders(
    img_small: np.ndarray,
    skew_angle: float = 0.0,
    profile_preset: str = "flatbed",
    edge_trim_pct: float | None = None,
) -> Trim:
    """Detect background strips, corner wedges and deskew fill on a small image.

    Each edge is scanned inward up to 8% for a color step that spans most of
    the edge; the trim lands just inside it plus a 0.3% margin. Uniform
    triangular corners are trimmed along their cheaper axis. Without a
    detection only the safety inset (`edge_trim_pct`, default 0.5% flatbed /
    1.5% phone) and the deskew wedge are applied.
    """
    h, w = img_small.shape[:2]
    if h < 20 or w < 20:
        return Trim()
    default_pct = 0.005 if profile_preset == "flatbed" else 0.015
    pct = default_pct if edge_trim_pct is None else max(0.0, edge_trim_pct) / 100.0
    tan = abs(np.tan(np.radians(skew_angle)))
    safety_x = max(int(round(w * pct)), int(np.ceil(tan * h)))
    safety_y = max(int(round(h * pct)), int(np.ceil(tan * w)))

    bgr = img_small if img_small.ndim == 3 else cv2.cvtColor(img_small, cv2.COLOR_GRAY2BGR)
    if bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    labf = lab.astype(np.float32)
    band = 7
    margin = max(2, int(round(min(h, w) * 0.003)))
    max_x = max(1, int(w * 0.08))
    max_y = max(1, int(h * 0.08))

    # Page paper color: bright pixels of the central region.
    center = labf[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)].reshape(-1, 3)
    bright = center[center[:, 0] >= np.percentile(center[:, 0], 75)]
    paper = np.median(bright, axis=0)
    paper[0] *= 100.0 / 255.0
    # Skip the deskew fill wedge and the safety inset: they are trimmed
    # anyway, and a fill sliver must not become the reference color.
    found = {
        "left": _edge_step(labf.transpose(1, 0, 2), max_x, band=band, skip=safety_x, paper=paper),
        "right": _edge_step(labf[:, ::-1].transpose(1, 0, 2), max_x, band=band, skip=safety_x, paper=paper),
        "top": _edge_step(labf, max_y, band=band, skip=safety_y, paper=paper),
        "bottom": _edge_step(labf[::-1], max_y, band=band, skip=safety_y, paper=paper),
    }
    trims = {k: (v + band + margin if v else 0) for k, v in found.items()}

    for corner in ("tl", "tr", "bl", "br"):
        size = _corner_fill(lab, corner)
        if size is None:
            continue
        rw, rh = size
        side = "left" if corner[1] == "l" else "right"
        vert = "top" if corner[0] == "t" else "bottom"
        # Remove the wedge along whichever axis costs fewer pixels.
        if rw * h <= rh * w:
            trims[side] = max(trims[side], rw + margin)
        else:
            trims[vert] = max(trims[vert], rh + margin)

    detected = any(trims.values())
    left = min(max(safety_x, trims["left"]), w // 4)
    right = min(max(safety_x, trims["right"]), w // 4)
    top = min(max(safety_y, trims["top"]), h // 4)
    bottom = min(max(safety_y, trims["bottom"]), h // 4)
    return Trim(left=left, top=top, right=right, bottom=bottom, detected=detected)


# ---------------------------------------------------------------------------
# Page detection against a scanner lid or bed
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PageFind:
    """A physical page found against a uniform background (lid, bed).

    `box` is the page's bounding box in the coordinates of the image passed to
    `find_page`. `edge_angle` is the skew correction measured from the page's
    straight edges against the background (None when no edge was straight
    enough), in the same convention as `estimate_skew`. `edge_sides` names
    those edges.
    """

    box: Box
    bg_bgr: tuple[int, int, int]
    bg_lab: tuple[float, float, float]
    edge_angle: float | None
    edge_sides: tuple[str, ...]
    tol: float = 8.0  # background color tolerance (dE) used for this scan
    side_angles: dict = field(default_factory=dict)  # correction measured from each straight side alone


def _lab_star(bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 -> float Lab with L in 0..100 and a/b centered on 0."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def _as_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def background_mask(img_small: np.ndarray, bg_lab: tuple[float, float, float], tol: float = 8.0) -> np.ndarray:
    """Pixels matching the background color that connect to the image border.

    Only border-connected regions count, so white balloons or margins inside
    the page are never mistaken for the lid.
    """
    lab = _lab_star(_as_bgr(img_small))
    d = np.linalg.norm(lab - np.asarray(bg_lab, np.float32), axis=2)
    bg = (d < tol).astype(np.uint8)
    n, labels = cv2.connectedComponents(bg, connectivity=4)
    if n <= 1:
        return np.zeros(bg.shape, bool)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border = border[border > 0]
    return np.isin(labels, border)


def page_mask(img_small: np.ndarray, bg_lab: tuple[float, float, float], tol: float = 8.0) -> np.ndarray:
    """Largest connected non-background region (the page), as a bool mask.

    Dust specks and lint on the lid are separate small islands and are
    dropped, so they never grow the crop.
    """
    bg = background_mask(img_small, bg_lab, tol)
    fg = (~bg).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return np.zeros(fg.shape, bool)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    page = labels == i
    # A page pushed into a corner of the glass touches the scanner's dark
    # edge strip, a band a few px wide along the glass border; joined to the
    # page it stretches the page box to the scan edge, and the real edges
    # then sit too deep to be traced. Opening by a few percent of the image
    # removes such thin bands (the image border counts as background, so a
    # band lying on the border is removed too) while a page's corners, which
    # the square kernel fits into, and notches or tears, which it cannot
    # widen, stay as they are.
    k = max(5, int(round(min(page.shape) * 0.03)) | 1)
    opened = cv2.morphologyEx(page.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if n <= 1:
        return page
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == i


def _robust_line(t: np.ndarray, s: np.ndarray) -> tuple[float, float, float] | None:
    """Fit s = a*t + b rejecting outliers; returns (a, inlier_frac, resid)."""
    if len(t) < 20:
        return None
    keep = np.ones(len(t), bool)
    a = 0.0
    r = np.zeros(len(t))
    for _ in range(6):
        if keep.sum() < 10:
            return None
        a, b = np.polyfit(t[keep], s[keep], 1)
        r = s - (a * t + b)
        keep = np.abs(r) < max(1.0, 2.5 * float(np.median(np.abs(r[keep]))))
    return float(a), float(keep.mean()), float(np.std(r[keep]))


def page_edge_angle(mask: np.ndarray, box: Box, per_side: dict | None = None) -> tuple[float | None, tuple[str, ...]]:
    """Skew correction from the page's straight edges in `mask`.

    Each side of `box` is traced (first page pixel scanning inward). Samples
    at the image border (page runs off the glass) or deep inside (a tear or
    notch) are skipped; a side counts only if it is long, straight and mostly
    inliers, so ragged torn edges do not vote.
    """
    h, w = mask.shape
    votes: list[tuple[float, float]] = []
    sides: list[str] = []
    for side in ("top", "bottom", "left", "right"):
        if side in ("top", "bottom"):
            span = np.arange(box.x0 + box.width // 20, box.x1 - box.width // 20)
            sub = mask[box.y0:box.y1, span]
            if side == "bottom":
                sub = sub[::-1]
            has = sub.any(axis=0)
            pos = np.argmax(sub, axis=0).astype(float)
            at_border = (box.y0 == 0) if side == "top" else (box.y1 >= h)
            depth_lim = 0.1 * box.height
        else:
            span = np.arange(box.y0 + box.height // 20, box.y1 - box.height // 20)
            sub = mask[span, box.x0:box.x1]
            if side == "right":
                sub = sub[:, ::-1]
            has = sub.any(axis=1)
            pos = np.argmax(sub, axis=1).astype(float)
            at_border = (box.x0 == 0) if side == "left" else (box.x1 >= w)
            depth_lim = 0.1 * box.width
        # Distance from the image edge to each sample: a page that runs off
        # the glass has its samples on the border, which carry no angle.
        ok = has & (pos < depth_lim)
        if at_border:
            ok &= pos > 0
        t = span[ok].astype(float)
        s = pos[ok]
        if len(t) < 0.4 * len(span):
            continue
        fit = _robust_line(t, s)
        if fit is None:
            continue
        a, frac, resid = fit
        if frac < 0.7 or resid > 1.2:
            continue
        # Convert slope (inward depth per unit along the side) to a
        # correction angle in cv2 convention (positive = rotate CCW).
        ang = float(np.degrees(np.arctan(a)))
        corr = {"top": ang, "bottom": -ang, "left": -ang, "right": ang}[side]
        votes.append((corr, len(t) * frac / (resid + 0.3)))
        sides.append(side)
        if per_side is not None:
            per_side[side] = corr
    if not votes:
        return None, ()
    v = np.array(votes)
    return float(np.sum(v[:, 0] * v[:, 1]) / np.sum(v[:, 1])), tuple(sides)


def lid_color(
    img_small: np.ndarray, tol: float = 8.0, lab: np.ndarray | None = None,
) -> tuple[tuple[float, float, float], float] | None:
    """The scanner lid's Lab color and a matching tolerance, or None.

    The lid is the most common color along the image border; it must be
    uniform and near-neutral (white or gray lid, black bed) and cover a fair
    share of the border. `lab` may pass in `_lab_star(img_small)` if the
    caller already has it.
    """
    bgr = _as_bgr(img_small)
    h, w = bgr.shape[:2]
    if h < 40 or w < 40:
        return None
    if lab is None:
        lab = _lab_star(bgr)
    strip = max(2, int(round(min(h, w) * 0.01)))
    border = np.concatenate([
        lab[:strip].reshape(-1, 3), lab[-strip:].reshape(-1, 3),
        lab[:, :strip].reshape(-1, 3), lab[:, -strip:].reshape(-1, 3),
    ])
    q = np.floor(border / np.array([4.0, 4.0, 4.0], np.float32)).astype(np.int32)
    keys = (q[:, 0] + 64) * 1_000_000 + (q[:, 1] + 64) * 1000 + (q[:, 2] + 64)
    uniq, counts = np.unique(keys, return_counts=True)
    mode_key = uniq[int(np.argmax(counts))]
    in_mode = keys == mode_key
    # A lid is one flat color: neighbouring bins catch JPEG noise.
    near = np.linalg.norm(border - np.median(border[in_mode], axis=0), axis=1) < tol
    if near.mean() < 0.2:
        return None
    bg = np.median(border[near], axis=0)
    chroma = float(np.hypot(bg[1], bg[2]))
    if chroma > 6.0 or not (bg[0] >= 80.0 or bg[0] <= 25.0):
        return None
    if float(np.std(border[near][:, 0])) > 3.0:
        return None
    bg_lab = (float(bg[0]), float(bg[1]), float(bg[2]))
    # Match the lid as tightly as its own noise allows: a clean lid is nearly
    # constant, and bleached paper can sit within a few dE of it, so a loose
    # tolerance lets the background leak into white areas of the page.
    # The median is taken over border pixels near the lid color, which the
    # lid dominates; paper touching the scan edge must not inflate it.
    noise = float(np.median(np.linalg.norm(border[near] - bg, axis=1)))
    tol = float(np.clip(1.5 + 4.0 * noise, 2.5, tol))
    return bg_lab, tol


def find_page(
    img_small: np.ndarray,
    *,
    min_area: float = 0.08,
    max_area: float = 0.97,
    tol: float = 8.0,
) -> PageFind | None:
    """Find a physical page against a uniform scanner lid or bed.

    The background color is the most common color along the image border; it
    must be uniform and near-neutral (white or gray lid, black bed) and cover
    a fair share of the border. The page is then the largest region that is
    not border-connected background, wherever it lies on the glass and however
    little of it the page covers. Returns None when there is no clear lid
    (already-cropped pages, phone shots on textured tables, white paper on a
    white lid), so callers can fall back to content-based cropping.
    """
    bgr = _as_bgr(img_small)
    h, w = bgr.shape[:2]
    if h < 40 or w < 40:
        return None
    lab = _lab_star(bgr)
    lid = lid_color(bgr, tol, lab)
    if lid is None:
        return None
    bg_lab, tol = lid
    bg = np.asarray(bg_lab, np.float32)

    mask = page_mask(bgr, bg_lab, tol)
    area = float(mask.mean())
    if area < min_area:
        return None
    ys, xs = np.nonzero(mask)
    box = Box(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    if box.width * box.height > max_area * w * h:
        return None  # page fills the scan: leave thin strips to trim_borders
    # The page's paper must differ from the background, else the "page" is
    # just ink on paper that matches the lid.
    pl = lab[mask]
    bright = pl[pl[:, 0] >= np.percentile(pl[:, 0], 75)]
    paper = np.median(bright, axis=0)
    if float(np.linalg.norm(paper - bg)) < tol + 2.0:
        return None
    # On a real lid scan almost nothing inside the page matches the lid
    # (measured <0.3%). White paper whose margin merely looks like a lid
    # (an already-cropped page with a dark framed panel) is full of it.
    d_in = np.linalg.norm(pl - bg, axis=1)
    if float(np.mean(d_in < tol)) > 0.03:
        return None
    side_angles: dict = {}
    angle, sides = page_edge_angle(mask, box, side_angles)
    if not sides:
        return None  # no straight edge against the background: not a lid
    bg_bgr = tuple(int(v) for v in np.median(bgr.reshape(-1, 3)[
        background_mask(bgr, bg_lab, tol).ravel()], axis=0))
    return PageFind(box=box, bg_bgr=bg_bgr, bg_lab=bg_lab, edge_angle=angle, edge_sides=sides, tol=tol, side_angles=side_angles)  # type: ignore[arg-type]


def inscribed_box(mask: np.ndarray, coverage: float = 0.97) -> Box:
    """Largest-ish axis-aligned box inside a (nearly rectangular) mask.

    Starts from the bounding box and shrinks whichever side is least covered
    until every side is at least `coverage` inside the mask. Removes the
    wedges a tilted page leaves after deskew while tolerating small notches
    along a torn edge.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return Box(0, 0, 0, 0)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    m = mask.astype(np.float32)
    while x1 - x0 > 2 and y1 - y0 > 2:
        cov = {
            "top": float(m[y0, x0:x1].mean()),
            "bottom": float(m[y1 - 1, x0:x1].mean()),
            "left": float(m[y0:y1, x0].mean()),
            "right": float(m[y0:y1, x1 - 1].mean()),
        }
        side = min(cov, key=cov.get)  # type: ignore[arg-type]
        if cov[side] >= coverage:
            break
        if side == "top":
            y0 += 1
        elif side == "bottom":
            y1 -= 1
        elif side == "left":
            x0 += 1
        else:
            x1 -= 1
    return Box(x0, y0, x1, y1)
