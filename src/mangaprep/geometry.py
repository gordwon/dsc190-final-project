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


def _projection_scores(edges: np.ndarray, angle: float) -> tuple[float, float]:
    """Sharpness of row and column projections of `edges` rotated by angle."""
    h, w = edges.shape
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    r = cv2.warpAffine(edges, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    rows = r.sum(axis=1, dtype=np.float64)
    cols = r.sum(axis=0, dtype=np.float64)
    return float(np.dot(rows, rows)), float(np.dot(cols, cols))


def estimate_skew(gray_small: np.ndarray, max_angle: float = 5.0) -> float:
    """Estimate page skew in degrees by projection-profile search.

    Rotates the edge map through candidate angles and keeps the one whose row
    and column projections are sharpest: panel borders, page edges and text
    columns all line up at once. Accurate to a few hundredths of a degree,
    which matters for flatbed scans where residual skew is usually 0.2-1 deg.
    The result is the correction: rotate_keep_size(img, result) straightens
    the page. Returns 0 when evidence is weak or the best angle lies at the
    search limit (true skew outside +/- max_angle).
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
        return 0.0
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
        return 0.0
    scores = (rc[:, 0] / norm[0]) * (rc[:, 1] / norm[1])
    i = int(np.argmax(scores))
    # Gates below were calibrated on synthetic flatbed scans (page edge on a
    # lid: prominence > 7, sharpness ~3) and real already-cropped phone pages
    # (content-only evidence is weak and noisy). Below them, leaving the page
    # alone beats rotating it the wrong way.
    base = float(np.median(scores))
    if scores[i] / base < 1.3:
        return 0.0
    if abs(coarse[i]) > max_angle - coarse_step / 2:
        return 0.0  # best at the limit: real skew is out of range
    # True alignment is a narrow spike; italic logos and broad diagonal art
    # give a wide hump. Compare the peak with the scores ~1 degree away at
    # 1000 px; shorter lines give proportionally wider peaks.
    k = int(round(min(3.0, 1000.0 / work_side) / coarse_step))
    side = [scores[j] for j in (i - k, i + k) if 0 <= j < len(scores)]
    if side and scores[i] / float(np.mean(side)) < 1.25:
        return 0.0
    # Each axis that carries signal must itself peak at the chosen angle. A
    # slanted panel divider can win the column axis, but at its angle the
    # row structure (panel borders, page edges) is misaligned.
    for ax in (0, 1):
        curve = rc[:, ax] / norm[ax]
        if curve.max() < 1.03:
            continue  # no structure on this axis
        lo, hi = max(0, i - k), min(len(curve), i + k + 1)
        if curve[i] < 0.97 * float(curve[lo:hi].max()):
            return 0.0
    fine = np.arange(coarse[i] - coarse_step, coarse[i] + coarse_step + 1e-6, 0.02)
    frc = np.array([_projection_scores(edges, a) for a in fine])
    fscores = (frc[:, 0] / norm[0]) * (frc[:, 1] / norm[1])
    best = float(fine[int(np.argmax(fscores))])
    return 0.0 if abs(best) < 0.05 else round(best, 2)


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
    # The page's own margin is the same color as its paper; a scanner lid,
    # bed or table is not. Without this, a white margin in front of a
    # full-width panel would be trimmed as if it were background.
    if paper is not None and float(np.linalg.norm(ref - paper)) <= threshold:
        return 0
    for y in range(band, depth - 2 * band):
        inner1 = np.median(med[y:y + band], axis=0)
        inner2 = np.median(med[y + band:y + 2 * band], axis=0)
        de1 = np.linalg.norm(outer - inner1, axis=1)
        de2 = np.linalg.norm(outer - inner2, axis=1)
        if np.mean((de1 > threshold) & (de2 > threshold)) >= min_frac:
            return y
    return 0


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
