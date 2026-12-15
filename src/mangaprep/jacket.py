"""Dust jackets and covers: white paper on a white lid, and the front cover.

`find_page` locates pages by their cream paper against the lid and refuses
white paper on a white lid, where color alone can't tell the two apart. A
glossy jacket is exactly that (paper ~252 vs lid ~254). What does separate
them is the paper's outline: its edge casts a thin shadow and the print and
tint inside it differ from the lid, so the outline of everything darker than
the lid, with its holes filled, is the jacket's silhouette. Its minimum-area
rectangle gives the tilt; after deskew the largest box inside the silhouette
is the crop, which removes the lid wedges a tilted jacket leaves.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Box, inscribed_box


@dataclass
class PaperFind:
    """White paper found on a white lid.

    `box` is the paper's bounding box and `mask` its filled silhouette, both
    in the coordinates of the image passed to `find_white_paper`. `angle` is
    the skew correction in the `rotate_keep_size` convention.
    """

    box: Box
    mask: np.ndarray
    angle: float
    lid: int  # lid gray level
    rect_fill: float  # silhouette area / its min-area rectangle (1.0 = clean rectangle)


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def find_white_paper(
    img_small: np.ndarray,
    *,
    lid_drop: int = 4,
    min_area: float = 0.08,
    max_area: float = 0.995,
) -> PaperFind | None:
    """Find white paper (a jacket, a cover) lying on a white lid.

    Pixels more than `lid_drop` gray levels darker than the lid count as
    paper evidence. The scanner's own frame (a dark band along some scan
    edges) is ignored. Returns None when no lid-bright border surrounds a
    single large, roughly rectangular silhouette.
    """
    g = _gray(img_small)
    h, w = g.shape[:2]
    if h < 60 or w < 60:
        return None
    frame = max(2, int(round(0.012 * min(h, w))))
    ring = np.concatenate([
        g[frame:2 * frame].ravel(), g[h - 2 * frame:h - frame].ravel(),
        g[:, frame:2 * frame].ravel(), g[:, w - 2 * frame:w - frame].ravel(),
    ])
    lid = int(np.percentile(ring, 90))
    if lid < 200:
        return None  # not a white lid
    evidence = (g < lid - lid_drop).astype(np.uint8)
    evidence[:frame] = 0
    evidence[-frame:] = 0
    evidence[:, :frame] = 0
    evidence[:, -frame:] = 0
    k = max(3, int(round(min(h, w) * 0.006)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(evidence, cv2.MORPH_CLOSE, kernel)
    # Holes: everything the lid can't reach from the scan border.
    flood = closed.copy()
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 2)
    filled = (flood != 2).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(filled)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    sil = (labels == i).astype(np.uint8)
    sil = cv2.morphologyEx(sil, cv2.MORPH_OPEN, kernel)
    area = float(sil.mean())
    if not (min_area <= area <= max_area):
        return None
    contours, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=cv2.contourArea)
    (_, _), (rw, rh), ang = cv2.minAreaRect(c)
    rect_fill = float(cv2.contourArea(c)) / max(1.0, rw * rh)
    if rect_fill < 0.85:
        return None  # not a sheet of paper
    # minAreaRect reports an angle in [-90, 0) or (0, 90] depending on the
    # OpenCV version; fold to the small tilt of the nearest axis.
    tilt = ((ang + 45.0) % 90.0) - 45.0
    ys, xs = np.nonzero(sil)
    box = Box(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return PaperFind(box=box, mask=sil.astype(bool), angle=round(float(tilt), 2), lid=lid, rect_fill=rect_fill)


def paper_crop(mask_deskewed: np.ndarray, coverage: float = 0.995, inset_pct: float = 0.004) -> Box:
    """Tight crop inside a deskewed paper silhouette, with no lid at any edge."""
    ib = inscribed_box(mask_deskewed, coverage=coverage)
    inset = int(round(inset_pct * min(ib.width, ib.height)))
    return Box(ib.x0 + inset, ib.y0 + inset, ib.x1 - inset, ib.y1 - inset)


def find_spine(img: np.ndarray, front_width: int | None = None, front: str = "left") -> tuple[int | None, float]:
    """Find the front cover's spine edge on a flat jacket (flaps folded in).

    Returns (x, strength): x is where the front cover ends, measured from the
    left edge of `img`, and strength the share of rows that change color
    sharply there (a printed spine edge runs straight top to bottom, so it
    scores near 1; art inside the cover rarely does). `front_width` is the
    expected cover width, e.g. the book's page width at the same dpi; the
    cover overhangs the pages a little, so the search covers 0.9-1.2x it.
    Without a hint, the front cover is assumed to be 40-50% of the jacket.
    `front` says which side the front cover is on ("left" for right-to-left
    books).
    """
    h, w = img.shape[:2]
    work = img if front == "left" else img[:, ::-1]
    scale = min(1.0, 1600.0 / max(h, w))
    small = cv2.resize(work, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else work
    s = small.astype(np.int16)
    if s.ndim == 2:
        s = s[..., None]
    k = 2
    diff = np.abs(s[:, 2 * k:] - s[:, :-2 * k]).max(axis=2)
    frac = (diff > 40).mean(axis=0)
    sw = small.shape[1]
    if front_width:
        lo, hi = 0.9 * front_width * scale, 1.2 * front_width * scale
    else:
        lo, hi = 0.40 * sw, 0.50 * sw
    xs = np.arange(k, sw - k)
    sel = (xs >= lo) & (xs <= min(hi, 0.6 * sw))
    if not np.any(sel):
        return None, 0.0
    j = int(np.argmax(np.where(sel, frac, -1.0)))
    strength = float(frac[j])
    x = int(round(xs[j] / scale))
    if front != "left":
        x = w - x
    return x, strength


# A spine edge is a straight full-height boundary: well over half the rows.
SPINE_MIN_STRENGTH = 0.6


def front_cover(img: np.ndarray, front_width: int | None, reading_order: str = "rtl") -> np.ndarray | None:
    """Cut the front cover out of a jacket image, or None if no clear spine."""
    front = "left" if reading_order == "rtl" else "right"
    x, strength = find_spine(img, front_width, front)
    if x is None or strength < SPINE_MIN_STRENGTH:
        return None
    gap = max(2, int(round(img.shape[1] * 0.0015)))  # stay clear of the fold
    return img[:, : max(1, x - gap)] if front == "left" else img[:, min(img.shape[1] - 1, x + gap):]
