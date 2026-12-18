"""Two pages on one scan ("two-up").

To scan twice as fast, two loose sheets go on the glass side by side, with a
little lid showing between them. Each scan is cut into one region per page
along the strip of lid between them; every region is then a normal
one-page-on-the-lid scan, so finding, straightening, cropping and tone are
exactly what a one-page scan gets.

The two sheets are usually flipped together, so a pair of scans holds
pages that are two apart: the fronts (p, p+2), then the backs (p+1, p+3).
`two_up_order` puts them back in page order.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .geometry import Box, _as_bgr, background_mask, downscale, lid_color, rotate_90

# A page must cover at least this share of the scan, and the smaller of two
# pages at least this share of the larger, so lint, dust or a torn-off scrap
# on the lid is never taken for a second page.
MIN_PAGE_AREA = 0.04
MIN_SECOND_RATIO = 0.3
DETECT_SIDE = 800  # long side of the detection image, px


def find_two_pages(img_small: np.ndarray) -> list[Box]:
    """Regions of `img_small` that each hold one page, in position order.

    Returns one region (the whole image) unless two page-sized sheets are
    found against a uniform lid; then two regions that tile the image, split
    along the line between the pages that crosses the least paper. Order is
    left to right when the pages sit side by side, top to bottom when stacked.
    """
    h, w = img_small.shape[:2]
    whole = [Box(0, 0, w, h)]
    bgr = _as_bgr(img_small)
    lid = lid_color(bgr)
    if lid is None:
        return whole
    bg_lab, tol = lid
    fg = (~background_mask(bgr, bg_lab, tol)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    comps = sorted(
        (i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_PAGE_AREA * h * w),
        key=lambda i: -stats[i, cv2.CC_STAT_AREA],
    )
    if len(comps) < 2 or stats[comps[1], cv2.CC_STAT_AREA] < MIN_SECOND_RATIO * stats[comps[0], cv2.CC_STAT_AREA]:
        return whole
    a, b = comps[:2]

    def box(i: int) -> Box:
        x, y, bw, bh = (int(v) for v in stats[i, :4])
        return Box(x, y, x + bw, y + bh)

    ba, bb = box(a), box(b)
    gap_x = max(bb.x0 - ba.x1, ba.x0 - bb.x1)
    gap_y = max(bb.y0 - ba.y1, ba.y0 - bb.y1)
    axis = 1 if gap_x >= gap_y else 0  # numpy axis summed over: 0 -> cut is a row
    pages = (labels == a) | (labels == b)
    if axis == 1:
        first, second = (ba, bb) if ba.x0 + ba.x1 <= bb.x0 + bb.x1 else (bb, ba)
        lo, hi = sorted((first.x1, second.x0))
        paper = pages.sum(axis=0)
    else:
        first, second = (ba, bb) if ba.y0 + ba.y1 <= bb.y0 + bb.y1 else (bb, ba)
        lo, hi = sorted((first.y1, second.y0))
        paper = pages.sum(axis=1)
    # Least paper crossed; among ties (the lid gap), the middle of the gap.
    seg = paper[lo:hi + 1]
    best = np.flatnonzero(seg == seg.min())
    cut = lo + int(best[len(best) // 2])
    if axis == 1:
        return [Box(0, 0, cut, h), Box(cut, 0, w, h)]
    return [Box(0, 0, w, cut), Box(0, cut, w, h)]


def _load_small(path: str) -> tuple[np.ndarray, tuple[int, int]]:
    """A downscaled copy of the scan for detection, and its full (w, h).

    JPEG decodes straight to 1/2, 1/4 or 1/8 size, so finding the pages costs
    a fraction of a full decode.
    """
    with Image.open(path) as im:
        full = im.size
    long_side = max(full)
    img = None
    for factor, flag in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4), (2, cv2.IMREAD_REDUCED_COLOR_2)):
        if long_side / factor >= DETECT_SIDE:
            img = cv2.imread(path, flag)
            break
    if img is None:
        from .pipeline import _load_image  # avoid an import cycle at module load
        img = _load_image(Path(path))
        if img.dtype != np.uint8:
            img = (img / 257).astype(np.uint8)
    return downscale(_as_bgr(img), DETECT_SIDE)[0], full


def raw_box(box: Box, k: int, raw_w: int, raw_h: int) -> Box:
    """Map `box` from the scan turned k quarter turns clockwise back to the raw scan."""
    k %= 4
    if k == 0:
        return box
    if k == 1:
        return Box(box.y0, raw_h - box.x1, box.y1, raw_h - box.x0)
    if k == 2:
        return Box(raw_w - box.x1, raw_h - box.y1, raw_w - box.x0, raw_h - box.y0)
    return Box(raw_w - box.y1, box.x0, raw_w - box.y0, box.x1)


def detect_regions(args: tuple[str, int, str]) -> list[tuple[int, int, int, int]]:
    """Page regions of one scan in raw full-resolution pixels, in page order.

    `args` is (path, quarter turns clockwise, first side). Positions are
    judged on the scan turned upright (--rotate), so "left" is the reader's
    left; first side "right" takes the right (or lower) page first.
    Top-level for the process pool.
    """
    path, k, first = args
    small, (W, H) = _load_small(path)
    small = rotate_90(small, k) if k % 4 else small
    regions = find_two_pages(small)
    ow, oh = (H, W) if k % 2 else (W, H)  # upright full size
    sx, sy = ow / small.shape[1], oh / small.shape[0]
    out: list[tuple[int, int, int, int]] = []
    for r in regions:
        full = Box(
            0 if r.x0 == 0 else int(round(r.x0 * sx)), 0 if r.y0 == 0 else int(round(r.y0 * sy)),
            ow if r.x1 == small.shape[1] else int(round(r.x1 * sx)),
            oh if r.y1 == small.shape[0] else int(round(r.y1 * sy)),
        )
        b = raw_box(full, k, W, H)
        out.append((b.x0, b.y0, b.x1, b.y1))
    if first == "right" and len(out) == 2:
        out.reverse()
    return out


def two_up_order(counts: list[int], order: str = "interleave") -> list[tuple[int, int]]:
    """(scan, page-in-scan) in reading order, given the pages found per scan.

    interleave: scans come in pairs holding pages two apart, fronts then backs:
    scan 1 = (p, p+2), scan 2 = (p+1, p+3). sequential: each scan's pages
    follow each other (p, p+1).
    """
    if order == "sequential":
        return [(s, j) for s, n in enumerate(counts) for j in range(n)]
    out: list[tuple[int, int]] = []
    for s in range(0, len(counts), 2):
        group = [g for g in (s, s + 1) if g < len(counts)]
        for j in range(max(counts[g] for g in group)):
            out.extend((g, j) for g in group if j < counts[g])
    return out
