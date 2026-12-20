"""Join two-page spreads that were scanned as separate pages.

A spread printed across two facing pages has art running into the binding on
both of them. In a bound book, facing pages are always an even page followed
by an odd one (2-3, 4-5, ...): an odd page and the next even page are the
front and back of one sheet, so bleed on both of their inner-looking edges is
coincidence, not a spread. Detection therefore takes facing pairs only and
asks for ink along the inner edge of both: the right-hand page's left edge
and the left-hand page's right edge in a right-to-left book. Pixel continuity
across the seam is a poor signal (art near the binding is lost into the fold)
so it is not used.
"""

from __future__ import annotations

import cv2
import numpy as np

# Share of rows along an inner edge that must carry ink for a page to "bleed"
# into the binding. Ordinary pages have a white gutter margin (~0); measured
# spreads score 0.2-0.3, with coincidental outer-edge bleed rarely on both.
BLEED_MIN = 0.12


def edge_ink(gray: np.ndarray, band: float = 0.015, inset: float = 0.004, level: int = 140) -> tuple[float, float]:
    """Share of rows with ink along the (left, right) edges of a cropped page.

    The outermost `inset` of the width is skipped (paper edge shadow); a row
    counts when the mean of its next `band` of the width is darker than
    `level`.
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if w < 20 or h < 20:
        return 0.0, 0.0
    i = max(1, int(round(w * inset)))
    b = max(2, int(round(w * band)))
    left = gray[:, i:i + b].mean(axis=1)
    right = gray[:, w - i - b:w - i].mean(axis=1)
    return float((left < level).mean()), float((right < level).mean())


def is_facing(first: int, parity: str) -> bool:
    """Whether pages `first` and `first + 1` face each other in the book."""
    if parity == "any":
        return True
    return (first % 2 == 0) == (parity == "even")


def detect_spreads(
    edges: dict[int, tuple[float, float]],
    reading_order: str = "rtl",
    parity: str = "even",
    bleed_min: float = BLEED_MIN,
) -> list[tuple[int, int]]:
    """Facing page pairs whose inner edges both bleed.

    `edges` maps a page index to its (left, right) edge ink. In right-to-left
    order page N is the right-hand page, so its inner edge is its left edge
    and page N+1's is its right edge; left-to-right is the mirror image.
    Pairs never overlap.
    """
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for n in sorted(edges):
        if n in used or n + 1 not in edges or not is_facing(n, parity):
            continue
        a, b = edges[n], edges[n + 1]
        inner_a, inner_b = (a[0], b[1]) if reading_order == "rtl" else (a[1], b[0])
        if inner_a >= bleed_min and inner_b >= bleed_min:
            pairs.append((n, n + 1))
            used.update((n, n + 1))
    return pairs


def parse_pairs(specs: list[str]) -> list[tuple[int, int]]:
    """Parse "4-5" style pair specs into (4, 5) tuples."""
    out = []
    for spec in specs:
        parts = spec.replace(" ", "").split("-")
        if len(parts) != 2 or not all(p.isdigit() for p in parts) or int(parts[1]) != int(parts[0]) + 1:
            raise ValueError(f"Expected two consecutive pages like 4-5, got {spec!r}")
        out.append((int(parts[0]), int(parts[1])))
    return out


def join_pages(first: np.ndarray, second: np.ndarray, reading_order: str = "rtl") -> np.ndarray:
    """Put two rendered pages side by side as one spread image.

    `first` is the earlier page: on the right in right-to-left books. The
    second page is scaled to the first's height (separately cropped pages of
    one book differ by a few pixels) so the halves meet without a strip.
    """
    if first.ndim != second.ndim:
        if first.ndim == 2:
            first = cv2.cvtColor(first, cv2.COLOR_GRAY2BGR)
        else:
            second = cv2.cvtColor(second, cv2.COLOR_GRAY2BGR)
    h = first.shape[0]
    if second.shape[0] != h:
        w = max(1, int(round(second.shape[1] * h / second.shape[0])))
        second = cv2.resize(second, (w, h), interpolation=cv2.INTER_AREA if second.shape[0] > h else cv2.INTER_CUBIC)
    left, right = (second, first) if reading_order == "rtl" else (first, second)
    dy = seam_offset(left, right)
    if dy:
        # Keep only the rows both halves cover once the right half is moved
        # down by dy, so neither half gets a blank strip.
        if dy > 0:
            left, right = left[dy:], right[:h - dy]
        else:
            left, right = left[:h + dy], right[-dy:]
    return np.hstack([left, right])


# Largest vertical offset between the halves that seam_offset will correct,
# as a share of the page height: separately cropped halves of one sheet pair
# differ by tens of pixels, never by more than a few percent.
SEAM_MAX_SHIFT = 0.04
SEAM_BAND = 0.025  # width of the strip on each side of the seam that is compared


def _band_profile(band: np.ndarray) -> np.ndarray:
    g = band if band.ndim == 2 else cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    g = g.astype(np.float32)
    # Row darkness plus row edge energy: the darkness carries large shapes,
    # the vertical gradient carries panel borders and horizontal lines.
    dark = 255.0 - g.mean(axis=1)
    grad = np.abs(np.diff(g, axis=0, prepend=g[:1])).mean(axis=1)
    p = dark + 2.0 * grad
    p = cv2.GaussianBlur(p.reshape(-1, 1), (1, 0), 3).ravel()
    p -= p.mean()
    n = float(np.linalg.norm(p))
    return p / n if n > 0 else p


def seam_offset(left: np.ndarray, right: np.ndarray) -> int:
    """Rows to move `right` down so art running across the seam lines up.

    The two halves were found, deskewed and cropped one at a time, so the
    same picture line can sit a few dozen rows higher on one side. The row
    profiles of a narrow strip on either side of the seam are correlated over
    small shifts; 0 is returned unless one shift clearly wins.
    """
    h = min(left.shape[0], right.shape[0])
    bw = max(8, int(round(SEAM_BAND * min(left.shape[1], right.shape[1]))))
    a = _band_profile(left[:h, -bw:])
    b = _band_profile(right[:h, :bw])
    if not a.any() or not b.any():
        return 0
    m = int(round(SEAM_MAX_SHIFT * h))
    scores = []
    for d in range(-m, m + 1):
        # right row r matches left row r + d ... right moved down by d means left[y] ~ right[y - d]
        if d >= 0:
            s = float(np.dot(a[d:], b[:h - d])) / max(1, h - d) * h
        else:
            s = float(np.dot(a[:h + d], b[-d:])) / max(1, h + d) * h
        scores.append(s)
    sc = np.array(scores)
    i = int(np.argmax(sc))
    best, zero = float(sc[i]), float(sc[m])
    # Require a real correlation and a clear gain over leaving it as is.
    if best < 0.3 or best - zero < 0.05:
        return 0
    return i - m
