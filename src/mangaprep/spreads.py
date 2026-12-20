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
    # Pages cut out of a book keep a sliver of bare paper along the cut, which
    # would show as a white line down the middle of the spread.
    left = left[:, :left.shape[1] - inner_margin(left, "right")]
    right = right[:, inner_margin(right, "left"):]
    left = fill_blank_strip(left, "right")
    right = fill_blank_strip(right, "left")
    dy = seam_offset(left, right)
    if dy:
        # Keep only the rows both halves cover once the right half is moved
        # down by dy, so neither half gets a blank strip.
        if dy > 0:
            left, right = left[dy:], right[:h - dy]
        else:
            left, right = left[:h + dy], right[-dy:]
    left, right = match_seam_tone(left, right)  # on rows that now belong together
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
        # left row y + d matches right row y when d > 0 (right art sits higher)
        if d >= 0:
            x, y = a[d:], b[:h - d]
        else:
            x, y = a[:h + d], b[-d:]
        # Correlation over the overlap only: scaling up short overlaps would
        # favour the largest shifts and lock onto a far repeat of hatching.
        nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
        scores.append(float(np.dot(x, y)) / (nx * ny) if nx > 0 and ny > 0 else 0.0)
    sc = np.array(scores)
    best = float(sc.max())
    zero = float(sc[m])
    # Require a real correlation and a clear gain over leaving it as is.
    if best < 0.3 or best - zero < 0.05:
        return 0
    # Repeating art gives several near-equal peaks: take the one nearest 0.
    peaks = [i for i in range(len(sc))
             if sc[i] >= best - 0.02 and (i == 0 or sc[i] >= sc[i - 1]) and (i == len(sc) - 1 or sc[i] >= sc[i + 1])]
    return min(peaks, key=lambda i: abs(i - m)) - m


# Widest bare-paper sliver inner_margin removes, as a share of the page width.
MARGIN_MAX = 0.02


def inner_margin(page: np.ndarray, side: str) -> int:
    """Columns of bare paper or blank wedge along the seam side of a spread half.

    Checked in three bands down the page, since the sliver is often a narrow
    wedge; the width shared by at least two bands is removed. In a band a column counts as blank while it is either
    much lighter than the art just inside it, or blank white where the page's
    own paper is darker than that (a fill wedge, not paper).
    """
    g = page if page.ndim == 2 else cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    h, w = g.shape[:2]
    n = max(4, int(round(MARGIN_MAX * w)))
    strip = g[:, :3 * n] if side == "left" else g[:, w - 3 * n:][:, ::-1]
    ks = []
    for b in range(3):
        band = strip[b * h // 3:(b + 1) * h // 3].astype(np.float32)
        mean = band.mean(axis=0)
        white = (band >= 248).mean(axis=0)
        inside = float(np.median(mean[n:3 * n]))
        paper = float(np.percentile(band[:, n:3 * n], 90))
        k = 0
        while k < n:
            lighter = inside <= 200 and mean[k] > max(inside + 25.0, 180.0)
            blank = paper < 245 and white[k] > 0.5
            if not (lighter or blank):
                break
            k += 1
        ks.append(k)
    # A cut sliver runs down the whole page (often as a wedge, widest at one
    # end); a blank patch in one band only is art (a balloon, a gutter
    # margin in one panel). Trim what at least two of the three bands share.
    return sorted(ks)[1]


def match_seam_tone(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Even out a brightness step between the halves along the seam.

    The halves are levelled one page at a time, so the same printed grey can
    come out a little lighter on one side. The step is measured row by row
    from narrow strips at the seam (smoothed down the page, ignoring rows
    where the two sides plainly show different things) and removed by a
    correction that is full at the seam, half from each side, and fades out a
    few hundred pixels into each page. Paper white and solid black are left
    alone, so only greys move.
    """
    gl = left if left.ndim == 2 else cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gr = right if right.ndim == 2 else cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    h = min(gl.shape[0], gr.shape[0])
    bw = max(8, int(round(0.012 * min(gl.shape[1], gr.shape[1]))))
    # A strip just inside each edge: the outermost columns carry the haze
    # and fibres of the cut and would understate the step.
    ml = np.median(gl[:h, -3 * bw:-bw], axis=1).astype(np.float32)
    mr = np.median(gr[:h, bw:3 * bw], axis=1).astype(np.float32)
    diff = mr - ml
    valid = (np.abs(diff) <= TONE_STEP_MAX) & ((ml < 235) | (mr < 235))
    if valid.mean() < 0.4:
        return left, right  # mostly different art on the two sides
    d = np.where(valid, diff, 0.0).astype(np.float32)
    wgt = valid.astype(np.float32)
    sig = max(5.0, h / 40.0)
    d = cv2.GaussianBlur(d.reshape(-1, 1), (1, 0), sig).ravel()
    wgt = cv2.GaussianBlur(wgt.reshape(-1, 1), (1, 0), sig).ravel()
    step = np.where(wgt > 0.05, d / np.maximum(wgt, 1e-6), 0.0)
    if float(np.abs(step).max()) < TONE_STEP_MIN:
        return left, right
    reach = max(16, int(round(0.1 * min(gl.shape[1], gr.shape[1]))))

    def fix(img: np.ndarray, sign: float, at_right: bool) -> np.ndarray:
        out = img.astype(np.float32)
        w = img.shape[1]
        ramp = np.clip(1.0 - np.arange(reach, dtype=np.float32) / reach, 0, 1)
        if at_right:
            ramp = ramp[::-1]
            cols = slice(w - reach, w)
        else:
            cols = slice(0, reach)
        part = out[:h, cols]
        g = part if part.ndim == 2 else part.mean(axis=2)
        tone = np.clip(np.minimum(g - 10.0, 245.0 - g) / 40.0, 0, 1)  # greys only
        delta = sign * 0.5 * step[:, None] * ramp[None, :] * tone
        part += delta if part.ndim == 2 else delta[..., None]
        out[:h, cols] = part
        return np.clip(out, 0, 255).astype(img.dtype)

    return fix(left, +1.0, True), fix(right, -1.0, False)


TONE_STEP_MIN = 6.0  # grey levels of step at the seam before tones are evened out
TONE_STEP_MAX = 20.0  # a larger step means the two sides simply show different art


STRIP_MAX = 0.01  # widest blank strip fill_blank_strip fills, as a share of the page width
STRIP_BANDS = 12


def fill_blank_strip(page: np.ndarray, side: str) -> np.ndarray:
    """Fill a thin pure-white strip along the seam side from the art beside it.

    What is left of the scanner lid at a torn edge is pure white, thin, and
    runs along the edge, often only part of the way down. In each of twelve
    bands a column counts while it is clearly whiter than the page just
    inside the strip (a balloon or white panel reaching the seam goes on
    into the page and so is not); those columns are filled with a copy of
    the art just inside them, in that band only, so nothing is cut and the
    halves still meet where they did.
    """
    g = page if page.ndim == 2 else cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    h, w = g.shape[:2]
    n = max(3, int(round(STRIP_MAX * w)))
    depth = n + 25
    out = page
    for b in range(STRIP_BANDS):
        y0, y1 = b * h // STRIP_BANDS, (b + 1) * h // STRIP_BANDS
        band = g[y0:y1, :depth] if side == "left" else g[y0:y1, w - depth:][:, ::-1]
        white = (band >= 250).mean(axis=0)
        inside = float(np.median(white[n:]))
        k = 0
        while k < n and white[k] > inside + 0.3:
            k += 1
        if not k or k >= n or white[0] < 0.95:
            continue  # none; white past the window (a gutter); or not solid down the band (art)
        k = min(n, k + 2)  # and the light fringe beside it
        if out is page:
            out = page.copy()
        # Fill the strip with the k columns just inside it, so the grain and
        # lines next to the strip carry on into it (a smooth inpaint reads as
        # a pale smear, a mirror image as a visible fold).
        if side == "left":
            out[y0:y1, :k] = page[y0:y1, k:2 * k]
        else:
            out[y0:y1, w - k:] = page[y0:y1, w - 2 * k:w - k]
    return out
