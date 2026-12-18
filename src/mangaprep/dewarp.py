"""Perspective and page-curl correction from the page outline.

A flatbed scan of a bound book bends the page edges near the binding, and a
phone photo taken at an angle turns the rectangular page into a trapezoid.
Both show up in the page's outline against the lid, bed or table, which is
the most reliable cue there is: the paper edge is a single, high-contrast
line, unlike panel borders, which may be drawn curved on purpose.

The outline is traced as four smooth curves (top, bottom, left, right). A
homography maps the four corners to a rectangle, which removes perspective
exactly; a Coons patch then maps the remaining bend of the four edges onto
the rectangle's straight sides, which flattens curl. Pages whose outline is
already a rotated rectangle get no warp at all, so the plain deskew path
keeps handling them and their output does not change.

What the outline cannot show is depth: content right at the binding, where
the page dips away from the glass, stays slightly compressed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from scipy.interpolate import LSQUnivariateSpline

# Samples kept along each traced edge.
N_SAMPLES = 65


@dataclass(frozen=True)
class Warp:
    """Four page edges in source pixels, and the flattened page size.

    `top` and `bottom` run left to right, `left` and `right` top to bottom;
    they share their end points (the corners). `kind` says what was found:
    "perspective", "curl" or "perspective+curl".
    """

    top: np.ndarray
    bottom: np.ndarray
    left: np.ndarray
    right: np.ndarray
    size: tuple[int, int]  # (w, h) of the flattened page
    kind: str
    residual: float = 0.0  # largest departure from a rotated rectangle, px

    def scaled(self, f: float) -> "Warp":
        return Warp(
            self.top * f, self.bottom * f, self.left * f, self.right * f,
            (max(1, int(round(self.size[0] * f))), max(1, int(round(self.size[1] * f)))),
            self.kind, self.residual * f,
        )

    def to_dict(self) -> dict:
        return {
            "top": self.top.tolist(), "bottom": self.bottom.tolist(),
            "left": self.left.tolist(), "right": self.right.tolist(),
            "size": list(self.size), "kind": self.kind, "residual": self.residual,
        }

    @staticmethod
    def from_dict(d: dict) -> "Warp":
        arr = lambda k: np.asarray(d[k], np.float64)  # noqa: E731
        return Warp(arr("top"), arr("bottom"), arr("left"), arr("right"),
                    (int(d["size"][0]), int(d["size"][1])), str(d["kind"]),
                    float(d.get("residual", 0.0)))

    def corners(self) -> np.ndarray:
        """TL, TR, BR, BL."""
        return np.array([self.top[0], self.top[-1], self.bottom[-1], self.bottom[0]], np.float64)

    def outline(self) -> np.ndarray:
        """Closed outline polygon, clockwise from the top-left corner."""
        return np.vstack([self.top, self.right[1:], self.bottom[::-1][1:], self.left[::-1][1:-1]])


# ---------------------------------------------------------------------------
# Tracing the outline
# ---------------------------------------------------------------------------


def _robust_spline(t: np.ndarray, s: np.ndarray, pieces: int = 8) -> tuple[Callable[[np.ndarray], np.ndarray], float] | None:
    """Fit s = spline(t) for t in 0..1, rejecting outliers (notches, tears, lint).

    A cubic least-squares spline with `pieces` spans follows a curl that is
    confined to the part of the page near the binding, which a single
    polynomial over the whole edge cannot. Returns (function, inlier
    fraction) or None with too few samples.
    """
    if len(t) < 12 * pieces:
        return None
    lo, hi = float(t.min()), float(t.max())
    knots = np.linspace(lo, hi, pieces + 1)[1:-1]
    keep = np.ones(len(t), bool)
    spl = None
    for _ in range(8):
        try:
            spl = LSQUnivariateSpline(t[keep], s[keep], knots, k=3)
        except ValueError:
            return None
        r = s - spl(t)
        mad = float(np.median(np.abs(r[keep])))
        new = np.abs(r) < max(1.0, 3.0 * mad)
        if np.array_equal(new, keep):
            break
        if new.sum() < 0.5 * len(t):
            return None
        keep = new
    return spl, float(keep.mean())


def _edge_fit(along: np.ndarray, depth: np.ndarray, valid: np.ndarray, a0: float, a1: float,
              d0: float, d1: float, border: int) -> tuple[Callable[[np.ndarray], np.ndarray], bool]:
    """Fit one edge as depth = f(along) between two rough corner positions.

    `along` are pixel coordinates along the edge, `depth` the first page pixel
    seen from the image border. The ends near the corners are skipped (rounded
    or dog-eared corners). Returns the edge as a function of `along`, and
    whether the edge lies on the image border (`border` is that border's
    coordinate): there the page runs off the glass and the traced "edge" is
    the edge of the scan, not of the paper. Falls back to the straight chord
    when the edge is too ragged to trust.
    """
    span = max(1.0, a1 - a0)
    lo, hi = a0 + 0.04 * span, a1 - 0.04 * span
    sel = valid & (along >= lo) & (along <= hi)
    t = (along[sel] - a0) / span
    s = depth[sel].astype(np.float64)
    slope = (d1 - d0) / span

    def chord(a: np.ndarray) -> np.ndarray:
        return d0 + slope * (np.asarray(a, np.float64) - a0)

    clipped = len(s) > 0 and float(np.mean(s == border)) > 0.3
    if clipped or len(t) < 0.5 * max(1, int(hi - lo)):
        return chord, clipped
    fit = _robust_spline(t, s)
    if fit is None or fit[1] < 0.6:
        return chord, False
    spl = fit[0]
    # Outside the fitted range (the skipped ends near the corners) continue
    # in a straight line from the last fitted point: cubic extrapolation of a
    # strongly bent end would throw the corner off.
    t0, t1 = float(t.min()), float(t.max())
    ends = ((t0, float(spl(t0)), float(spl.derivative()(t0))),
            (t1, float(spl(t1)), float(spl.derivative()(t1))))

    def edge(a: np.ndarray) -> np.ndarray:
        u = (np.asarray(a, np.float64) - a0) / span
        out = np.asarray(spl(np.clip(u, t0, t1)), np.float64)
        for (te, ve, de), outside in zip(ends, (u < t0, u > t1)):
            out = np.where(outside, ve + de * (u - te), out)
        return out

    return edge, False


def trace_outline(mask: np.ndarray, info: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Trace the page outline in a bool mask as four sampled edge curves.

    Returns (top, bottom, left, right), each (N_SAMPLES, 2) in (x, y), with
    shared corners, or None when the mask is not page-like (no clear four
    corners, or a non-convex outline). If `info` is given, info["clipped"]
    names the sides that run off the scan (a tuple, empty if none).
    """
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) < 0.02 * h * w:
        return None
    # Rough corners: extreme points along the diagonals.
    sd, df = xs + ys, xs - ys
    rough = {
        "tl": (xs[np.argmin(sd)], ys[np.argmin(sd)]),
        "tr": (xs[np.argmax(df)], ys[np.argmax(df)]),
        "br": (xs[np.argmax(sd)], ys[np.argmax(sd)]),
        "bl": (xs[np.argmin(df)], ys[np.argmin(df)]),
    }
    col_has = mask.any(axis=0)
    row_has = mask.any(axis=1)
    top_y = np.argmax(mask, axis=0)
    bot_y = h - 1 - np.argmax(mask[::-1], axis=0)
    left_x = np.argmax(mask, axis=1)
    right_x = w - 1 - np.argmax(mask[:, ::-1], axis=1)
    cols = np.arange(w, dtype=np.float64)
    rows = np.arange(h, dtype=np.float64)
    (tlx, tly), (trx, try_), (brx, bry), (blx, bly) = (rough[k] for k in ("tl", "tr", "br", "bl"))

    top, ct = _edge_fit(cols, top_y, col_has, tlx, trx, tly, try_, 0)
    bottom, cb = _edge_fit(cols, bot_y, col_has, blx, brx, bly, bry, h - 1)
    left, cl = _edge_fit(rows, left_x, row_has, tly, bly, tlx, blx, 0)
    right, cr = _edge_fit(rows, right_x, row_has, try_, bry, trx, brx, w - 1)
    if info is not None:
        info["clipped"] = tuple(n for n, c in (("top", ct), ("bottom", cb), ("left", cl), ("right", cr)) if c)
    if (ct and cb) or (cl and cr):
        return None  # page runs off the glass on opposite sides: no shape to go by

    # A side cut off by the edge of the scan says nothing about the paper.
    # Paper sides are parallel, so it takes the direction of the opposite
    # side, placed just outside the scan so nothing visible is cut away.
    # The sliver between it and the scan edge is trimmed with the crop.
    def parallel(opp: Callable[[np.ndarray], np.ndarray], a0: float, a1: float,
                 lo: float, hi: float, side: int) -> Callable[[np.ndarray], np.ndarray]:
        slope = float(opp(np.float64(a1)) - opp(np.float64(a0))) / max(1.0, a1 - a0)
        rel = slope * np.array([lo, hi], np.float64)
        c = -float(np.max(rel)) if side == 0 else side - float(np.min(rel))
        return lambda a: c + slope * np.asarray(a, np.float64)

    if ct:
        top = parallel(bottom, blx, brx, float(xs.min()), float(xs.max()), 0)
    if cb:
        bottom = parallel(top, tlx, trx, float(xs.min()), float(xs.max()), h - 1)
    if cl:
        left = parallel(right, try_, bry, float(ys.min()), float(ys.max()), 0)
    if cr:
        right = parallel(left, tly, bly, float(ys.min()), float(ys.max()), w - 1)

    def meet(horiz, vert, x: float, y: float) -> tuple[float, float]:
        # Edges are near-perpendicular, so alternating projection converges fast.
        for _ in range(20):
            x = float(vert(y))
            y = float(horiz(x))
        return x, y

    tl = meet(top, left, tlx, tly)
    tr = meet(top, right, trx, try_)
    br = meet(bottom, right, brx, bry)
    bl = meet(bottom, left, blx, bly)
    quad = np.array([tl, tr, br, bl], np.float32)
    if not np.all(np.isfinite(quad)):
        return None
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
        return None
    if cv2.contourArea(quad) < 0.5 * len(xs):
        return None

    u = np.linspace(0.0, 1.0, N_SAMPLES)
    tx = tl[0] + u * (tr[0] - tl[0])
    bx = bl[0] + u * (br[0] - bl[0])
    ly = tl[1] + u * (bl[1] - tl[1])
    ry = tr[1] + u * (br[1] - tr[1])
    T = np.stack([tx, top(tx)], axis=1)
    B = np.stack([bx, bottom(bx)], axis=1)
    L = np.stack([left(ly), ly], axis=1)
    R = np.stack([right(ry), ry], axis=1)
    # Pin the shared corners exactly.
    T[0] = L[0] = tl
    T[-1] = R[0] = tr
    B[0] = L[-1] = bl
    B[-1] = R[-1] = br
    return T, B, L, R


# ---------------------------------------------------------------------------
# The warp
# ---------------------------------------------------------------------------


def _arc_param(pts: np.ndarray) -> np.ndarray:
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return d / max(d[-1], 1e-9)


def _arc_len(pts: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _homography(warp: Warp) -> tuple[np.ndarray, float, float]:
    """Homography taking the page corners to an upright rectangle (Wr x Hr)."""
    c = warp.corners()
    wr = 0.5 * (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3]))
    hr = 0.5 * (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1]))
    dst = np.array([[0, 0], [wr, 0], [wr, hr], [0, hr]], np.float64)
    return cv2.getPerspectiveTransform(c.astype(np.float32), dst.astype(np.float32)), wr, hr


def _persp(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), m).reshape(-1, 2)


class _Patch:
    """Evaluates the source point for normalized page coordinates (u, v)."""

    def __init__(self, warp: Warp) -> None:
        self.h, wr, hr = _homography(warp)
        self.hinv = np.linalg.inv(self.h)
        self.curves = {}
        for name in ("top", "bottom", "left", "right"):
            r = _persp(self.h, getattr(warp, name))
            self.curves[name] = (_arc_param(r), r)
        self.corners = np.array([[0, 0], [wr, 0], [wr, hr], [0, hr]], np.float64)

    def _curve(self, name: str, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t, r = self.curves[name]
        return np.interp(s, t, r[:, 0]), np.interp(s, t, r[:, 1])

    def rectified(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tx, ty = self._curve("top", u)
        bx, by = self._curve("bottom", u)
        lx, ly = self._curve("left", v)
        rx, ry = self._curve("right", v)
        c = self.corners
        bil_x = (1 - u) * (1 - v) * c[0, 0] + u * (1 - v) * c[1, 0] + u * v * c[2, 0] + (1 - u) * v * c[3, 0]
        bil_y = (1 - u) * (1 - v) * c[0, 1] + u * (1 - v) * c[1, 1] + u * v * c[2, 1] + (1 - u) * v * c[3, 1]
        x = (1 - v) * tx + v * bx + (1 - u) * lx + u * rx - bil_x
        y = (1 - v) * ty + v * by + (1 - u) * ly + u * ry - bil_y
        return x, y

    def source(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.rectified(u, v)
        m = self.hinv
        den = m[2, 0] * x + m[2, 1] * y + m[2, 2]
        sx = (m[0, 0] * x + m[0, 1] * y + m[0, 2]) / den
        sy = (m[1, 0] * x + m[1, 1] * y + m[1, 2]) / den
        return sx, sy


def make_warp(edges: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], *,
              min_px: float = 2.0, rel: float = 0.005, max_rel: float = 0.12,
              clipped: tuple[str, ...] = (), why: dict | None = None) -> Warp | None:
    """Build a Warp from traced edges, or None when no warp is needed.

    The warp is compared with the best rotation + scale of a rectangle (what
    plain deskew does). If they never differ by more than
    max(min_px, rel * page size) the page is flat and square to the camera,
    and None leaves it to deskew. A departure above `max_rel` of the page
    size is not a plausible curl or tilt (a torn page, an object on the
    glass), and also returns None. So does a distorted page with `clipped`
    sides (running off the scan): the bend or slant of a clipped side can't
    be seen, and flattening from the other sides alone makes the page worse.
    """
    T, B, L, R = (np.asarray(e, np.float64) for e in edges)
    probe = Warp(T, B, L, R, (1, 1), "")
    hmat, wr, hr = _homography(probe)
    rect = {k: _persp(hmat, v) for k, v in zip(("top", "bottom", "left", "right"), (T, B, L, R))}
    size = (
        max(1, int(round(0.5 * (_arc_len(rect["top"]) + _arc_len(rect["bottom"]))))),
        max(1, int(round(0.5 * (_arc_len(rect["left"]) + _arc_len(rect["right"]))))),
    )
    warp = Warp(T, B, L, R, size, "")
    patch = _Patch(warp)
    g = np.linspace(0.0, 1.0, 17)
    uu, vv = np.meshgrid(g, g)
    sx, sy = patch.source(uu.ravel(), vv.ravel())
    dst = np.stack([uu.ravel() * size[0], vv.ravel() * size[1]], axis=1)
    src = np.stack([sx, sy], axis=1)
    sim, _ = cv2.estimateAffinePartial2D(dst.astype(np.float32), src.astype(np.float32), method=cv2.LMEDS)
    if sim is None:
        return None
    pred = dst @ sim[:, :2].T + sim[:, 2]
    residual = float(np.max(np.linalg.norm(pred - src, axis=1)))
    page = float(max(size))
    tol = max(min_px, rel * page)
    if residual <= tol:
        return None
    if residual > max_rel * page:
        if why is not None:
            why["skip"] = "too far off a rectangle to be curl or tilt"
        return None
    if clipped:
        # The paper's own edge is missing on a clipped side, and with it that
        # side's bend or slant. Flattening from the other edges alone spreads
        # their correction across the page and bends it the other way, so a
        # distorted page that runs off the glass is left to plain deskew.
        if why is not None:
            why["skip"] = "page runs off the glass (" + ", ".join(clipped) + ")"
        return None
    # What kind of distortion: corners off a rotated rectangle is
    # perspective; edges bowed between their corners is curl.
    corner_dst = np.array([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]], np.float64)
    corner_pred = corner_dst @ sim[:, :2].T + sim[:, 2]
    persp = float(np.max(np.linalg.norm(corner_pred - warp.corners(), axis=1))) > tol
    sag = 0.0
    for r in rect.values():
        a, b = r[0], r[-1]
        n = np.array([a[1] - b[1], b[0] - a[0]]) / max(np.linalg.norm(b - a), 1e-9)
        sag = max(sag, float(np.max(np.abs((r - a) @ n))))
    curl = sag > tol
    kind = "+".join(k for k, on in (("perspective", persp), ("curl", curl)) if on) or "perspective"
    return Warp(T, B, L, R, size, kind, round(residual, 2))


def find_warp(mask: np.ndarray, why: dict | None = None, **kw: float) -> Warp | None:
    """Trace `mask` and build its warp; None when the page is flat or unclear.

    When a page shows distortion but is left alone (it can't be flattened
    safely), why["skip"] says why.
    """
    info: dict = {}
    edges = trace_outline(mask, info)
    if edges is None:
        return None
    return make_warp(edges, clipped=info.get("clipped", ()), why=why, **kw)


def source_maps(warp: Warp, out_size: tuple[int, int] | None = None, angle: float = 0.0,
                rows: tuple[int, int] | None = None, step: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """cv2.remap maps for output rows `rows` of the flattened page.

    `angle` folds a final rotation (rotate_keep_size convention) into the
    same resample. The map is evaluated exactly on a coarse grid and
    interpolated in between; the warp is smooth, so the error is far below a
    pixel.
    """
    ow, oh = out_size or warp.size
    r0, r1 = rows or (0, oh)
    patch = _Patch(warp)
    inv = None
    if abs(angle) >= 1e-3:
        inv = cv2.invertAffineTransform(cv2.getRotationMatrix2D((ow / 2.0, oh / 2.0), angle, 1.0))
    gx = np.arange(-step, ow + 2 * step, step, dtype=np.float64)
    gy = np.arange(r0 - step - (r0 % step), r1 + 2 * step, step, dtype=np.float64)
    X, Y = np.meshgrid(gx, gy)
    if inv is not None:
        X, Y = (inv[0, 0] * X + inv[0, 1] * Y + inv[0, 2], inv[1, 0] * X + inv[1, 1] * Y + inv[1, 2])
    sx, sy = patch.source(X / max(1, ow), Y / max(1, oh))
    coarse = np.dstack([sx, sy]).astype(np.float32)
    # Fractional grid coordinates of every output pixel, then bilinear lookup.
    fx = ((np.arange(ow, dtype=np.float32) - gx[0]) / step)
    fy = ((np.arange(r0, r1, dtype=np.float32) - gy[0]) / step)
    mx, my = np.meshgrid(fx.astype(np.float32), fy.astype(np.float32))
    full = cv2.remap(coarse, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(full[..., 0]), np.ascontiguousarray(full[..., 1])


def apply_warp(img: np.ndarray, warp: Warp, angle: float = 0.0,
               fill: int | tuple[int, ...] = 255, chunk: int = 1024) -> np.ndarray:
    """Flatten the page: one resample of `img` to warp.size, in row strips."""
    ow, oh = warp.size
    if isinstance(fill, (int, float)) and img.ndim == 3:
        fill = (int(fill),) * img.shape[2]
    out = np.empty((oh, ow) + img.shape[2:], img.dtype)
    for r0 in range(0, oh, chunk):
        r1 = min(oh, r0 + chunk)
        mx, my = source_maps(warp, angle=angle, rows=(r0, r1))
        out[r0:r1] = cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=fill)
    return out


# ---------------------------------------------------------------------------
# A page photographed on a table (no uniform lid)
# ---------------------------------------------------------------------------


def find_sheet(img_small: np.ndarray, *, min_area: float = 0.15, max_area: float = 0.95) -> tuple[np.ndarray, tuple[int, int, int]] | None:
    """Find bright paper on a darker, non-uniform surface (phone photos).

    Returns (mask, background BGR) or None. The paper must sit inside the
    frame with background visible on at least three sides: an already-cropped
    page fills the frame and is left alone, so dark art running off a page's
    edge can never be mistaken for a curled outline.
    """
    bgr = img_small if img_small.ndim == 3 else cv2.cvtColor(img_small, cv2.COLOR_GRAY2BGR)
    if bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
    h, w = bgr.shape[:2]
    if h < 40 or w < 40:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), max(1.0, min(h, w) / 300.0))
    thr, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (labels == i).astype(np.uint8)
    # Fill ink, panels and balloons inside the paper.
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mask = np.zeros_like(comp)
    cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 1, thickness=-1)
    # Cut thin bridges to bright clutter beside the page.
    k = max(3, int(round(min(h, w) * 0.01)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = labels == i
    area = float(mask.mean())
    if not min_area <= area <= max_area:
        return None
    touching = sum(bool(e.any()) for e in (mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    if touching > 1:
        return None
    paper = float(np.median(gray[mask]))
    outside = ~cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    if outside.mean() < 0.03:
        return None
    bg_gray = float(np.median(gray[outside]))
    if paper - bg_gray < 25.0:
        return None
    bg = tuple(int(v) for v in np.median(bgr[outside], axis=0))
    return mask, bg  # type: ignore[return-value]
