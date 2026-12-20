"""Two-pass manga cleanup pipeline.

Pass 1 analyzes downscaled pages for volume-wide stats (crop, skew, mode).
Pass 2 renders full-resolution pages in deterministic order, optionally in a
process pool. One full-size image is held per worker.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from .dewarp import Warp, apply_warp, find_sheet, find_warp
from .color import VolumeProfile, classify_page, compute_page_stats, compute_profile, normalize
from .geometry import Box, PageFind, content_box, content_skew, downscale, estimate_skew, skew_evidence, find_gutter_x, find_page, inscribed_box, is_spread, page_mask, rotate_90, rotate_keep_size, split_spread, trim_borders
from .io_handler import InputError, open_input, write_cbz, write_folder, write_pdf
from .jacket import find_white_paper, front_cover, paper_crop
from .spreads import detect_spreads, edge_ink, join_pages, parse_pairs
from .twoup import detect_regions, two_up_order


# Progress bars show a count only. Elapsed/remaining seconds were misleading:
# pages differ a lot in cost (two-up scans, dewarped pages, jackets) and pool
# results used to arrive in bursts, so the estimate jumped around.
_BAR_FORMAT = "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}"


def _run_tasks(fn: Callable[[Any], Any], tasks: list[Any], workers: int, desc: str) -> list[Any]:
    """Run fn over tasks (in a process pool when workers > 1), keeping task order.

    The bar ticks as each task finishes, not in submission order.
    """
    bar = tqdm(total=len(tasks), desc=desc, bar_format=_BAR_FORMAT)
    try:
        if workers > 1 and len(tasks) > 1:
            out: list[Any] = [None] * len(tasks)
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(fn, t): n for n, t in enumerate(tasks)}
                for f in as_completed(futs):
                    out[futs[f]] = f.result()
                    bar.update()
            return out
        out = []
        for t in tasks:
            out.append(fn(t))
            bar.update()
        return out
    finally:
        bar.close()


@dataclass
class Config:
    input: str
    output: str | None = None
    mode: str = "auto"
    split_spreads: bool = False
    reading_order: str = "rtl"
    crop: bool = True
    deskew: bool = True
    padding: int = 0
    rotate: int = 0
    exclude: list[str] = field(default_factory=list)
    max_width: int | None = None
    max_height: int | None = None
    fmt: str = "png"
    quality: int = 92
    cbz: bool = False
    pdf: bool = False
    gamma: float = 1.0
    threshold: int | None = None
    profile_preset: str = "flatbed"
    workers: int = 1
    dry_run: bool = False
    debug_vis: bool = False
    spread_threshold: float = 1.2
    no_split: list[str] = field(default_factory=list)
    contrast: float = 1.15
    saturation: float = 1.15
    paper_white: int = 255
    whiten: bool = True
    edge_trim: float | None = None
    rotate_page: list[str] = field(default_factory=list)
    page_detect: bool = True
    jackets: list[str] = field(default_factory=list)  # jacket/cover scans, placed first
    jacket_rotate: int | None = None  # default: same as rotate
    cover: bool = True  # cut the front cover out of the first jacket and put it first
    join_spreads: bool = False  # auto-join facing pages that bleed into the binding
    join: list[str] = field(default_factory=list)  # forced joins, "4-5"
    no_join: list[str] = field(default_factory=list)  # vetoes, "4-5" or "4"
    join_parity: str = "even"  # facing pairs start on even (2-3, 4-5) or odd pages
    two_up: bool = False  # two pages side by side on each scan
    two_up_first: str = "left"  # which of the two comes first: left | right
    two_up_order: str = "interleave"  # interleave (p, p+2 then p+1, p+3) | sequential (p, p+1)
    dewarp: bool = False  # flatten curled pages and undo perspective from the page outline
    # Halves of joined spreads, page -> the side of it that meets the other
    # half ("left"/"right"); set internally once the joins are planned.
    seam_sides: dict[int, str] = field(default_factory=dict)


# Skew below this many degrees is not worth a resample.
ROT_EPS = 0.03
SPREAD_SEAM_INSET = 0.006  # share of a spread half's width cut off its seam side
SPREAD_SEAM_MAX = 0.03  # most of a spread half's width the seam side may move in
EDGE_TOP_MAX_DIFF = 0.5  # deg a spread half's top edge may differ from its print estimate
SKEW_WIDE_RANGE = 3.0  # deg around the paper edge searched when the narrow window finds no peak


@dataclass
class PageAnalysis:
    index: int
    source: Path
    width: int
    height: int
    mode: str
    skew: float
    content: Box
    is_spread: bool
    gutter_x: int | None
    aspect: float
    gutter_score: float
    trim: tuple[int, int, int, int] = (0, 0, 0, 0)
    trim_detected: bool = False
    paper_rgb_before: tuple[float, float, float] = (0.0, 0.0, 0.0)
    page_found: bool = False  # page located against the lid/bed
    skew_source: str = ""  # content, edge or "" (none)
    fill: tuple[int, int, int] | None = None  # deskew fill (lid color)
    kind: str = "page"  # page | jacket
    edge_ink: tuple[float, float] = (0.0, 0.0)  # ink along (left, right) edges of the crop
    region: tuple[int, int, int, int] | None = None  # two-up: this page's part of the raw scan (x0, y0, x1, y1)
    warp: dict | None = None  # Warp.to_dict() at full resolution when the page was dewarped
    warp_skip: str = ""  # why a distorted page was left to plain deskew


@dataclass
class Plan:
    pages: list[PageAnalysis]
    profile: VolumeProfile
    consensus: list[Box]
    joins: list[tuple[int, int]] = field(default_factory=list)  # page index pairs joined into spreads


@dataclass
class Result:
    outputs: list[Path]
    plan: Plan


def _load_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        with Image.open(path) as im:
            im.load()
            arr = np.array(im)
        if arr.ndim == 2:
            return arr
        if arr.shape[2] == 3:
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    return img


def _save_image(img: np.ndarray, path: Path, fmt: str, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = fmt.lower().lstrip(".")
    if fmt == "jpeg":
        fmt = "jpg"
    if fmt == "jpg":
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality), int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR), int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444)]
        ok, buf = cv2.imencode(".jpg", img, params)
    elif fmt == "webp":
        ok, buf = cv2.imencode(".webp", img, [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)])
    else:
        ok, buf = cv2.imencode(".png", img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
        path = path.with_suffix(".png")
    if not ok:
        raise IOError(f"Failed to encode {path}")
    path.write_bytes(buf.tobytes())


def _is_excluded(idx: int, name: str, patterns: list[str]) -> bool:
    for pat in patterns:
        pat = pat.strip()
        if not pat:
            continue
        if pat.isdigit() and int(pat) == idx:
            return True
        if "-" in pat and all(p.strip().isdigit() for p in pat.split("-", 1)):
            a, b = [int(p.strip()) for p in pat.split("-", 1)]
            if a <= idx <= b:
                return True
        if Path(name).match(pat) or name == pat:
            return True
    return False


def _page_rotate_k(idx: int, name: str, patterns: list[str]) -> int:
    for pat in patterns:
        pat = pat.strip()
        if not pat or ":" not in pat:
            continue
        key, deg_s = pat.rsplit(":", 1)
        key = key.strip()
        try:
            deg = int(deg_s.strip())
        except ValueError:
            continue
        match = (key.isdigit() and int(key) == idx) or Path(name).match(key) or name == key
        if match:
            return {0: 0, 90: 1, 180: 2, 270: 3}.get(deg % 360, 0)
    return 0


def _rot_k(cfg: Config, idx: int, name: str, kind: str = "page") -> int:
    """Quarter turns for one input: --rotate (or --jacket-rotate) plus --rotate-page."""
    if kind == "jacket":
        deg = cfg.rotate if cfg.jacket_rotate is None else cfg.jacket_rotate
        return {0: 0, 90: 1, 180: 2, 270: 3}.get(int(deg) % 360, 0)
    k = {0: 0, 90: 1, 180: 2, 270: 3}.get(int(cfg.rotate), 0)
    return (k + _page_rotate_k(idx, name, cfg.rotate_page)) % 4


def _load_oriented(
    path: Path, cfg: Config, idx: int, kind: str = "page", region: Any = None,
    raw: np.ndarray | None = None,
) -> np.ndarray:
    """Load a scan (or use `raw`, already loaded), cut out its two-up region
    if any, and turn it upright."""
    img = _load_image(path) if raw is None else raw
    if region is not None:
        x0, y0, x1, y1 = (int(v) for v in region)
        img = img[y0:y1, x0:x1]
    rot_k = _rot_k(cfg, idx, path.name, kind)
    if rot_k:
        return rotate_90(img, rot_k)
    return np.ascontiguousarray(img)


def _gutter_score(gray: np.ndarray) -> float:
    h, w = gray.shape[:2]
    center = w // 2
    band = max(2, int(w * 0.15))
    lo = max(0, center - band)
    hi = min(w, center + band)
    region = gray[:, lo:hi].astype(np.float32)
    if region.size == 0:
        return 0.0
    col = region.mean(axis=0)
    col = (col - col.min()) / (np.ptp(col) + 1e-6)
    return float(np.max(np.maximum(col, 1 - col)) - np.median(col))


def _analyze_one(args: tuple[Any, ...], raw: np.ndarray | None = None) -> dict[str, Any]:
    i, path_s, cfg_d, kind = args[:4]
    region = args[4] if len(args) > 4 else None
    cfg = Config(**cfg_d)
    path = Path(path_s)
    if kind == "jacket":
        return _analyze_jacket(i, path, cfg)
    r = _analyze_page(i, path, cfg, region, raw)
    return r | {"region": region}


def _analyze_group(group: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
    """Analyze the pages of one scan (two on a two-up scan) from one decode."""
    if len(group) == 1:
        return [_analyze_one(group[0])]
    raw = _load_image(Path(group[0][1]))
    return [_analyze_one(a, raw) for a in group]


def _by_scan(items: list[Any], key: Any) -> list[list[int]]:
    """Positions of `items` grouped by scan, in order of first appearance."""
    groups: dict[Any, list[int]] = {}
    for n, item in enumerate(items):
        groups.setdefault(key(item), []).append(n)
    return list(groups.values())


def _analyze_page(i: int, path: Path, cfg: Config, region: Any, raw: np.ndarray | None = None) -> dict[str, Any]:
    # Orientation
    img = _load_oriented(path, cfg, i, "page", region, raw)
    h, w = img.shape[:2]
    max_angle = 5.0 if cfg.profile_preset == "flatbed" else 8.0
    if cfg.page_detect:
        det, dscale = downscale(img, 2000)
        page = find_page(det)
        if page is not None:
            if cfg.dewarp:
                pmask = page_mask(det, page.bg_lab, page.tol)
                why: dict = {}
                warp = find_warp(pmask, why)
                if warp is not None:
                    return _analyze_warped_page(i, path, det, pmask, dscale, warp, page.bg_bgr, cfg)
                return _analyze_found_page(i, path, img, det, dscale, page, cfg, max_angle) | {"warp_skip": why.get("skip", "")}
            return _analyze_found_page(i, path, img, det, dscale, page, cfg, max_angle)
        if cfg.dewarp:
            # No uniform lid: a page photographed on a table.
            sheet = find_sheet(det)
            if sheet is not None:
                warp = find_warp(sheet[0])  # off a table: a skip falls back to content cropping
                if warp is not None:
                    return _analyze_warped_page(i, path, det, sheet[0], dscale, warp, sheet[1], cfg)
    small, scale = downscale(img, 1400)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    aspect = w / max(1, h)
    gscore = _gutter_score(gray)
    spread = False
    gutter = None
    if cfg.split_spreads and not _is_excluded(i, path.name, cfg.no_split):
        spread = is_spread(small, aspect_threshold=cfg.spread_threshold)
        if spread:
            gutter_full = find_gutter_x(small)
            gutter = int(round(gutter_full / scale))
    skew = estimate_skew(gray, max_angle=max_angle) if cfg.deskew else 0.0
    # For crop, estimate on deskewed small
    small_for_crop = small
    if abs(skew) >= ROT_EPS:
        small_for_crop = rotate_keep_size(small, skew, border_value=255)
    trim = trim_borders(small_for_crop, skew_angle=skew, profile_preset=cfg.profile_preset, edge_trim_pct=cfg.edge_trim)
    gray_crop = cv2.cvtColor(small_for_crop, cv2.COLOR_BGR2GRAY) if small_for_crop.ndim == 3 else small_for_crop
    box_small = content_box(gray_crop)
    box_small = Box(
        max(box_small.x0, trim.left),
        max(box_small.y0, trim.top),
        min(box_small.x1, gray_crop.shape[1] - trim.right),
        min(box_small.y1, gray_crop.shape[0] - trim.bottom),
    ).clamp(gray_crop.shape[1], gray_crop.shape[0])
    box_full = Box(
        int(round(box_small.x0 / scale)),
        int(round(box_small.y0 / scale)),
        int(round(box_small.x1 / scale)),
        int(round(box_small.y1 / scale)),
    ).clamp(w, h)
    trim_full = (
        int(round(trim.left / scale)),
        int(round(trim.top / scale)),
        int(round(trim.right / scale)),
        int(round(trim.bottom / scale)),
    )
    mode = classify_page(img) if cfg.mode == "auto" else cfg.mode
    stats = compute_page_stats(img)
    stats = dataclasses.replace(stats, mode=mode)
    crop_gray = gray_crop[box_small.y0:box_small.y1, box_small.x0:box_small.x1]
    return {
        "edge_ink": edge_ink(crop_gray) if crop_gray.size else (0.0, 0.0),
        "index": i,
        "source": str(path),
        "width": w,
        "height": h,
        "mode": mode,
        "skew": skew,
        "content": dataclasses.asdict(box_full),
        "is_spread": spread,
        "gutter_x": gutter,
        "aspect": aspect,
        "gutter_score": gscore,
        "stats": dataclasses.asdict(stats),
        "trim": trim_full,
        "trim_detected": trim.detected,
        "paper_rgb_before": stats.paper_rgb,
        "skew_source": "content" if skew else "",
    }


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _page_skew(img: np.ndarray, fb: Box, page: PageFind, max_angle: float) -> tuple[float, str]:
    """Skew correction for a page found against the lid.

    Printed content (panel borders, text) decides, since that is what must
    look straight; the paper's own edges are the fallback for pages without
    strong straight lines (covers, title pages) and the starting point of the
    search, so a page placed at a larger angle is still in range.
    """
    edge = page.edge_angle or 0.0
    # Interior only: the paper edges are measured separately and would pull
    # the content estimate toward the paper angle.
    ix, iy = int(fb.width * 0.03), int(fb.height * 0.03)
    region = img[fb.y0 + iy:fb.y1 - iy, fb.x0 + ix:fb.x1 - ix]
    content = None
    if region.size and min(region.shape[:2]) > 50:
        g = _gray(downscale(region, 1400)[0])
        content = content_skew(g, center=edge, half_range=1.2)
        # Loose sheets cut out of a book can have their print a degree or
        # more off the cut edge. The narrow window then finds no peak, or
        # settles on a weak one near the paper angle. The wider window is
        # searched only then, and trusted only with backing: its peak lies
        # outside the narrow window (which found nothing there) or the
        # whole-page projection search agrees with it.
        ev = skew_evidence(g, max_angle)
        if content is None or (ev is not None and abs(ev - content) > 0.3):
            wide = content_skew(g, center=edge, half_range=SKEW_WIDE_RANGE)
            if wide is not None:
                backed = ev is not None and abs(ev - wide) <= 0.2
                outside = abs(wide - edge) > 1.1
                if backed or (content is None and outside):
                    content = wide
    if content is not None and abs(content) <= max_angle:
        return round(content, 2), "content"
    if page.edge_angle is not None:
        return round(edge, 2), "edge"
    return 0.0, ""


def _analyze_found_page(
    i: int, path: Path, img: np.ndarray, det: np.ndarray, dscale: float,
    page: PageFind, cfg: Config, max_angle: float,
) -> dict[str, Any]:
    """Analysis for a page located against the lid: find page -> deskew -> tight crop."""
    h, w = img.shape[:2]
    pb = page.box
    fb = Box(*(int(round(v / dscale)) for v in (pb.x0, pb.y0, pb.x1, pb.y1))).clamp(w, h)
    skew, source = _page_skew(img, fb, page, max_angle) if cfg.deskew else (0.0, "")
    if cfg.deskew and i in cfg.seam_sides and "top" in page.side_angles:
        # One half of a spread: both halves were trimmed together at the top,
        # so their top edges are one straight line across the spread. Turning
        # each by its own top edge keeps art that runs across the seam in
        # line, where independent estimates can differ by a fraction of a
        # degree and break it. Only when the print agrees with that edge,
        # since on loose sheets the print can sit a degree off the cut.
        top = round(float(page.side_angles["top"]), 2)
        if abs(top - skew) <= EDGE_TOP_MAX_DIFF:
            skew, source = top, "edge-top"
    # Rotate the detection image with lid-colored fill, so rotation wedges and
    # the tilted paper edges both read as background, then take the largest
    # box that lies inside the page.
    det_r = rotate_keep_size(det, skew, border_value=page.bg_bgr) if abs(skew) >= ROT_EPS else det
    mask = page_mask(det_r, page.bg_lab, page.tol)
    ib = inscribed_box(mask, coverage=0.97)
    # Safety inset against the paper's edge shadow and torn fibres.
    pct = 0.003 if cfg.edge_trim is None else max(0.0, cfg.edge_trim) / 100.0
    inset = int(round(pct * min(ib.width, ib.height)))
    ib = Box(ib.x0 + inset, ib.y0 + inset, ib.x1 - inset, ib.y1 - inset)
    if i in cfg.seam_sides:
        # A spread half's seam side is the edge it was cut or torn out of the
        # binding along: a ragged band of fibres with lid showing between
        # them, which reads as a white line down the middle of the spread.
        # The cut edge need not be square to the top edge the half was turned
        # by either, so the seam side is moved in until its whole height lies
        # on paper. A tear deeper than the limit never gets there; then only
        # the fixed inset is kept rather than cutting art all the way down.
        seam_left = cfg.seam_sides[i] == "left"
        cut = int(round(SPREAD_SEAM_INSET * ib.width))
        limit = int(round(SPREAD_SEAM_MAX * ib.width))
        step = 1 if seam_left else -1
        start = ib.x0 + cut if seam_left else ib.x1 - 1 - cut
        x, moved = start, cut
        while moved < limit and float(mask[ib.y0:ib.y1, x].mean()) < 0.999:
            x += step
            moved += 1
        if moved >= limit:
            x = start
        ib = Box(x, ib.y0, ib.x1, ib.y1) if seam_left else Box(ib.x0, ib.y0, x + 1, ib.y1)
    box_full = Box(
        int(np.ceil(ib.x0 / dscale)), int(np.ceil(ib.y0 / dscale)),
        int(np.floor(ib.x1 / dscale)), int(np.floor(ib.y1 / dscale)),
    ).clamp(w, h)
    # Tone and mode from the paper itself, never the lid.
    sx, sy = int(fb.width * 0.02), int(fb.height * 0.02)
    page_img = img[fb.y0 + sy:fb.y1 - sy, fb.x0 + sx:fb.x1 - sx]
    if page_img.size == 0:
        page_img = img
    mode = classify_page(page_img) if cfg.mode == "auto" else cfg.mode
    stats = dataclasses.replace(compute_page_stats(page_img), mode=mode)
    # Spread detection on the cropped page, not the sheet.
    crop_small = det_r[ib.y0:ib.y1, ib.x0:ib.x1]
    cg = _gray(crop_small)
    spread = False
    gutter = None
    if cfg.split_spreads and not _is_excluded(i, path.name, cfg.no_split) and crop_small.size:
        spread = is_spread(crop_small, aspect_threshold=cfg.spread_threshold)
        if spread:
            gutter = box_full.x0 + int(round(find_gutter_x(crop_small) / dscale))
    return {
        "edge_ink": edge_ink(cg) if cg.size else (0.0, 0.0),
        "index": i,
        "source": str(path),
        "width": w,
        "height": h,
        "mode": mode,
        "skew": skew,
        "content": dataclasses.asdict(box_full),
        "is_spread": spread,
        "gutter_x": gutter,
        "aspect": box_full.width / max(1, box_full.height),
        "gutter_score": _gutter_score(cg) if cg.size else 0.0,
        "stats": dataclasses.asdict(stats),
        "trim": (box_full.x0, box_full.y0, w - box_full.x1, h - box_full.y1),
        "trim_detected": True,
        "paper_rgb_before": stats.paper_rgb,
        "page_found": True,
        "skew_source": source,
        "fill": page.bg_bgr,
    }


def _analyze_warped_page(
    i: int, path: Path, det: np.ndarray, mask: np.ndarray, dscale: float,
    warp: Warp, fill: tuple[int, int, int], cfg: Config,
) -> dict[str, Any]:
    """Analysis for a page whose outline is curled or in perspective.

    The page is flattened onto an upright rectangle from its outline, so the
    paper is straight by construction. The print can still sit slightly
    rotated on the paper, so the panel borders of the flattened page decide a
    final small rotation, as in the plain deskew path; both happen in one
    resample at render time. Everything else (crop, tone, mode, spreads) is
    measured on the flattened page, and `content`/`gutter_x` are in its frame.
    """
    flat = apply_warp(det, warp, fill=fill)
    fh, fw = flat.shape[:2]
    skew, source = 0.0, "outline"
    if cfg.deskew:
        ix, iy = int(fw * 0.03), int(fh * 0.03)
        found = content_skew(_gray(flat[iy:fh - iy, ix:fw - ix]), center=0.0, half_range=1.2)
        if found is not None and abs(found) >= ROT_EPS:
            skew, source = round(found, 2), "content"
    # Keep the largest box inside the paper after the final rotation (its
    # corner wedges, and slivers where the page ran off the glass), then a
    # safety inset against frayed paper edges.
    inside = apply_warp(mask.astype(np.uint8) * 255, warp, angle=skew, fill=0)
    ib = inscribed_box(inside > 127, coverage=0.99)
    pct = 0.003 if cfg.edge_trim is None else max(0.0, cfg.edge_trim) / 100.0
    inset = int(round(pct * min(ib.width, ib.height)))
    ib = Box(ib.x0 + inset, ib.y0 + inset, ib.x1 - inset, ib.y1 - inset)
    full = warp.scaled(1.0 / dscale)
    W, H = full.size
    sx, sy = W / fw, H / fh
    box_full = Box(int(np.ceil(ib.x0 * sx)), int(np.ceil(ib.y0 * sy)),
                   int(np.floor(ib.x1 * sx)), int(np.floor(ib.y1 * sy))).clamp(W, H)
    flat_r = rotate_keep_size(flat, skew, border_value=fill) if skew else flat
    crop_small = flat_r[ib.y0:ib.y1, ib.x0:ib.x1]
    page_img = crop_small if crop_small.size else flat
    mode = classify_page(page_img) if cfg.mode == "auto" else cfg.mode
    stats = dataclasses.replace(compute_page_stats(page_img), mode=mode)
    cg = _gray(page_img)
    spread = False
    gutter = None
    if cfg.split_spreads and not _is_excluded(i, path.name, cfg.no_split) and crop_small.size:
        spread = is_spread(crop_small, aspect_threshold=cfg.spread_threshold)
        if spread:
            gutter = box_full.x0 + int(round(find_gutter_x(crop_small) * sx))
    return {
        "edge_ink": edge_ink(cg) if cg.size else (0.0, 0.0),
        "index": i,
        "source": str(path),
        "width": W,
        "height": H,
        "mode": mode,
        "skew": skew,
        "content": dataclasses.asdict(box_full),
        "is_spread": spread,
        "gutter_x": gutter,
        "aspect": box_full.width / max(1, box_full.height),
        "gutter_score": _gutter_score(cg) if cg.size else 0.0,
        "stats": dataclasses.asdict(stats),
        "trim": (box_full.x0, box_full.y0, W - box_full.x1, H - box_full.y1),
        "trim_detected": True,
        "paper_rgb_before": stats.paper_rgb,
        "page_found": True,
        "skew_source": source,
        "fill": tuple(int(v) for v in fill),
        "warp": full.to_dict(),
    }


def _analyze_jacket(i: int, path: Path, cfg: Config) -> dict[str, Any]:
    """A jacket or cover scan: always color, never split, never in the consensus.

    A jacket is usually white paper on a white lid, which `find_page` can't
    separate, so `find_white_paper` goes first; a jacket laid on a dark
    sheet is found by `find_page` like any page.
    """
    img = _load_image(path)
    rot_k = _rot_k(cfg, i, path.name, "jacket")
    if rot_k:
        img = rotate_90(img, rot_k)
    h, w = img.shape[:2]
    det, dscale = downscale(img, 2000)
    max_angle = 5.0
    paper = find_white_paper(det) if cfg.page_detect else None
    if paper is None:
        page = find_page(det) if cfg.page_detect else None
        if page is not None:
            r = _analyze_found_page(i, path, img, det, dscale, page, dataclasses.replace(cfg, split_spreads=False, mode="color"), max_angle)
            return r | {"kind": "jacket", "mode": "color", "stats": r["stats"] | {"mode": "color"}}
        # Nothing to find (already cropped): keep it whole.
        stats = dataclasses.replace(compute_page_stats(img), mode="color")
        return {
            "index": i, "source": str(path), "width": w, "height": h, "mode": "color", "skew": 0.0,
            "content": dataclasses.asdict(Box(0, 0, w, h)), "is_spread": False, "gutter_x": None,
            "aspect": w / max(1, h), "gutter_score": 0.0, "stats": dataclasses.asdict(stats),
            "trim": (0, 0, 0, 0), "trim_detected": False, "paper_rgb_before": stats.paper_rgb,
            "kind": "jacket",
        }
    skew = paper.angle if cfg.deskew and abs(paper.angle) <= max_angle else 0.0
    mask = paper.mask.astype(np.uint8) * 255
    if abs(skew) >= ROT_EPS:
        mask = rotate_keep_size(mask, skew, border_value=0)
    pct = 0.004 if cfg.edge_trim is None else max(0.0, cfg.edge_trim) / 100.0
    ib = paper_crop(mask > 127, inset_pct=pct)
    box_full = Box(
        int(np.ceil(ib.x0 / dscale)), int(np.ceil(ib.y0 / dscale)),
        int(np.floor(ib.x1 / dscale)), int(np.floor(ib.y1 / dscale)),
    ).clamp(w, h)
    pb = paper.box
    fb = Box(*(int(round(v / dscale)) for v in (pb.x0, pb.y0, pb.x1, pb.y1))).clamp(w, h)
    sx, sy = int(fb.width * 0.02), int(fb.height * 0.02)
    page_img = img[fb.y0 + sy:fb.y1 - sy, fb.x0 + sx:fb.x1 - sx]
    stats = dataclasses.replace(compute_page_stats(page_img if page_img.size else img), mode="color")
    return {
        "index": i, "source": str(path), "width": w, "height": h, "mode": "color", "skew": skew,
        "content": dataclasses.asdict(box_full), "is_spread": False, "gutter_x": None,
        "aspect": box_full.width / max(1, box_full.height), "gutter_score": 0.0,
        "stats": dataclasses.asdict(stats),
        "trim": (box_full.x0, box_full.y0, w - box_full.x1, h - box_full.y1),
        "trim_detected": True, "paper_rgb_before": stats.paper_rgb, "page_found": True,
        "skew_source": "edge" if skew else "", "fill": (paper.lid, paper.lid, paper.lid),
        "kind": "jacket",
    }


def _plan_joins(analyses: list[PageAnalysis], cfg: Config) -> list[tuple[int, int]]:
    """Page pairs to join: forced --join pairs plus detected spreads, minus --no-join."""
    pages = {a.index: a for a in analyses if a.kind == "page"}
    vetoed_pairs: set[tuple[int, int]] = set()
    vetoed_pages: set[int] = set()
    for spec in cfg.no_join:
        spec = spec.strip()
        if spec.isdigit():
            vetoed_pages.add(int(spec))
        else:
            vetoed_pairs.update(parse_pairs([spec]))
    forced = parse_pairs(cfg.join)
    candidates = list(forced)
    if cfg.join_spreads:
        # A page already split from a scanned spread is not half of another.
        edges = {i: a.edge_ink for i, a in pages.items() if not a.is_spread}
        candidates += detect_spreads(edges, cfg.reading_order, cfg.join_parity)
    joins: list[tuple[int, int]] = []
    used: set[int] = set()
    for pair in candidates:
        a, b = pair
        if pair in joins or a in used or b in used:
            continue
        if pair not in forced and (pair in vetoed_pairs or a in vetoed_pages or b in vetoed_pages):
            continue
        if a not in pages or b not in pages or pages[a].is_spread or pages[b].is_spread:
            continue
        joins.append(pair)
        used.update(pair)
    return sorted(joins)


def _rows_to_analyses(rows: list[dict[str, Any]]) -> tuple[list[PageAnalysis], list[Any]]:
    analyses: list[PageAnalysis] = []
    stats_list = []
    for r in rows:
        content = Box(**r["content"])
        analyses.append(PageAnalysis(
            index=r["index"], source=Path(r["source"]), width=r["width"], height=r["height"],
            mode=r["mode"], skew=r["skew"], content=content, is_spread=r["is_spread"],
            gutter_x=r["gutter_x"], aspect=r["aspect"], gutter_score=r["gutter_score"],
            trim=tuple(r.get("trim", (0,0,0,0))),
            trim_detected=bool(r.get("trim_detected", False)),
            paper_rgb_before=tuple(r.get("paper_rgb_before", (0.0,0.0,0.0))),
            page_found=bool(r.get("page_found", False)),
            skew_source=str(r.get("skew_source", "")),
            fill=tuple(r["fill"]) if r.get("fill") is not None else None,
            kind=str(r.get("kind", "page")),
            edge_ink=tuple(r.get("edge_ink", (0.0, 0.0))),
            region=tuple(r["region"]) if r.get("region") is not None else None,
            warp=r.get("warp"),
            warp_skip=str(r.get("warp_skip", "")),
        ))
        s = r["stats"]
        from .color import PageStats
        stats_list.append(PageStats(**s))

    return analyses, stats_list


def analyze(
    pages: list[Path], cfg: Config, jackets: list[Path] | None = None,
    regions: list[Any] | None = None,
) -> Plan:
    """Pass 1: analyze jackets and pages and build a volume plan.

    Jackets come first in the plan and in the output, in the order given.
    `regions` (two-up) gives each page its part of its scan; a scan with two
    pages appears twice in `pages`.
    """
    cfg_d = dataclasses.asdict(cfg)
    regions = regions or [None] * len(pages)
    args: list[tuple[Any, ...]] = [(i + 1, str(p), cfg_d, "jacket") for i, p in enumerate(jackets or [])]
    args += [(i + 1, str(p), cfg_d, "page", r) for i, (p, r) in enumerate(zip(pages, regions))]
    # Two pages cut from one scan are analyzed together, from one decode.
    groups = _by_scan(args, lambda a: (a[3], a[1]) if len(a) > 4 and a[4] is not None else id(a))
    tasks = [[args[n] for n in g] for g in groups]
    grouped = _run_tasks(_analyze_group, tasks, cfg.workers, "analyze")
    rows: list[dict[str, Any]] = [{}] * len(args)
    for g, res in zip(groups, grouped):
        for n, r in zip(g, res):
            rows[n] = r

    analyses, stats_list = _rows_to_analyses(rows)
    # The halves of a spread are straightened again by their shared top
    # paper edge (see _analyze_found_page) so the art meets across the seam.
    joins = _plan_joins(analyses, cfg)
    halves = {i for pair in joins for i in pair}
    redo = [n for n, a in enumerate(analyses) if a.kind == "page" and a.index in halves and a.page_found]
    if redo and cfg.deskew:
        # In each pair the first (earlier) page sits on the right in a
        # right-to-left book, so it meets the other half with its left side.
        first_side = "left" if cfg.reading_order == "rtl" else "right"
        other = {"left": "right", "right": "left"}[first_side]
        sides = {a: first_side for a, _ in joins} | {b: other for _, b in joins}
        cfg_j = dict(cfg_d, seam_sides=sides)
        jargs = [tuple(args[n][:2]) + (cfg_j,) + tuple(args[n][3:]) for n in redo]
        jgroups = _by_scan(jargs, lambda a: (a[3], a[1]) if len(a) > 4 and a[4] is not None else id(a))
        jres = _run_tasks(_analyze_group, [[jargs[k] for k in g] for g in jgroups], cfg.workers, "spreads")
        for g, res in zip(jgroups, jres):
            for k, r in zip(g, res):
                rows[redo[k]] = r
        analyses, stats_list = _rows_to_analyses(rows)

    profile = compute_profile(stats_list)
    # Consensus crop grouped by approximate size and mode, excluding marked pages.
    boxes = []
    sizes = []
    included = []
    for a in analyses:
        if not cfg.crop:
            boxes.append(Box(0, 0, a.width, a.height))
            sizes.append((a.width, a.height))
            included.append(False)
            continue
        excluded = a.kind == "jacket" or _is_excluded(a.index, a.source.name, cfg.exclude)
        boxes.append(a.content)
        sizes.append((a.width, a.height))
        included.append(not excluded)
    # Group by (rounded aspect/size bucket, mode)
    groups: dict[tuple[str, int, int], list[int]] = {}
    for i, a in enumerate(analyses):
        if not included[i]:
            continue
        key = (a.mode, round(a.width / 100), round(a.height / 100))
        groups.setdefault(key, []).append(i)
    consensus = list(boxes)
    for idxs in groups.values():
        gboxes = [boxes[i] for i in idxs]
        gsizes = [sizes[i] for i in idxs]
        cboxes = _consensus_with_outlier_guard(gboxes, gsizes)
        for j, i in enumerate(idxs):
            consensus[i] = cboxes[j]
    # Excluded pages keep own box but clamp mildly.
    for i, a in enumerate(analyses):
        if included[i] or not cfg.crop:
            continue
        consensus[i] = a.content
    # Phone profile: a page with a detected strip/corner keeps its own box,
    # since phone framing varies per shot; consensus is the fallback.
    if cfg.profile_preset == "phone" and cfg.crop:
        for i, a in enumerate(analyses):
            if a.trim_detected:
                consensus[i] = a.content
    # A page found against the lid has an exact box; where it sits on the
    # glass varies per scan, so the volume consensus must not move it.
    if cfg.crop:
        for i, a in enumerate(analyses):
            if a.page_found:
                consensus[i] = a.content
    return Plan(pages=analyses, profile=profile, consensus=consensus, joins=joins)


def _consensus_with_outlier_guard(boxes: list[Box], sizes: list[tuple[int, int]]) -> list[Box]:
    from .geometry import consensus_box
    return consensus_box(boxes, sizes, min_pages=3, trim=0.1, outlier_tol=0.08)


def _resize_keep(img: np.ndarray, max_w: int | None, max_h: int | None) -> np.ndarray:
    if not max_w and not max_h:
        return img
    h, w = img.shape[:2]
    scale = 1.0
    if max_w and w > max_w:
        scale = min(scale, max_w / w)
    if max_h and h > max_h:
        scale = min(scale, max_h / h)
    if scale >= 1.0:
        return img
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def apply_geometry(img: np.ndarray, a: dict[str, Any], box: Box, cfg: Config) -> list[np.ndarray]:
    """Deskew (or dewarp) the whole oriented scan, crop to `box`, then split a spread.

    `box` and `gutter_x` are in the deskewed full-resolution frame, or in the
    flattened page's frame for a dewarped page.
    """
    work = img
    warp = a.get("warp")
    if warp is not None:
        fill = a.get("fill") or 255
        if not isinstance(fill, (int, float)):
            fill = tuple(int(v) for v in fill)
            if work.ndim == 2:
                fill = int(round(float(np.mean(fill))))
            elif len(fill) < work.shape[2]:
                fill = fill + (255,) * (work.shape[2] - len(fill))
        angle = a["skew"] if cfg.deskew and abs(a["skew"]) >= ROT_EPS else 0.0
        work = apply_warp(work, Warp.from_dict(warp), angle=angle, fill=fill)
    elif cfg.deskew and abs(a["skew"]) >= ROT_EPS:
        fill = a.get("fill")
        if fill is None:
            fill = 255
            if work.ndim == 3:
                fill = tuple(int(x) for x in np.median(work.reshape(-1, work.shape[2]), axis=0))
        elif work.ndim == 2:
            fill = int(round(float(np.mean(fill))))
        work = rotate_keep_size(work, a["skew"], border_value=fill)
    x0 = 0
    if cfg.crop:
        b = box.pad(cfg.padding, work.shape[1], work.shape[0])
        if b.width > 0 and b.height > 0:
            work = work[b.y0:b.y1, b.x0:b.x1]
            x0 = b.x0
    if a["is_spread"] and a["gutter_x"] is not None:
        return list(split_spread(work, int(a["gutter_x"]) - x0, cfg.reading_order))
    return [work]


def render_group(group: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], str]]) -> list[list[Path]]:
    """Render the pages of one scan (two on a two-up scan) from one decode."""
    if len(group) == 1:
        return [render_page(group[0])]
    raw = _load_image(Path(group[0][1]["source"]))
    return [render_page(t, raw) for t in group]


def render_page(
    args: tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], str],
    raw: np.ndarray | None = None,
) -> list[Path]:
    """Render one analyzed page at full resolution; top-level for process pool."""
    cfg_d, analysis_d, consensus_d, profile_d, out_dir = args
    cfg = Config(**cfg_d)
    a = analysis_d
    consensus = Box(**consensus_d)
    profile = VolumeProfile(**profile_d)
    path = Path(a["source"])
    img = _load_oriented(path, cfg, int(a["index"]), a.get("kind", "page"), a.get("region"), raw)

    out_paths: list[Path] = []
    for pi, work in enumerate(apply_geometry(img, a, consensus, cfg)):
        # tone
        mode = a["mode"] if cfg.mode == "auto" or a.get("kind") == "jacket" else cfg.mode
        work = normalize(
            work, mode, profile,
            gamma=cfg.gamma,
            contrast=getattr(cfg, "contrast", 1.15),
            threshold=cfg.threshold,
            paper_white=getattr(cfg, "paper_white", 255),
            saturation=getattr(cfg, "saturation", 1.15),
            whiten=getattr(cfg, "whiten", True),
        )
        # Images that get joined or cut later stay lossless and full size
        # here; `_finish` encodes them once at the end.
        lossless = bool(a.get("lossless"))
        if not lossless:
            work = _resize_keep(work, cfg.max_width, cfg.max_height)
        fmt = "png" if lossless else cfg.fmt.lower()
        ext = ".png" if fmt == "png" else ".jpg" if fmt in {"jpg", "jpeg"} else ".webp"
        tmp_name = f"tmp_{a.get('kind', 'page')}_{a['index']:05d}_{pi}{ext}"
        out_path = Path(out_dir) / tmp_name
        _save_image(work, out_path, ext.lstrip("."), cfg.quality)
        out_paths.append(out_path)
    return out_paths


def _finish(img: np.ndarray, path: Path, cfg: Config, max_width: int | None) -> Path:
    """Resize and encode a lossless intermediate in the output format."""
    img = _resize_keep(img, max_width, cfg.max_height)
    fmt = cfg.fmt.lower()
    out = path.with_suffix(".png" if fmt == "png" else ".jpg" if fmt in {"jpg", "jpeg"} else ".webp")
    if out != path:
        path.unlink()
    _save_image(img, out, fmt, cfg.quality)
    return out


def _assemble(plan: Plan, results: list[list[Path]], cfg: Config, render_dir: Path) -> list[Path]:
    """Order outputs as cover, jackets, pages; join planned spreads; cut the cover."""
    by_index = {a.index: (a, r) for a, r in zip(plan.pages, results) if a.kind == "page"}
    jackets = [(a, r) for a, r in zip(plan.pages, results) if a.kind == "jacket"]
    page_widths = [c.width for a, c in zip(plan.pages, plan.consensus) if a.kind == "page" and not a.is_spread]
    joined_second = {b for _, b in plan.joins}
    join_of = {a: b for a, b in plan.joins}

    out: list[Path] = []
    cover: Path | None = None
    if jackets and cfg.cover:
        a0, r0 = jackets[0]
        img = _load_image(r0[0])
        hint = None
        if page_widths:
            # Page width at the jacket's render scale (both were scanned at
            # the same dpi; the jacket render is not resized).
            box_w = next(c.width for a, c in zip(plan.pages, plan.consensus) if a is a0)
            hint = int(np.median(page_widths) * img.shape[1] / max(1, box_w))
        cut = front_cover(img, hint, cfg.reading_order)
        if cut is not None:
            cover = _finish(np.ascontiguousarray(cut), render_dir / "tmp_cover.png", cfg, cfg.max_width)
        else:
            print(f"note: no spine found on {a0.source.name}; no separate front cover")
    wide = cfg.max_width * 2 if cfg.max_width else None  # jackets and spreads are landscape
    for _, r in jackets:
        out.extend(_finish(_load_image(p), p, cfg, wide) for p in r)
    for idx in sorted(by_index):
        if idx in joined_second:
            continue
        a, r = by_index[idx]
        if idx in join_of:
            first = _load_image(r[0])
            second_path = by_index[join_of[idx]][1][0]
            spread = join_pages(first, _load_image(second_path), cfg.reading_order)
            second_path.unlink()
            out.append(_finish(spread, r[0], cfg, wide))
        else:
            out.extend(r)
    return ([cover] if cover else []) + out


def _plan_two_up(scans: list[Path], cfg: Config) -> tuple[list[Path], list[Any]]:
    """Find the pages on each two-up scan and list them in reading order."""
    k = {0: 0, 90: 1, 180: 2, 270: 3}.get(int(cfg.rotate) % 360, 0)
    args = [(str(p), k, cfg.two_up_first) for p in scans]
    if cfg.workers > 1 and len(args) > 1:
        with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
            found = list(ex.map(detect_regions, args))
    else:
        found = [detect_regions(a) for a in args]
    singles = [p.name for p, f in zip(scans, found) if len(f) < 2]
    if singles:
        shown = ", ".join(singles[:5]) + (f" and {len(singles) - 5} more" if len(singles) > 5 else "")
        print(f"note: one page found on {len(singles)} two-up scan(s): {shown}")
    pages: list[Path] = []
    regions: list[Any] = []
    for s, j in two_up_order([len(f) for f in found], cfg.two_up_order):
        pages.append(scans[s])
        regions.append(found[s][j] if len(found[s]) > 1 else None)
    return pages, regions


def run(cfg: Config) -> Result:
    if cfg.output is None and not cfg.dry_run:
        raise InputError("--output is required unless --dry-run is set")
    if cfg.fmt.lower() == "jpeg":
        cfg.fmt = "jpg"
    if cfg.join_parity not in {"even", "odd", "any"}:
        raise InputError("--join-parity must be even, odd, or any")
    if cfg.two_up_first not in {"left", "right"}:
        raise InputError("--two-up-first must be left or right")
    if cfg.two_up_order not in {"interleave", "sequential"}:
        raise InputError("--two-up-order must be interleave or sequential")
    try:
        parse_pairs(cfg.join)
        parse_pairs([s for s in cfg.no_join if not s.strip().isdigit()])
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    with contextlib.ExitStack() as stack:
        pages = stack.enter_context(open_input(cfg.input))
        jackets: list[Path] = []
        for j in cfg.jackets:
            jackets.extend(stack.enter_context(open_input(j)))
        regions = None
        if cfg.two_up:
            pages, regions = _plan_two_up(list(pages), cfg)
        plan = analyze(pages, cfg, jackets, regions)
        if cfg.dry_run:
            _print_dry_run(plan, cfg)
            if cfg.debug_vis:
                out_base = Path(cfg.output) if cfg.output else Path("mangaprep_debug")
                _write_debug_vis(plan, cfg, out_base / "debug")
            return Result(outputs=[], plan=plan)
        out = Path(cfg.output)  # type: ignore[arg-type]
        if out.resolve() == Path(cfg.input).resolve():
            raise InputError("Output path must not be the input path")
        out_is_archive = cfg.cbz or cfg.pdf or out.suffix.lower() in {".cbz", ".pdf"}
        in_joins = {i for pair in plan.joins for i in pair}
        with tempfile.TemporaryDirectory(prefix="mangaprep_out_") as td:
            render_dir = Path(td) / "pages"
            render_dir.mkdir()
            tasks = []
            for a, c in zip(plan.pages, plan.consensus):
                lossless = (a.kind == "jacket") or (a.index in in_joins)
                tasks.append((dataclasses.asdict(cfg), dataclasses.asdict(a) | {"source": str(a.source), "lossless": lossless}, dataclasses.asdict(c), dataclasses.asdict(plan.profile), str(render_dir)))
            groups = _by_scan(tasks, lambda t: t[1]["source"] if t[1].get("region") is not None else id(t))
            gtasks = [[tasks[n] for n in g] for g in groups]
            grouped = _run_tasks(render_group, gtasks, cfg.workers, "render")
            results: list[list[Path]] = [[] for _ in tasks]
            for g, res in zip(groups, grouped):
                for n, r in zip(g, res):
                    results[n] = [Path(p) for p in r]
            flat = _assemble(plan, results, cfg, render_dir)
            # deterministic sequential rename
            seq_paths: list[Path] = []
            for i, src in enumerate(flat, start=1):
                dst = render_dir / f"page_{i:04d}{src.suffix.lower()}"
                src.rename(dst)
                seq_paths.append(dst)
            outputs: list[Path] = []
            if cfg.debug_vis:
                dbg_dir = (out.parent / "debug") if out_is_archive else (out / "debug")
                _write_debug_vis(plan, cfg, dbg_dir)
            if not out_is_archive:
                outputs = write_folder(seq_paths, out)
            else:
                if cfg.cbz or out.suffix.lower() == ".cbz":
                    cbz_path = out if out.suffix.lower() == ".cbz" else out.with_suffix(".cbz")
                    outputs.append(write_cbz(seq_paths, cbz_path))
                if cfg.pdf or out.suffix.lower() == ".pdf":
                    pdf_path = out if out.suffix.lower() == ".pdf" else out.with_suffix(".pdf")
                    outputs.append(write_pdf(seq_paths, pdf_path, cfg.reading_order))
        return Result(outputs=outputs, plan=plan)


def _warp_label(a: PageAnalysis) -> str:
    if not a.warp:
        return "skip" if a.warp_skip else "-"
    return {"perspective": "persp", "curl": "curl", "perspective+curl": "p+curl"}.get(a.warp["kind"], a.warp["kind"])


def _print_dry_run(plan: Plan, cfg: Config) -> None:
    print(f"{'idx':>4} {'name':<24} {'size':>10} {'mode':>5} {'spread':>10} {'skew':>7} {'src':>7} {'page':>4} {'warp':>6} {'trim(l,t,r,b)':>22} {'crop(wxh)':>10} {'paperRGB->pred':>20}")
    seen: dict[Path, int] = {}
    for a, c in zip(plan.pages, plan.consensus):
        name = a.source.name
        if a.region is not None:
            # Two-up: which page of the scan, in scan order (1 = first side).
            seen[a.source] = seen.get(a.source, 0) + 1
            name = f"{a.source.stem[:19]}#{seen[a.source]}"
        spread = f"{'yes' if a.is_spread else 'no'}:{a.aspect:.2f}/{a.gutter_score:.2f}"
        label = f"J{a.index}" if a.kind == "jacket" else str(a.index)
        pr = tuple(int(round(x)) for x in a.paper_rgb_before)
        pred = (cfg.paper_white, cfg.paper_white, cfg.paper_white) if a.mode=='bw' else pr
        crop = f"{c.width}x{c.height}"
        print(f"{label:>4} {name[:24]:<24} {a.width}x{a.height:>5} {a.mode:>5} {spread:>10} {a.skew:7.2f} {a.skew_source or '-':>7} {'lid' if a.page_found else '-':>4} {_warp_label(a):>6} {str(a.trim):>22} {crop:>10} {str(pr)+'->'+str(pred):>20}")
    for a in plan.pages:
        if a.warp_skip:
            print(f"not dewarped: page {a.index}: {a.warp_skip}; deskewed instead")
    if plan.joins:
        print("spreads joined (pages): " + ", ".join(f"{x}-{y}" for x, y in plan.joins))
    elif cfg.join_spreads:
        print("spreads joined: none found")
    p = plan.profile
    print(f"profile bw_white={p.bw_paper_white:.1f} bw_black={p.bw_black_point:.1f} color_paper={tuple(round(x,1) for x in p.color_paper_rgb)}")


def _write_debug_vis(plan: Plan, cfg: Config, dbg_dir: Path) -> None:
    dbg_dir.mkdir(parents=True, exist_ok=True)
    for a, c in zip(plan.pages, plan.consensus):
        before = _load_oriented(a.source, cfg, a.index, a.kind, a.region)
        if before.ndim == 2:
            before_vis = cv2.cvtColor(before, cv2.COLOR_GRAY2BGR)
        else:
            before_vis = before[:, :, :3].copy() if before.shape[2] == 4 else before.copy()
        H, W = before_vis.shape[:2]
        # Boxes live in the deskewed frame; map their corners back onto the
        # original scan so the overlay shows exactly what is kept.
        skew = a.skew if cfg.deskew and abs(a.skew) >= ROT_EPS else 0.0
        inv = cv2.invertAffineTransform(cv2.getRotationMatrix2D((W / 2.0, H / 2.0), skew, 1.0))

        def back(pts: list[tuple[float, float]]) -> np.ndarray:
            arr = np.hstack([np.array(pts, np.float64), np.ones((len(pts), 1))]) @ inv.T
            return np.round(arr).astype(np.int32).reshape(-1, 1, 2)

        def quad(b: Box) -> np.ndarray:
            return back([(b.x0, b.y0), (b.x1, b.y0), (b.x1, b.y1), (b.x0, b.y1)])

        lw = max(3, int(round(max(H, W) / 600)))
        if a.warp is not None:
            # A dewarped page: show the traced outline that was flattened.
            wp = Warp.from_dict(a.warp)
            cv2.polylines(before_vis, [np.round(wp.outline()).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), lw + 1)
            for cx, cy in wp.corners():
                cv2.circle(before_vis, (int(round(cx)), int(round(cy))), 3 * lw, (255, 0, 255), -1)
        elif not a.page_found:
            # Trim box: yellow if real strips were detected, orange if safety inset only.
            tl, tt, tr, tb = a.trim
            tcol = (0, 255, 255) if a.trim_detected else (0, 165, 255)
            cv2.rectangle(before_vis, (tl, tt), (W - tr, H - tb), tcol, lw)
            cv2.polylines(before_vis, [quad(a.content)], True, (0, 0, 255), lw)
        if a.warp is None:
            cv2.polylines(before_vis, [quad(c)], True, (0, 255, 0), lw + 1)
        if a.is_spread and a.gutter_x is not None and a.warp is None:
            cv2.polylines(before_vis, [back([(a.gutter_x, c.y0), (a.gutter_x, c.y1)])], False, (255, 0, 0), lw)

        # processed right panel: same geometry as the render
        parts = apply_geometry(before, dataclasses.asdict(a), c, cfg)
        if len(parts) == 2:
            sep = np.full((parts[0].shape[0], max(8, parts[0].shape[1] // 60)) + parts[0].shape[2:], 128, parts[0].dtype)
            hh = min(p.shape[0] for p in parts)
            work = np.hstack([parts[1][:hh], sep[:hh], parts[0][:hh]]) if cfg.reading_order == "rtl" else np.hstack([parts[0][:hh], sep[:hh], parts[1][:hh]])
        else:
            work = parts[0]
        mode = a.mode if cfg.mode == "auto" or a.kind == "jacket" else cfg.mode
        work = normalize(work, mode, plan.profile, gamma=cfg.gamma, contrast=cfg.contrast, threshold=cfg.threshold, paper_white=cfg.paper_white, saturation=cfg.saturation, whiten=cfg.whiten)
        after_vis = work if work.ndim == 3 else cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
        pr = tuple(int(round(x)) for x in a.paper_rgb_before)
        # estimate after paper RGB
        if after_vis.ndim == 3:
            g = cv2.cvtColor(after_vis, cv2.COLOR_BGR2GRAY)
            mask = g >= np.percentile(g, 60)
            pa = tuple(int(round(x)) for x in np.median(after_vis[mask].reshape(-1,3)[:, ::-1], axis=0)) if np.any(mask) else pr
        else:
            pa = pr
        after_vis = after_vis.copy()
        lines = [
            f"mode={mode} skew={a.skew:.2f} ({a.skew_source or 'none'})",
            f"paper {pr} -> {pa}",
            f"dewarped ({a.warp['kind']}, {a.warp['residual']:.0f} px off a rectangle)" if a.warp
            else f"page found on lid, margins l,t,r,b={a.trim}" if a.page_found
            else f"trim l,t,r,b={a.trim} {'detected' if a.trim_detected else 'safety'}",
        ]
        scale = after_vis.shape[0] / 900.0  # panel is shown at 900 px tall
        font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, max(1, int(round(1.5 * scale)))
        widths = [cv2.getTextSize(t, font, fs, th)[0][0] for t in lines]
        box_h = int((16 + 26 * len(lines)) * scale)
        x1 = min(after_vis.shape[1], int(28 * scale) + max(widths))
        # Dark backing box so the label reads over white paper and art.
        roi = after_vis[:box_h, :x1]
        roi[:] = (roi.astype(np.float32) * 0.35).astype(np.uint8)
        for n, text in enumerate(lines):
            y = int((30 + n * 26) * scale)
            cv2.putText(after_vis, text, (int(14 * scale), y), font, fs, (255, 255, 255), th, cv2.LINE_AA)
        h = 900
        bw = int(before_vis.shape[1] * h / max(1, before_vis.shape[0]))
        aw = int(after_vis.shape[1] * h / max(1, after_vis.shape[0]))
        side = np.hstack([
            cv2.resize(before_vis, (bw, h), interpolation=cv2.INTER_AREA),
            cv2.resize(after_vis, (aw, h), interpolation=cv2.INTER_AREA),
        ])
        if side.shape[1] > 1600:
            s = 1600 / side.shape[1]
            side = cv2.resize(side, (1600, int(side.shape[0]*s)), interpolation=cv2.INTER_AREA)
        name = f"debug_jacket_{a.index}.jpg" if a.kind == "jacket" else f"debug_{a.index:04d}.jpg"
        cv2.imwrite(str(dbg_dir / name), side)
