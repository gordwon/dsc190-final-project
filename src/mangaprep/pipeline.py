"""Two-pass manga cleanup pipeline.

Pass 1 analyzes downscaled pages for volume-wide stats (crop, skew, mode).
Pass 2 renders full-resolution pages in deterministic order, optionally in a
process pool. One full-size image is held per worker.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from .color import VolumeProfile, classify_page, compute_page_stats, compute_profile, normalize
from .geometry import Box, content_box, downscale, estimate_skew, find_gutter_x, is_spread, rotate_90, rotate_keep_size, split_spread
from .io_handler import InputError, open_input, write_cbz, write_folder, write_pdf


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


@dataclass
class Plan:
    pages: list[PageAnalysis]
    profile: VolumeProfile
    consensus: list[Box]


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


def _analyze_one(args: tuple[int, str, dict[str, Any]]) -> dict[str, Any]:
    i, path_s, cfg_d = args
    cfg = Config(**cfg_d)
    path = Path(path_s)
    img = _load_image(path)
    h, w = img.shape[:2]
    # Orientation
    rot_k = {0: 0, 90: 1, 180: 2, 270: 3}.get(int(cfg.rotate), 0)
    if rot_k:
        img = rotate_90(img, rot_k)
        h, w = img.shape[:2]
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
    skew = estimate_skew(gray, max_angle=5.0 if cfg.profile_preset == "flatbed" else 8.0) if cfg.deskew else 0.0
    # For crop, estimate on deskewed small
    small_for_crop = small
    if abs(skew) > 0.1:
        small_for_crop = rotate_keep_size(small, skew, border_value=255)
    gray_crop = cv2.cvtColor(small_for_crop, cv2.COLOR_BGR2GRAY) if small_for_crop.ndim == 3 else small_for_crop
    box_small = content_box(gray_crop)
    box_full = Box(
        int(round(box_small.x0 / scale)),
        int(round(box_small.y0 / scale)),
        int(round(box_small.x1 / scale)),
        int(round(box_small.y1 / scale)),
    ).clamp(w, h)
    mode = classify_page(img) if cfg.mode == "auto" else cfg.mode
    stats = compute_page_stats(img)
    stats = dataclasses.replace(stats, mode=mode)
    return {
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
    }


def analyze(pages: list[Path], cfg: Config) -> Plan:
    """Pass 1: analyze pages and build a volume plan."""
    args = [(i + 1, str(p), dataclasses.asdict(cfg)) for i, p in enumerate(pages)]
    if cfg.workers > 1 and len(args) > 1:
        with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
            rows = list(ex.map(_analyze_one, args))
    else:
        rows = [_analyze_one(a) for a in args]

    analyses: list[PageAnalysis] = []
    stats_list = []
    for r in rows:
        content = Box(**r["content"])
        analyses.append(PageAnalysis(
            index=r["index"], source=Path(r["source"]), width=r["width"], height=r["height"],
            mode=r["mode"], skew=r["skew"], content=content, is_spread=r["is_spread"],
            gutter_x=r["gutter_x"], aspect=r["aspect"], gutter_score=r["gutter_score"],
        ))
        s = r["stats"]
        from .color import PageStats
        stats_list.append(PageStats(**s))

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
        excluded = _is_excluded(a.index, a.source.name, cfg.exclude)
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
    return Plan(pages=analyses, profile=profile, consensus=consensus)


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


def render_page(args: tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], str]) -> list[Path]:
    """Render one analyzed page at full resolution; top-level for process pool."""
    cfg_d, analysis_d, consensus_d, profile_d, out_dir = args
    cfg = Config(**cfg_d)
    a = analysis_d
    consensus = Box(**consensus_d)
    profile = VolumeProfile(**profile_d)
    path = Path(a["source"])
    img = _load_image(path)
    rot_k = {0: 0, 90: 1, 180: 2, 270: 3}.get(int(cfg.rotate), 0)
    if rot_k:
        img = rotate_90(img, rot_k)

    # split
    parts = [img]
    if a["is_spread"] and a["gutter_x"] is not None:
        parts = list(split_spread(img, int(a["gutter_x"]), cfg.reading_order))

    out_paths: list[Path] = []
    for pi, part in enumerate(parts):
        work = part
        # deskew at full res
        if cfg.deskew and abs(a["skew"]) > 0.1:
            border = 255
            if work.ndim == 3:
                border = tuple(int(x) for x in np.median(work.reshape(-1, work.shape[2]), axis=0))
            work = rotate_keep_size(work, a["skew"], border_value=border)
        # crop
        if cfg.crop:
            # scale consensus from original oriented size to this part if split
            if len(parts) == 2:
                oh, ow = a["height"], a["width"]
                gx = int(a["gutter_x"])
                if cfg.reading_order == "rtl":
                    part_box = Box(max(0, consensus.x0 - gx), consensus.y0, max(0, consensus.x1 - gx), consensus.y1) if pi == 0 else Box(consensus.x0, consensus.y0, min(gx, consensus.x1), consensus.y1)
                else:
                    part_box = Box(consensus.x0, consensus.y0, min(gx, consensus.x1), consensus.y1) if pi == 0 else Box(max(0, consensus.x0 - gx), consensus.y0, max(0, consensus.x1 - gx), consensus.y1)
                part_box = part_box.clamp(ow - gx if (pi == 0 and cfg.reading_order == "rtl") or (pi == 1 and cfg.reading_order == "ltr") else gx, oh)
            else:
                part_box = consensus
            part_box = part_box.pad(cfg.padding, work.shape[1], work.shape[0])
            x0, y0, x1, y1 = part_box.clamp(work.shape[1], work.shape[0]).x0, part_box.y0, part_box.x1, part_box.y1
            if x1 > x0 and y1 > y0:
                work = work[y0:y1, x0:x1]
        # tone
        mode = a["mode"] if cfg.mode == "auto" else cfg.mode
        work = normalize(
            work, mode, profile,
            gamma=cfg.gamma,
            contrast=getattr(cfg, "contrast", 1.15),
            threshold=cfg.threshold,
            paper_white=getattr(cfg, "paper_white", 255),
            saturation=getattr(cfg, "saturation", 1.15),
            whiten=getattr(cfg, "whiten", True),
        )
        # resize
        work = _resize_keep(work, cfg.max_width, cfg.max_height)
        ext = ".png" if cfg.fmt.lower() in {"png"} else ".jpg" if cfg.fmt.lower() in {"jpg", "jpeg"} else ".webp"
        tmp_name = f"tmp_{a['index']:05d}_{pi}.{ext.lstrip('.')}"
        out_path = Path(out_dir) / tmp_name
        _save_image(work, out_path, ext.lstrip("."), cfg.quality)
        out_paths.append(out_path)
    return out_paths


def run(cfg: Config) -> Result:
    if cfg.output is None and not cfg.dry_run:
        raise InputError("--output is required unless --dry-run is set")
    if cfg.fmt.lower() == "jpeg":
        cfg.fmt = "jpg"
    with open_input(cfg.input) as pages:
        plan = analyze(pages, cfg)
        if cfg.dry_run:
            _print_dry_run(plan, cfg)
            if cfg.debug_vis:
                out_base = Path(cfg.output) if cfg.output else Path("mangaprep_debug")
                _write_debug_vis(pages, plan, cfg, out_base / "debug")
            return Result(outputs=[], plan=plan)
        out = Path(cfg.output)  # type: ignore[arg-type]
        if out.resolve() == Path(cfg.input).resolve():
            raise InputError("Output path must not be the input path")
        out_is_archive = cfg.cbz or cfg.pdf or out.suffix.lower() in {".cbz", ".pdf"}
        with tempfile.TemporaryDirectory(prefix="mangaprep_out_") as td:
            render_dir = Path(td) / "pages"
            render_dir.mkdir()
            tasks = []
            for a, c in zip(plan.pages, plan.consensus):
                tasks.append((dataclasses.asdict(cfg), dataclasses.asdict(a) | {"source": str(a.source)}, dataclasses.asdict(c), dataclasses.asdict(plan.profile), str(render_dir)))
            if cfg.workers > 1 and len(tasks) > 1:
                with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
                    results = list(tqdm(ex.map(render_page, tasks), total=len(tasks), desc="render"))
            else:
                results = [render_page(t) for t in tqdm(tasks, desc="render")]
            # deterministic sequential rename
            seq_paths: list[Path] = []
            flat = [Path(p) for group in results for p in group]
            for i, src in enumerate(flat, start=1):
                ext = src.suffix.lower()
                dst = render_dir / f"page_{i:04d}{ext}"
                src.rename(dst)
                seq_paths.append(dst)
            outputs: list[Path] = []
            if cfg.debug_vis:
                dbg_dir = (out.parent / "debug") if out_is_archive else (out / "debug")
                _write_debug_vis(pages, plan, cfg, dbg_dir)
            if not out_is_archive:
                outputs = write_folder(seq_paths, out)
            else:
                if cfg.cbz or out.suffix.lower() == ".cbz":
                    cbz_path = out if out.suffix.lower() == ".cbz" else out.with_suffix(".cbz")
                    outputs.append(write_cbz(seq_paths, cbz_path))
                if cfg.pdf or out.suffix.lower() == ".pdf":
                    pdf_path = out if out.suffix.lower() == ".pdf" else out.with_suffix(".pdf")
                    outputs.append(write_pdf(seq_paths, pdf_path))
        return Result(outputs=outputs, plan=plan)


def _print_dry_run(plan: Plan, cfg: Config) -> None:
    print(f"{'idx':>4} {'name':<24} {'size':>10} {'mode':>5} {'spread':>6} {'skew':>7} {'content':>20}")
    for a, c in zip(plan.pages, plan.consensus):
        spread = f"{'yes' if a.is_spread else 'no'}:{a.aspect:.2f}/{a.gutter_score:.2f}"
        print(f"{a.index:4d} {a.source.name[:24]:<24} {a.width}x{a.height:>5} {a.mode:>5} {spread:>10} {a.skew:7.2f} {c.x0},{c.y0},{c.x1},{c.y1}")
    p = plan.profile
    print(f"profile bw_white={p.bw_paper_white:.1f} bw_black={p.bw_black_point:.1f} color_paper={p.color_paper_rgb}")


def _write_debug_vis(pages: list[Path], plan: Plan, cfg: Config, dbg_dir: Path) -> None:
    dbg_dir.mkdir(parents=True, exist_ok=True)
    for src, a, c in zip(pages, plan.pages, plan.consensus):
        img = _load_image(src)
        rot_k = {0: 0, 90: 1, 180: 2, 270: 3}.get(int(cfg.rotate), 0)
        if rot_k:
            img = rotate_90(img, rot_k)
        vis = img.copy()
        if vis.ndim == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(vis, (c.x0, c.y0), (c.x1, c.y1), (0, 255, 0), 3)
        ac = a.content
        cv2.rectangle(vis, (ac.x0, ac.y0), (ac.x1, ac.y1), (0, 0, 255), 2)
        if a.is_spread and a.gutter_x is not None:
            cv2.line(vis, (a.gutter_x, 0), (a.gutter_x, vis.shape[0]), (255, 0, 0), 2)
        cv2.putText(vis, f"skew={a.skew:.2f} mode={a.mode}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        after = vis
        side = np.hstack([cv2.resize(img if img.ndim==3 else cv2.cvtColor(img,cv2.COLOR_GRAY2BGR), (after.shape[1], after.shape[0])), after])
        h, w = side.shape[:2]
        if w > 1600:
            s = 1600 / w
            side = cv2.resize(side, (1600, int(h*s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dbg_dir / f"debug_{a.index:04d}.jpg"), side)
