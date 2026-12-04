"""Measure output image tone/color metrics for tuning verification."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def is_grayscale(img: np.ndarray) -> bool:
    if img.ndim == 2:
        return True
    if img.shape[2] < 3:
        return True
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    return bool(np.max(np.abs(r.astype(np.int16) - g.astype(np.int16))) < 3 and np.max(np.abs(g.astype(np.int16) - b.astype(np.int16))) < 3)


def measure_image(path: Path) -> dict:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read {path}")
    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        gray = img
    elif img.shape[2] == 4:
        bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        bgr = img[:, :, :3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    lum = gray.astype(np.float32)
    bright_thr = np.percentile(lum, 60)
    paper_mask = lum >= bright_thr
    if not np.any(paper_mask):
        paper_mask = lum >= np.percentile(lum, 40)
    paper_rgb = np.median(bgr[paper_mask].reshape(-1, 3)[:, ::-1], axis=0)  # RGB
    frac_ge_245 = float(np.mean(lum >= 245))
    p03 = float(np.percentile(lum, 0.3))
    p1 = float(np.percentile(lum, 1.0))

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.sqrt((lab[:, :, 1] - 128.0) ** 2 + (lab[:, :, 2] - 128.0) ** 2)
    top5_thr = np.percentile(chroma, 95)
    top5 = chroma >= top5_thr
    mean_chroma_top5 = float(np.mean(chroma[top5])) if np.any(top5) else 0.0

    return {
        "file": path.name,
        "paper_rgb": tuple(float(x) for x in paper_rgb),
        "frac_ge_245": frac_ge_245,
        "p03": p03,
        "p1": p1,
        "mean_chroma_top5": mean_chroma_top5,
        "grayscale": is_grayscale(img),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dir", type=Path)
    args = parser.parse_args()
    paths = sorted(
        p for p in args.dir.rglob("*")
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
        and "debug" not in p.relative_to(args.dir).parts  # debug-vis panels are not output
    )
    if not paths:
        print("No images found")
        return
    for p in paths:
        m = measure_image(p)
        r, g, b = m["paper_rgb"]
        print(
            f"{m['file']}\tgray={m['grayscale']}\tpaperRGB=({r:.1f},{g:.1f},{b:.1f})\t"
            f">=245={m['frac_ge_245']:.3f}\tp0.3={m['p03']:.1f}\tp1={m['p1']:.1f}\tchromaTop5={m['mean_chroma_top5']:.1f}"
        )


if __name__ == "__main__":
    main()
