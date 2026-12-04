"""Generate synthetic demo images for docs/tests without using real scans."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def make_demo_page(size: tuple[int, int] = (900, 1300), seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w, h = size
    # Yellowed paper + uneven lighting
    yy, xx = np.mgrid[0:h, 0:w]
    base = 235 - (xx / w) * 18 - (yy / h) * 10
    noise = rng.normal(0, 2.0, (h, w))
    paper = np.clip(base + noise, 180, 250).astype(np.uint8)
    img = cv2.cvtColor(paper, cv2.COLOR_GRAY2BGR)
    img[:, :, 0] = np.clip(img[:, :, 0] - 12, 0, 255)  # less blue => yellow tint

    # scanner bed margin
    margin = 45
    bed = np.full_like(img, 35)
    bed[margin : h - margin, margin : w - margin] = img[margin : h - margin, margin : w - margin]
    img = bed

    # panel borders
    cv2.rectangle(img, (90, 120), (810, 520), (20, 20, 20), 4)
    cv2.rectangle(img, (90, 560), (430, 1160), (20, 20, 20), 4)
    cv2.rectangle(img, (470, 560), (810, 1160), (20, 20, 20), 4)

    # halftone region
    for y in range(610, 1110, 8):
        for x in range(520, 770, 8):
            cv2.circle(img, (x, y), 2, (80, 80, 80), -1)

    # text-like strokes
    for y in range(160, 470, 28):
        cv2.line(img, (130, y), (760 - (y % 3) * 40, y), (30, 30, 30), 3)
    for y in range(610, 1120, 26):
        cv2.line(img, (120, y), (400 - (y % 4) * 20, y), (35, 35, 35), 3)

    # slight rotation
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 1.2, 1.0)
    img = cv2.warpAffine(img, m, (w, h), borderValue=(35, 35, 35))
    return img


def main() -> None:
    out_dir = Path("docs/img")
    out_dir.mkdir(parents=True, exist_ok=True)
    before = make_demo_page()
    cv2.imwrite(str(out_dir / "demo_before.png"), before)
    gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (0, 0), 25)
    flat = np.clip(gray.astype(np.float32) * (245.0 / np.clip(bg, 1, 255)), 0, 255).astype(np.uint8)
    after = flat[80:-80, 80:-80]
    cv2.imwrite(str(out_dir / "demo_after.png"), after)


if __name__ == "__main__":
    main()
