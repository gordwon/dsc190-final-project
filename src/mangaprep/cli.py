"""CLI interface for mangaprep."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import typer

from . import __version__
from .io_handler import InputError
from .pipeline import Config, run

app = typer.Typer(help="Clean up raw manga scans.", add_completion=False, no_args_is_help=True)


def version_callback(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.command()
def main(
    input: Optional[str] = typer.Argument(None, help="Folder, image, or .cbz/.zip/.pdf"),
    input_opt: Optional[str] = typer.Option(None, "--input", "-i", help="Input path (alias for positional INPUT)"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output folder or file"),
    mode: str = typer.Option("auto", "--mode", help="auto|bw|color", case_sensitive=False),
    split_spreads: bool = typer.Option(False, "--split-spreads/--no-split-spreads", help="Split landscape spreads"),
    reading_order: str = typer.Option("rtl", "--reading-order", help="rtl|ltr"),
    no_crop: bool = typer.Option(False, "--no-crop", help="Disable crop"),
    no_deskew: bool = typer.Option(False, "--no-deskew", help="Disable deskew"),
    view: bool = typer.Option(False, "--view", help="Open the result in the manga reader when done"),
    page_detect: bool = typer.Option(True, "--page-detect/--no-page-detect", help="Find the page against a uniform lid/bed anywhere on the glass (default on)"),
    padding: int = typer.Option(0, "--padding", help="Crop padding in px"),
    rotate: int = typer.Option(0, "--rotate", help="Rotate 0|90|180|270 clockwise"),
    exclude: list[str] = typer.Option(None, "--exclude", help="Page index/range/glob to exclude from consensus"),
    max_width: Optional[int] = typer.Option(None, "--max-width", help="Max output width"),
    max_height: Optional[int] = typer.Option(None, "--max-height", help="Max output height"),
    fmt: str = typer.Option("png", "--format", help="png|jpg|jpeg|webp"),
    quality: int = typer.Option(92, "--quality", help="JPEG/WebP quality"),
    cbz: bool = typer.Option(False, "--cbz", help="Write CBZ output"),
    pdf: bool = typer.Option(False, "--pdf", help="Write PDF output"),
    gamma: float = typer.Option(1.0, "--gamma", help="Gamma adjustment"),
    threshold: Optional[int] = typer.Option(None, "--threshold", help="Optional B/W threshold; off by default"),
    profile: str = typer.Option("flatbed", "--profile", help="flatbed|phone"),
    workers: int = typer.Option(min(4, os.cpu_count() or 1), "--workers", help="Worker processes"),
    spread_threshold: float = typer.Option(1.2, "--spread-threshold", help="Spread aspect threshold"),
    no_split: list[str] = typer.Option(None, "--no-split", help="Pages to not split"),
    paper_white: int = typer.Option(255, "--paper-white", help="Target paper white"),
    contrast: float = typer.Option(1.15, "--contrast", help="Contrast/S-curve strength"),
    saturation: float = typer.Option(1.15, "--saturation", help="Color saturation multiplier"),
    whiten: bool = typer.Option(True, "--whiten/--no-whiten", help="Neutralize near-neutral paper tint"),
    edge_trim: Optional[float] = typer.Option(None, "--edge-trim", help="Safety edge trim percent"),
    rotate_page: list[str] = typer.Option(None, "--rotate-page", help="Per-page rotation PAGE:DEG clockwise"),
    jacket: list[str] = typer.Option(None, "--jacket", help="Dust jacket or cover scan (image or 1-page PDF), placed before the pages; repeat for more, outside first"),
    jacket_rotate: Optional[int] = typer.Option(None, "--jacket-rotate", help="Rotate jackets 0|90|180|270 clockwise (default: same as --rotate)"),
    cover: bool = typer.Option(True, "--cover/--no-cover", help="Cut the front cover out of the first jacket and put it first"),
    join_spreads: bool = typer.Option(False, "--join-spreads/--no-join-spreads", help="Join two-page spreads scanned as separate pages into one image"),
    join: list[str] = typer.Option(None, "--join", help="Always join these pages, e.g. 4-5"),
    no_join: list[str] = typer.Option(None, "--no-join", help="Never join this pair (4-5) or page (4)"),
    join_parity: str = typer.Option("even", "--join-parity", help="Facing pages start on even (2-3, 4-5) or odd pages, or any"),
    two_up: bool = typer.Option(False, "--two-up/--no-two-up", help="Two pages side by side on each scan: cut them apart and put them in page order"),
    two_up_first: str = typer.Option("left", "--two-up-first", help="Which page of a two-up scan comes first: left|right (after --rotate)"),
    two_up_order: str = typer.Option("interleave", "--two-up-order", help="interleave: scan pairs hold pages two apart (1+3, then 2+4); sequential: each scan holds consecutive pages (1+2)"),
    dewarp: bool = typer.Option(False, "--dewarp/--no-dewarp", help="Flatten curled pages and undo perspective, traced from the page outline against the lid or table"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Analyze and print plan; write nothing"),
    debug_vis: bool = typer.Option(False, "--debug-vis", help="Write debug visualizations"),
    version: bool = typer.Option(False, "--version", callback=version_callback, is_eager=True, help="Show version"),
) -> None:
    src = input_opt or input
    if not src:
        raise typer.BadParameter("INPUT is required")
    mode_n = mode.lower()
    if mode_n not in {"auto", "bw", "color"}:
        raise typer.BadParameter("--mode must be auto, bw, or color")
    reading_order_n = reading_order.lower()
    if reading_order_n not in {"rtl", "ltr"}:
        raise typer.BadParameter("--reading-order must be rtl or ltr")
    profile_n = profile.lower()
    if profile_n not in {"flatbed", "phone"}:
        raise typer.BadParameter("--profile must be flatbed or phone")
    fmt_n = fmt.lower()
    if fmt_n not in {"png", "jpg", "jpeg", "webp"}:
        raise typer.BadParameter("--format must be png, jpg, jpeg, or webp")
    if rotate not in {0, 90, 180, 270}:
        raise typer.BadParameter("--rotate must be 0, 90, 180, or 270")
    if jacket_rotate is not None and jacket_rotate not in {0, 90, 180, 270}:
        raise typer.BadParameter("--jacket-rotate must be 0, 90, 180, or 270")
    join_parity_n = join_parity.lower()
    two_up_first_n = two_up_first.lower()
    if two_up_first_n not in {"left", "right"}:
        raise typer.BadParameter("--two-up-first must be left or right")
    two_up_order_n = two_up_order.lower()
    if two_up_order_n not in {"interleave", "sequential"}:
        raise typer.BadParameter("--two-up-order must be interleave or sequential")
    if join_parity_n not in {"even", "odd", "any"}:
        raise typer.BadParameter("--join-parity must be even, odd, or any")

    cfg = Config(
        input=src,
        output=str(output) if output else None,
        mode=mode_n,
        split_spreads=split_spreads,
        reading_order=reading_order_n,
        crop=not no_crop,
        deskew=not no_deskew,
        page_detect=page_detect,
        padding=padding,
        rotate=rotate,
        exclude=list(exclude or []),
        max_width=max_width,
        max_height=max_height,
        fmt=fmt_n,
        quality=quality,
        cbz=cbz,
        pdf=pdf,
        gamma=gamma,
        threshold=threshold,
        profile_preset=profile_n,
        workers=max(1, workers),
        spread_threshold=spread_threshold,
        no_split=list(no_split or []),
        dry_run=dry_run,
        debug_vis=debug_vis,
        contrast=contrast,
        saturation=saturation,
        paper_white=paper_white,
        whiten=whiten,
        edge_trim=edge_trim,
        rotate_page=list(rotate_page or []),
        jackets=list(jacket or []),
        jacket_rotate=jacket_rotate,
        cover=cover,
        join_spreads=join_spreads,
        join=list(join or []),
        no_join=list(no_join or []),
        join_parity=join_parity_n,
        two_up=two_up,
        two_up_first=two_up_first_n,
        two_up_order=two_up_order_n,
        dewarp=dewarp,
    )
    try:
        result = run(cfg)
    except InputError as exc:
        typer.secho(str(exc), err=True, fg=typer.colors.RED)
        raise typer.Exit(code=1)
    if view and not dry_run and result.outputs:
        from .viewer import launch

        archives = [p for p in result.outputs if p.suffix.lower() in {".cbz", ".pdf"}]
        launch([archives[0]] if archives else [Path(cfg.output)])


if __name__ == "__main__":
    app()
