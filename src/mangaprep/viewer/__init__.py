"""mangaprep-view: a lightweight local manga reader for mangaprep output."""

from __future__ import annotations

import threading
import webbrowser
from pathlib import Path
from typing import List, Optional

import typer

from .library import Library
from .server import default_cache_dir, serve

__all__ = ["Library", "serve", "launch", "app", "default_roots"]

app = typer.Typer(add_completion=False, help="Read mangaprep output in your browser.")


def launch(roots: list[Path], host: str = "127.0.0.1", port: int = 8190, open_browser: bool = True) -> None:
    """Start the viewer and block until Ctrl+C."""
    httpd = None
    for p in ([port] + list(range(port + 1, port + 20)) if port else [0]):
        try:
            httpd = serve(roots, host=host, port=p, cache_dir=default_cache_dir())
            break
        except OSError:
            continue
    if httpd is None:
        raise typer.BadParameter(f"No free port near {port}")
    lib = httpd.app.library  # type: ignore[attr-defined]
    shown_host = "localhost" if host in ("127.0.0.1", "0.0.0.0", "::") else host
    url = f"http://{shown_host}:{httpd.server_address[1]}/"
    n_vol = len(lib.volumes)
    start = url + (f"#/read/{next(iter(lib.volumes))}/1" if n_vol == 1 else "")
    typer.echo(f"mangaprep viewer: {len(lib.series)} series, {n_vol} volumes")
    for w in lib.warnings:
        typer.secho(f"  {w}", fg=typer.colors.YELLOW, err=True)
    typer.echo(f"Open {start}  (Ctrl+C to stop)")
    if host not in ("127.0.0.1", "localhost", "::1"):
        typer.secho("  Listening beyond this computer: anyone on the network can read the library.",
                    fg=typer.colors.YELLOW, err=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(start)).start()
    try:
        httpd.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        typer.echo("\nStopped.")
    finally:
        httpd.server_close()


def default_roots() -> list[Path]:
    """What to open when no path is given: the finished volumes under ./scans.

    A series folder with a ``clean`` subfolder holds raw scans, PDF copies and superseded
    builds next to it, so only ``clean`` is opened for it. A series folder without one (such
    as finished light-novel PDFs) is opened as it is. Without ./scans, the current folder.
    """
    scans = Path("scans")
    if not scans.is_dir():
        return [Path(".")]
    roots: list[Path] = []
    for series in sorted(p for p in scans.iterdir() if p.is_dir() and not p.name.startswith(".")):
        clean = series / "clean"
        roots.append(clean if clean.is_dir() else series)
    return roots or [scans]


@app.command()
def main(
    paths: Optional[List[Path]] = typer.Argument(
        None, help="Library folders, volume folders, .cbz/.zip or .pdf files "
                   "(default: ./scans if it exists, else the current folder)"),
    port: int = typer.Option(8190, "--port", "-p", help="Port (next free one is used if taken; 0 = any)"),
    host: str = typer.Option("127.0.0.1", "--host", help="Interface to bind; keep the default for local use"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not open a browser tab"),
) -> None:
    """Open a manga reader for mangaprep output (folders, .cbz, .pdf)."""
    launch(list(paths) if paths else default_roots(), host=host, port=port, open_browser=not no_browser)
