"""mangaprep-studio: prepare volumes in your browser, with Claude to help pick settings."""

from __future__ import annotations

import multiprocessing
import threading
import webbrowser
from pathlib import Path
from typing import Optional

import typer

from .server import serve
from .workspace import default_workspace

__all__ = ["app", "launch", "serve"]

app = typer.Typer(add_completion=False, help="Prepare manga scans in your browser, with Claude to help.")


def _start_viewer(library: Path, port: int):
    """The mangaprep viewer over the studio's library, beside the studio, for checking results."""
    from ..viewer.server import default_cache_dir
    from ..viewer.server import serve as serve_viewer

    for p in range(port, port + 20):
        try:
            httpd = serve_viewer([library], port=p, cache_dir=default_cache_dir())
        except OSError:
            continue
        threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.3}, daemon=True).start()
        return httpd, f"http://localhost:{httpd.server_address[1]}/"
    return None


def launch(workspace: Path, port: int = 8191, open_browser: bool = True) -> None:
    """Start the studio (and a viewer for its library) and block until Ctrl+C."""
    # pages are rendered in worker processes; start them fresh rather than forking this
    # multi-threaded server (Windows and macOS do that already)
    multiprocessing.set_start_method("spawn", force=True)
    httpd = None
    for p in range(port, port + 20):
        try:
            httpd = serve(workspace, port=p)
            break
        except OSError:
            continue
    if httpd is None:
        raise typer.BadParameter(f"No free port near {port}")
    studio = httpd.app  # type: ignore[attr-defined]
    studio.viewer = _start_viewer(studio.ws.library, httpd.server_address[1] + 1)
    url = f"http://localhost:{httpd.server_address[1]}/"
    typer.echo(f"mangaprep studio: {studio.ws.root}")
    typer.echo(f"Open {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        typer.echo("\nStopped.")
    finally:
        httpd.server_close()
        if studio.viewer:
            studio.viewer[0].server_close()


@app.command()
def main(
    workspace: Path | None = typer.Argument(
        None, help="Folder for volumes in progress and finished ones (default: ~/mangaprep-studio)"),
    port: int = typer.Option(8191, "--port", "-p", help="Port (the next free one is used if taken)"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not open a browser tab"),
) -> None:
    """Open the studio: drop in scans, preview, adjust settings, ask Claude, export."""
    launch(workspace or default_workspace(), port=port, open_browser=not no_browser)
