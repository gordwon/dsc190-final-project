"""A small local HTTP server for the manga viewer (standard library only).

Routes:
  GET /                         the single-page reader app
  GET /api/library              series, volumes and page counts (rescans)
  GET /api/volume/<vid>         one volume with page sizes and neighbours
  GET /page/<vid>/<n>           page image (n starts at 0)
  GET /thumb/<vid>/<n>?w=320    JPEG thumbnail, cached in memory

Pages are looked up by volume id and index only, never by path, so nothing
outside the scanned library can be served. Binds to 127.0.0.1 by default.
"""

from __future__ import annotations

import io
import json
import threading
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from .library import Library, Volume

MIME = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
    ".webp": "image/webp", ".gif": "image/gif",
}
THUMB_WIDTHS = (160, 240, 320, 480)


class ThumbCache:
    def __init__(self, max_items: int = 600):
        self._d: OrderedDict[tuple, bytes] = OrderedDict()
        self._lock = threading.Lock()
        self.max_items = max_items

    def get(self, key: tuple) -> bytes | None:
        with self._lock:
            v = self._d.get(key)
            if v is not None:
                self._d.move_to_end(key)
            return v

    def put(self, key: tuple, value: bytes) -> None:
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.max_items:
                self._d.popitem(last=False)


def make_thumb(data: bytes, width: int) -> bytes:
    with Image.open(io.BytesIO(data)) as im:
        im.draft("RGB", (width, width * 3))  # fast JPEG decode at reduced size
        im = im.convert("RGB")
        h = max(1, round(im.height * width / max(1, im.width)))
        im = im.resize((width, h), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        im.save(out, "JPEG", quality=82, optimize=True)
        return out.getvalue()


def to_browser_image(data: bytes, ext: str) -> tuple[bytes, str]:
    """Browsers cannot show TIFF/BMP: convert those to PNG."""
    if ext in MIME:
        return data, MIME[ext]
    with Image.open(io.BytesIO(data)) as im:
        out = io.BytesIO()
        im.convert("RGB" if im.mode not in ("L", "RGB") else im.mode).save(out, "PNG")
        return out.getvalue(), "image/png"


def _volume_json(vol: Volume) -> dict:
    return {
        "id": vol.id, "title": vol.title, "number": vol.number, "pages": len(vol.pages),
        "kind": vol.kind, "name": vol.path.name,
    }


class ViewerApp:
    def __init__(self, library: Library):
        self.library = library
        self.thumbs = ThumbCache()
        self.index_html = resources.files("mangaprep.viewer").joinpath("static/index.html").read_bytes()

    def library_json(self) -> dict:
        self.library.scan()
        return {
            "roots": [str(r) for r in self.library.roots],
            "warnings": self.library.warnings,
            "series": [
                {"id": s.id, "title": s.title, "volumes": [_volume_json(v) for v in s.volumes]}
                for s in self.library.series
            ],
        }

    def volume_json(self, vid: str) -> dict | None:
        vol = self.library.volumes.get(vid)
        if vol is None:
            self.library.scan()
            vol = self.library.volumes.get(vid)
            if vol is None:
                return None
        series = next(s for s in self.library.series if vol in s.volumes)
        i = series.volumes.index(vol)
        return {
            **_volume_json(vol),
            "series": {"id": series.id, "title": series.title},
            "sizes": self.library.page_sizes(vol),
            "prev": series.volumes[i - 1].id if i > 0 else None,
            "next": series.volumes[i + 1].id if i + 1 < len(series.volumes) else None,
            "volumes": [{"id": v.id, "title": v.title} for v in series.volumes],
        }


def make_handler(app: ViewerApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "mangaprep-view"

        def log_message(self, fmt: str, *args) -> None:  # quiet
            pass

        def _send(self, status: int, body: bytes, ctype: str, headers: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, obj: dict) -> None:
            self._send(200, json.dumps(obj).encode(), "application/json", {"Cache-Control": "no-store"})

        def _not_found(self) -> None:
            self._send(404, b"not found", "text/plain")

        def _page_ref(self, parts: list[str]) -> tuple[Volume, int] | None:
            if len(parts) != 3:
                return None
            vol = app.library.volumes.get(parts[1])
            if vol is None:
                app.library.scan()
                vol = app.library.volumes.get(parts[1])
            if vol is None or not parts[2].isdigit():
                return None
            n = int(parts[2])
            if not 0 <= n < len(vol.pages):
                return None
            return vol, n

        def do_HEAD(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            parts = [p for p in url.path.split("/") if p]
            try:
                if not parts or parts == ["index.html"]:
                    self._send(200, app.index_html, "text/html; charset=utf-8", {"Cache-Control": "no-cache"})
                elif parts == ["api", "library"]:
                    self._json(app.library_json())
                elif len(parts) == 3 and parts[:2] == ["api", "volume"]:
                    data = app.volume_json(parts[2])
                    self._json(data) if data else self._not_found()
                elif parts and parts[0] in ("page", "thumb"):
                    ref = self._page_ref(parts)
                    if ref is None:
                        return self._not_found()
                    vol, n = ref
                    q = parse_qs(url.query)
                    width = 0
                    if parts[0] == "thumb":
                        req = int(q.get("w", ["320"])[0]) if q.get("w", ["320"])[0].isdigit() else 320
                        width = min(THUMB_WIDTHS, key=lambda w: abs(w - req))
                    etag = f'"{vol.id}-{n}-{int(vol.mtime)}-{width}"'
                    cache = {"ETag": etag, "Cache-Control": "no-cache"}
                    if self.headers.get("If-None-Match") == etag:
                        self.send_response(HTTPStatus.NOT_MODIFIED)
                        for k, v in cache.items():
                            self.send_header(k, v)
                        self.end_headers()
                        return
                    if width:
                        key = (vol.id, n, vol.mtime, width)
                        body = app.thumbs.get(key)
                        if body is None:
                            data, _ = app.library.page_bytes(vol, n)
                            body = make_thumb(data, width)
                            app.thumbs.put(key, body)
                        self._send(200, body, "image/jpeg", cache)
                    else:
                        data, ext = app.library.page_bytes(vol, n)
                        body, ctype = to_browser_image(data, ext)
                        self._send(200, body, ctype, cache)
                else:
                    self._not_found()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:  # keep serving other requests
                try:
                    self._send(500, f"error: {exc}".encode(), "text/plain")
                except Exception:
                    pass

    return Handler


def serve(roots: list[Path], host: str = "127.0.0.1", port: int = 8190) -> ThreadingHTTPServer:
    """Create (not start) the server; port 0 picks a free port."""
    library = Library(roots)
    library.scan()
    app = ViewerApp(library)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    httpd.app = app  # type: ignore[attr-defined]
    return httpd
