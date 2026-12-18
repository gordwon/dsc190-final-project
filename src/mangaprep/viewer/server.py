"""A small local HTTP server for the manga viewer (standard library only).

Routes:
  GET /                         the single-page reader app
  GET /api/library              series, volumes and page counts (rescans)
  GET /api/volume/<vid>         one volume with page sizes and neighbours
  GET /page/<vid>/<n>           page image (n starts at 0), the original file
  GET /page/<vid>/<n>?full=1    the original file, with text-only PDF pages rendered extra sharp
                                (the reader's "quality: full", for zooming in)
  GET /page/<vid>/<n>?w=1200    the page as a JPEG at most that wide (for the screen), cached
                                and read ahead; with &v=<version> the browser may keep it
  GET /thumb/<vid>/<n>?w=320    JPEG thumbnail, cached in memory

Pages are looked up by volume id and index only, never by path, so nothing
outside the scanned library can be served. Binds to 127.0.0.1 by default.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image, ImageOps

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
        im = ImageOps.exif_transpose(im).convert("RGB")  # turned as its EXIF says, like the page
        h = max(1, round(im.height * width / max(1, im.width)))
        im = im.resize((width, h), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        im.save(out, "JPEG", quality=82, optimize=True)
        return out.getvalue()


DISPLAY_STEP = 128        # display widths are rounded up to a multiple of this, so few sizes get made
DISPLAY_MAX = 4096
DISPLAY_QUALITY = 90
READ_AHEAD = 6            # after a page is asked for, make the next few (and the one before) too
WORKERS = max(2, min(6, (os.cpu_count() or 2) // 2))  # threads making read-ahead pages (Pillow
                                                        # works outside the GIL, so they run in parallel)
CACHE_BYTES = 384 << 20   # display images kept in memory...
DISK_BYTES = 1 << 30      # ...and on disk, so they survive a restart
DISPLAY_FORMAT = 1        # bump when make_display changes, so old cached files are not used


def default_cache_dir() -> Path:
    """Where display pages are kept between runs: $XDG_CACHE_HOME (or ~/.cache)/mangaprep/pages."""
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "mangaprep" / "pages"


class DiskCache:
    """Display pages as files, bounded by total size: the oldest-used files go first."""
    def __init__(self, folder: Path, max_bytes: int):
        self.folder, self.max_bytes = folder, max_bytes
        self._written = 0
        self._lock = threading.Lock()
        self._pruning = threading.Lock()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.folder = None
        threading.Thread(target=self.prune, daemon=True).start()

    def _path(self, key: tuple) -> Path:
        return self.folder / (hashlib.sha1(repr((DISPLAY_FORMAT, *key)).encode()).hexdigest() + ".jpg")

    def get(self, key: tuple) -> bytes | None:
        if self.folder is None:
            return None
        p = self._path(key)
        try:
            data = p.read_bytes()
            os.utime(p)  # recently used: pruned last
            return data
        except OSError:
            return None

    def put(self, key: tuple, data: bytes) -> None:
        if self.folder is None:
            return
        p = self._path(key)
        tmp = p.with_name(f"{p.stem}.{os.getpid()}-{threading.get_ident()}.tmp")  # two viewers may share the folder
        try:
            tmp.write_bytes(data)
            os.replace(tmp, p)  # never a half-written page
        except OSError:
            tmp.unlink(missing_ok=True)
            return
        with self._lock:
            self._written += len(data)
            due = self._written > self.max_bytes // 10
            if due:
                self._written = 0
        if due:
            threading.Thread(target=self.prune, daemon=True).start()

    def prune(self) -> None:
        if self.folder is None or not self._pruning.acquire(blocking=False):
            return  # one prune at a time
        try:
            self._prune()
        finally:
            self._pruning.release()

    def _prune(self) -> None:
        files = []
        try:
            entries = list(os.scandir(self.folder))
        except OSError:
            return
        for e in entries:
            try:
                st = e.stat()
            except OSError:  # renamed or removed meanwhile
                continue
            files.append((st.st_mtime, st.st_size, e.path))
        total = sum(size for _m, size, _p in files)
        for _m, size, path in sorted(files):
            if total <= self.max_bytes * 0.8:
                break
            try:
                os.unlink(path)
                total -= size
            except OSError:
                pass


class ByteCache:
    """LRU cache of bytes, bounded by total size."""
    def __init__(self, max_bytes: int):
        self._d: OrderedDict[tuple, bytes] = OrderedDict()
        self._lock = threading.Lock()
        self.max_bytes, self.size = max_bytes, 0

    def get(self, key: tuple) -> bytes | None:
        with self._lock:
            v = self._d.get(key)
            if v is not None:
                self._d.move_to_end(key)
            return v

    def put(self, key: tuple, value: bytes) -> None:
        with self._lock:
            old = self._d.pop(key, None)
            self.size += len(value) - (len(old) if old else 0)
            self._d[key] = value
            while self.size > self.max_bytes and len(self._d) > 1:
                self.size -= len(self._d.popitem(last=False)[1])


def display_width(req: str | None) -> int:
    """The width to make a display image at: the asked-for width rounded up to DISPLAY_STEP."""
    w = int(req) if req and req.isascii() and req.isdigit() and len(req) <= 5 else 0
    return min(DISPLAY_MAX, -(-max(w, 1) // DISPLAY_STEP) * DISPLAY_STEP) if w else 0


def make_display(im: Image.Image, width: int) -> bytes:
    """A page scaled down to `width` (never up) as a high-quality JPEG: on screen it looks the
    same as the original, at a fraction of the bytes to send and pixels to decode."""
    if im.mode not in ("L", "RGB"):
        im = im.convert("L" if im.mode in ("1", "LA") else "RGB")
    if im.width > width:
        h = max(1, round(im.height * width / im.width))
        im = im.resize((width, h), Image.Resampling.LANCZOS, reducing_gap=3.0)
    out = io.BytesIO()
    im.save(out, "JPEG", quality=DISPLAY_QUALITY, subsampling=0 if im.mode == "RGB" else -1)
    return out.getvalue()


class DisplayPages:
    """Display images: cached, made once even when asked for twice at the same time, and read
    ahead so the next page is usually ready before it is asked for."""
    def __init__(self, library: Library, cache_dir: Path | None = None):
        self.library = library
        self.cache = ByteCache(CACHE_BYTES)
        self.disk = DiskCache(cache_dir, DISK_BYTES) if cache_dir else None
        self._pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="pages")
        self._jobs: dict[tuple, Future] = {}
        self._lock = threading.Lock()

    def _make(self, vol: Volume, n: int, width: int) -> bytes:
        key = (vol.id, vol.mtime, n, width)
        body = self.cache.get(key)
        if body is None:
            # on disk, the key names the file itself, so a moved or replaced file is never confused
            disk_key = (str(vol.path), vol.mtime, n, width)
            body = self.disk.get(disk_key) if self.disk else None
            if body is None:
                body = make_display(self.library.page_image(vol, n, width), width)
                if self.disk:
                    self.disk.put(disk_key, body)
            self.cache.put(key, body)
        return body

    def _job(self, vol: Volume, n: int, width: int) -> Future:
        key = (vol.id, vol.mtime, n, width)
        with self._lock:
            job = self._jobs.get(key)
            if job is not None:
                return job
            job = self._pool.submit(self._make, vol, n, width)
            self._jobs[key] = job
        # outside the lock: a job that has already finished runs this callback right here
        job.add_done_callback(lambda f: self._forget(key, f))
        return job

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)

    def _forget(self, key: tuple, job: Future) -> None:
        with self._lock:
            if self._jobs.get(key) is job:
                del self._jobs[key]


    def get(self, vol: Volume, n: int, width: int) -> bytes:
        window = {m for m in [*range(n + 1, n + 1 + READ_AHEAD), n - 1] if 0 <= m < len(vol.pages)}
        # read-ahead still queued for pages the reader has moved away from is dropped (it never
        # started, so nothing is lost), so a fast scroll through a long book doesn't pile up work
        near = range(n - READ_AHEAD, n + 2 * READ_AHEAD + 1)  # generous: nearby requests overlap
        with self._lock:
            stale = [job for (vid, _mt, m, w), job in self._jobs.items()
                     if not (vid == vol.id and w == width and m in near)]
            job = self._jobs.get((vol.id, vol.mtime, n, width))
        for old in stale:
            if old is not job:
                old.cancel()
        body = self.cache.get((vol.id, vol.mtime, n, width))
        if body is None:
            # a page someone is waiting for is made right here, not queued behind read-ahead;
            # only one already being made is waited for
            if job is not None and job.cancel():
                job = None
            try:
                body = job.result() if job is not None else self._make(vol, n, width)
            except Exception:
                if job is None:
                    raise
                body = self._make(vol, n, width)  # the read-ahead failed: try once more, here
        for m in sorted(window):
            if self.cache.get((vol.id, vol.mtime, m, width)) is None:
                self._job(vol, m, width)
        return body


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
        "kind": vol.kind, "name": vol.path.name, "v": int(vol.mtime),
    }


class ViewerApp:
    def __init__(self, library: Library, cache_dir: Path | None = None):
        self.library = library
        self.thumbs = ThumbCache()
        self.display = DisplayPages(library, cache_dir)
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
            if vol is None or not (parts[2].isascii() and parts[2].isdigit() and len(parts[2]) <= 9):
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
                        req = display_width(q.get("w", ["320"])[0]) or 320
                        width = min(THUMB_WIDTHS, key=lambda w: abs(w - req))
                    else:
                        width = display_width(q.get("w", [None])[0])  # 0: the original file
                    full = not width and parts[0] == "page" and q.get("full", [""])[0] == "1"
                    etag = f'"{vol.id}-{n}-{int(vol.mtime)}-{width}{"-full" if full else ""}-{DISPLAY_FORMAT}"'
                    # a URL that names the file's version never changes, so the browser may keep it
                    versioned = q.get("v", [None])[0] == str(int(vol.mtime))
                    cache = {"ETag": etag,
                             "Cache-Control": "private, max-age=31536000, immutable" if versioned else "no-cache"}
                    if self.headers.get("If-None-Match") == etag:
                        self.send_response(HTTPStatus.NOT_MODIFIED)
                        for k, v in cache.items():
                            self.send_header(k, v)
                        self.end_headers()
                        return
                    if parts[0] == "page" and width:
                        self._send(200, app.display.get(vol, n, width), "image/jpeg", cache)
                    elif width:
                        key = (vol.id, n, vol.mtime, width)
                        body = app.thumbs.get(key)
                        if body is None:
                            data, _ = app.library.page_bytes(vol, n)
                            body = make_thumb(data, width)
                            app.thumbs.put(key, body)
                        self._send(200, body, "image/jpeg", cache)
                    else:
                        data, ext = app.library.page_bytes(vol, n, full=full)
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


def serve(roots: list[Path], host: str = "127.0.0.1", port: int = 8190,
          cache_dir: Path | None = None) -> ThreadingHTTPServer:
    """Create (not start) the server; port 0 picks a free port. With cache_dir, display pages
    are also kept there between runs."""
    library = Library(roots)
    library.scan()
    app = ViewerApp(library, cache_dir)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    httpd.app = app  # type: ignore[attr-defined]
    close = httpd.server_close

    def server_close() -> None:  # also stop the read-ahead workers
        close()
        app.display.close()

    httpd.server_close = server_close  # type: ignore[method-assign]
    return httpd
