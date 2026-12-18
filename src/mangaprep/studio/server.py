"""The studio's local HTTP server (standard library only).

Only answers requests addressed to this computer (the Host header must be localhost or
127.0.0.1), and every change needs the token written into the page, so another website open in
the same browser can't drive the studio or spend Claude credit.
"""

from __future__ import annotations

import json
import secrets
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from ..io_handler import InputError
from ..viewer.server import ThumbCache, make_thumb, to_browser_image
from . import assistant as A
from . import settings as S
from .jobs import Jobs
from .workspace import Volume, Workspace, clean_volume_name

THUMB_WIDTHS = (160, 240, 320, 480, 800, 1600)
MAX_UPLOAD = 4 << 30  # 4 GB per file
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}


class StudioApp:
    def __init__(self, ws: Workspace, keys: A.KeyStore | None = None):
        self.ws = ws
        self.keys = keys or A.KeyStore()
        self.jobs = Jobs(ws)
        self.thumbs = ThumbCache(800)
        self.token = secrets.token_urlsafe(24)
        self.viewer = None  # (httpd, url) once started
        self._ask_lock = threading.Lock()
        html = resources.files("mangaprep.studio").joinpath("static/index.html").read_text("utf-8")
        self.index_html = html.replace("__STUDIO_TOKEN__", self.token).encode()

    # --- views -------------------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        return {
            "workspace": str(self.ws.root), "library": str(self.ws.library),
            "volumes": [v.summary() for v in self.ws.volumes()],
            "claude": self.keys.status(),
            "viewer": self.viewer[1] if self.viewer else None,
            "jobs": [j.json() for j in self.jobs.active()],
        }

    def volume(self, vol: Volume) -> dict[str, Any]:
        meta = vol.load()
        return {
            "id": vol.id, "name": meta["name"], "settings": meta["settings"], "chat": meta["chat"],
            "outputs": meta["outputs"], "preview": meta.get("preview"),
            "scans": [p.name for p in vol.scans()], "jackets": [p.name for p in vol.jackets()],
            "schema": S.SETTINGS, "groups": S.GROUPS, "library": str(self.ws.library),
            "jobs": [j.json() for j in self.jobs.active() if j.vol.id == vol.id],
        }

    def viewer_link(self, vol: Volume) -> str | None:
        if not self.viewer:
            return None
        httpd, url = self.viewer
        lib = httpd.app.library
        lib.scan()
        names = set(vol.load()["outputs"])
        for v in lib.volumes.values():
            if v.path.name in names:
                return f"{url}#/vol/{v.id}"
        return url

    # --- claude ------------------------------------------------------------------------------
    def ask(self, vol: Volume, body: dict[str, Any]) -> dict[str, Any]:
        message = str(body.get("message", "")).strip()[:4000]
        if not message:
            raise InputError("type a message first")
        meta = vol.load()
        scans = vol.scans()
        look = bool(body.get("look", True))
        at = body.get("at")
        at = int(at) if isinstance(at, (int, float)) or (isinstance(at, str) and at.isdigit()) else None
        shown = [(i, scans[i]) for i in A.pick_scans(scans, at)] if look else []
        preview_files = []
        prev = meta.get("preview") or {}
        if look and body.get("with_preview", True):
            for name in prev.get("pages", [])[:A.MAX_PREVIEW_IMAGES]:
                p = vol.file("preview", name)
                if p:
                    preview_files.append(p)
        state = {
            "volume": meta["name"], "scans": len(scans), "scan_files": [p.name for p in scans[:5]],
            "jackets": [p.name for p in vol.jackets()], "settings": meta["settings"],
            "last_preview": {"scans": prev.get("scans"), "analysis": prev.get("analysis"),
                             "joins": prev.get("joins")} if prev else None,
        }
        with self._ask_lock:
            out = A.ask(message, meta["chat"], state, shown, preview_files, self.keys.get())
        new, errors = S.merge(meta["settings"], out["changes"])
        changed = {k: new[k] for k in out["changes"] if k in new and new[k] != meta["settings"].get(k)}
        note = ""
        if changed:
            note = "\n(changed: " + ", ".join(f"{k} = {_show(v)}" for k, v in changed.items()) + ")"
        chat = meta["chat"] + [
            {"role": "user", "text": message},
            {"role": "assistant", "text": out["reply"] + note, "changed": changed, "action": out["action"]},
        ]
        vol.update(settings=new, chat=chat[-60:])
        return {"reply": out["reply"], "changed": changed, "errors": errors, "action": out["action"],
                "settings": new, "chat": chat[-60:], "usage": out["usage"]}


def _show(v: Any) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, list):
        return ", ".join(v) or "none"
    return "auto" if v is None else str(v)


def make_handler(app: StudioApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "mangaprep-studio"

        def log_message(self, fmt: str, *args) -> None:  # quiet
            pass

        def _send(self, status: int, body: bytes, ctype: str, headers: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, obj: Any, status: int = 200) -> None:
            self._send(status, json.dumps(obj).encode(), "application/json")

        def _error(self, status: int, msg: str) -> None:
            self._json({"error": msg}, status)

        def _local(self) -> bool:
            host = (self.headers.get("Host") or "").lower()
            name = host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"
            return name in LOCAL_HOSTS

        def _body_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1 << 20:
                raise InputError("request too large")
            raw = self.rfile.read(n) if n else b"{}"
            try:
                data = json.loads(raw or b"{}")
            except ValueError as exc:
                raise InputError("bad request") from exc
            return data if isinstance(data, dict) else {}

        def _vol(self, vid: str) -> Volume | None:
            return app.ws.get(vid)

        def do_HEAD(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            if not self._local():
                return self._error(403, "the studio only answers this computer")
            url = urlsplit(self.path)
            parts = [unquote(p) for p in url.path.split("/") if p]
            q = parse_qs(url.query)
            try:
                if not parts or parts == ["index.html"]:
                    self._send(200, app.index_html, "text/html; charset=utf-8")
                elif parts == ["api", "state"]:
                    self._json(app.state())
                elif len(parts) == 3 and parts[:2] == ["api", "vol"]:
                    vol = self._vol(parts[2])
                    self._json(app.volume(vol)) if vol else self._error(404, "no such volume")
                elif len(parts) == 4 and parts[:2] == ["api", "vol"] and parts[3] == "viewer":
                    vol = self._vol(parts[2])
                    self._json({"url": app.viewer_link(vol) if vol else None})
                elif len(parts) == 3 and parts[:2] == ["api", "job"] and parts[2].isdigit():
                    job = app.jobs.get(int(parts[2]))
                    self._json(job.json()) if job else self._error(404, "no such job")
                elif len(parts) == 4 and parts[0] == "img":
                    vol = self._vol(parts[1])
                    path = vol.file(parts[2], parts[3]) if vol else None
                    if path is None:
                        return self._error(404, "not found")
                    w = q.get("w", [""])[0]
                    if w.isdigit():
                        width = min(THUMB_WIDTHS, key=lambda t: abs(t - int(w)))
                        key = (str(path), path.stat().st_mtime, width)
                        body = app.thumbs.get(key)
                        if body is None:
                            body = make_thumb(path.read_bytes(), width)
                            app.thumbs.put(key, body)
                        self._send(200, body, "image/jpeg")
                    else:
                        body, ctype = to_browser_image(path.read_bytes(), path.suffix.lower())
                        self._send(200, body, ctype)
                else:
                    self._error(404, "not found")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                try:
                    self._error(500, f"{type(exc).__name__}: {exc}")
                except Exception:
                    pass

        def do_POST(self) -> None:
            if not self._local():
                return self._error(403, "the studio only answers this computer")
            if not secrets.compare_digest(self.headers.get("X-Studio-Token", ""), app.token):
                return self._error(403, "reload the page")
            url = urlsplit(self.path)
            parts = [unquote(p) for p in url.path.split("/") if p]
            q = parse_qs(url.query)
            try:
                self._post(parts, q)
            except InputError as exc:
                self._error(400, str(exc))
            except A.AssistantError as exc:
                self._error(502, str(exc))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                try:
                    self._error(500, f"{type(exc).__name__}: {exc}")
                except Exception:
                    pass

        def _post(self, parts: list[str], q: dict[str, list[str]]) -> None:
            if parts == ["api", "volumes"]:
                body = self._body_json()
                vol = app.ws.create(str(body.get("name", "")))
                return self._json(app.volume(vol))
            if parts == ["api", "claude", "key"]:
                body = self._body_json()
                app.keys.set(str(body.get("key") or "").strip() or None)
                return self._json(app.keys.status())
            if len(parts) != 4 or parts[:2] != ["api", "vol"]:
                return self._error(404, "not found")
            vol = self._vol(parts[2])
            if vol is None:
                return self._error(404, "no such volume")
            action = parts[3]
            if action == "upload":
                kind = q.get("kind", ["scans"])[0]
                name = q.get("name", [""])[0]
                if kind not in ("scans", "jackets") or not name:
                    raise InputError("bad upload")
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_UPLOAD:
                    raise InputError("file too large")
                with tempfile.TemporaryDirectory(prefix="mangaprep_upload_", dir=app.ws.tmp_dir()) as td:
                    tmp = Path(td) / "upload"
                    left = n
                    with open(tmp, "wb") as f:
                        while left > 0:
                            chunk = self.rfile.read(min(left, 1 << 20))
                            if not chunk:
                                raise InputError("upload cut off")
                            f.write(chunk)
                            left -= len(chunk)
                    added = vol.add_file(kind, name, tmp)
                return self._json({"added": added})
            body = self._body_json()
            if action == "settings":
                meta = vol.load()
                new, errors = S.merge(meta["settings"], body.get("changes") or {})
                vol.update(settings=new)
                return self._json({"settings": new, "errors": errors})
            if action == "reset":
                vol.update(settings=S.defaults())
                return self._json({"settings": S.defaults()})
            if action == "rename":
                name = clean_volume_name(str(body.get("name", "")))
                if not name:
                    raise InputError("give the volume a name")
                vol.update(name=name)
                return self._json({"name": name})
            if action == "delete":
                app.ws.delete(vol)
                return self._json({"ok": True})
            if action == "import":
                kind = body.get("kind", "scans")
                if kind not in ("scans", "jackets"):
                    raise InputError("bad kind")
                return self._json({"added": vol.import_path(kind, str(body.get("path", "")))})
            if action == "remove":
                kind = body.get("kind", "scans")
                if kind not in ("scans", "jackets"):
                    raise InputError("bad kind")
                names = body.get("names")
                vol.remove(kind, [str(n) for n in names] if isinstance(names, list) else None)
                return self._json({"ok": True})
            if action == "jackets":
                order = [str(n) for n in body.get("order") or []]
                vol.update(jackets=order)
                return self._json({"jackets": [p.name for p in vol.jackets()]})
            if action == "preview":
                at = body.get("at", 0)
                job = app.jobs.submit("preview", vol, {"at": int(at) if str(at).isdigit() else 0})
                return self._json(job.json())
            if action == "run":
                job = app.jobs.submit("run", vol, {})
                return self._json(job.json())
            if action == "ask":
                return self._json(app.ask(vol, body))
            if action == "clearchat":
                vol.update(chat=[])
                return self._json({"ok": True})
            return self._error(404, "not found")

    return Handler


def serve(workspace: Path, host: str = "127.0.0.1", port: int = 8191,
          keys: A.KeyStore | None = None) -> ThreadingHTTPServer:
    """Create (not start) the studio server; port 0 picks a free one."""
    app = StudioApp(Workspace(workspace), keys)
    shutil.rmtree(app.ws.root / ".tmp", ignore_errors=True)  # leftovers from a run that was killed
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    httpd.app = app  # type: ignore[attr-defined]
    return httpd
