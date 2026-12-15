"""Library scanning for the viewer: find volumes and group them into series.

A volume is a folder that directly contains page images, a .cbz/.zip, or a
.pdf (with PyMuPDF installed). Volumes are grouped into series by name:
``be-free-v01`` and ``be-free-v02.cbz`` both belong to "Be Free", and a bare
``v01`` or ``03`` takes its series name from the parent folder. mangaprep's
own ``debug/`` folders are skipped.

Everything is read-only. Pages are addressed by volume id and page index, so
the server never maps a URL to a filesystem path.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from natsort import natsorted
from PIL import Image

from ..io_handler import IMAGE_EXTS

ARCHIVE_EXTS = {".cbz", ".zip"}
PDF_EXTS = {".pdf"}
SKIP_DIRS = {"debug", "__MACOSX", "node_modules"}
MAX_DEPTH = 6

_VOL_RE = re.compile(r"(?i)(?:^|[\s._\-\[(])(?:v|vol|volume|tome|t)[\s._\-]*(\d+(?:\.\d+)?)")
_CH_RE = re.compile(r"(?i)(?:^|[\s._\-\[(])(?:c|ch|chap|chapter)[\s._\-]*(\d+(?:\.\d+)?)")
_NUM_ONLY_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*$")


def _pdf_module():
    try:
        import pymupdf  # type: ignore

        return pymupdf
    except ImportError:
        try:
            import fitz  # type: ignore

            return fitz
        except ImportError:
            return None


def _id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def parse_name(stem: str, parent: str) -> tuple[str, float | None, str]:
    """Split a volume name into (series key, number, volume label)."""
    for regex, label in ((_VOL_RE, "Volume"), (_CH_RE, "Chapter")):
        m = regex.search(stem)
        if m:
            num_s = m.group(1)
            series = stem[: m.start()].strip(" ._-[(")
            num = float(num_s)
            shown = num_s.lstrip("0") or "0"
            return (series or parent), num, f"{label} {shown}"
    m = _NUM_ONLY_RE.match(stem)
    if m:
        num_s = m.group(1)
        return parent, float(num_s), f"Volume {num_s.lstrip('0') or '0'}"
    return stem, None, stem


def pretty_title(key: str) -> str:
    """'be-free' -> 'Be Free'; names with capitals or spaces are kept."""
    if any(c.isupper() for c in key) or " " in key:
        return key
    return re.sub(r"[_\-.]+", " ", key).strip().title() or key


@dataclass
class Volume:
    id: str
    path: Path
    kind: str  # dir | zip | pdf
    title: str
    number: float | None
    series_key: str
    pages: list[str]  # file names, zip members, or pdf page indices
    mtime: float
    sizes: list[tuple[int, int]] | None = None


@dataclass
class Series:
    id: str
    title: str
    volumes: list[Volume] = field(default_factory=list)


class Library:
    """Scans one or more roots; rescans are cheap thanks to an mtime cache."""

    def __init__(self, roots: list[Path]):
        self.roots = [Path(r).expanduser().resolve() for r in roots]
        self._cache: dict[Path, Volume] = {}
        self._lock = threading.RLock()
        self._pdf_lock = threading.Lock()
        self.series: list[Series] = []
        self.volumes: dict[str, Volume] = {}
        self.warnings: list[str] = []

    # -- scanning ---------------------------------------------------------

    def scan(self) -> None:
        with self._lock:
            found: list[Volume] = []
            warnings: list[str] = []
            for root in self.roots:
                if not root.exists():
                    warnings.append(f"Not found: {root}")
                    continue
                if root.is_file():
                    vol = self._volume_for(root, root.parent.name, warnings)
                    if vol:
                        found.append(vol)
                    continue
                self._walk(root, 0, found, warnings)
            self._group(found)
            self.warnings = warnings

    def _walk(self, folder: Path, depth: int, found: list[Volume], warnings: list[str]) -> None:
        try:
            entries = list(os.scandir(folder))
        except OSError as exc:
            warnings.append(f"Cannot read {folder}: {exc.strerror}")
            return
        has_images = False
        for e in entries:
            if e.name.startswith("."):
                continue
            p = Path(e.path)
            if e.is_file():
                ext = p.suffix.lower()
                if ext in IMAGE_EXTS:
                    has_images = True
                elif ext in ARCHIVE_EXTS or ext in PDF_EXTS:
                    vol = self._volume_for(p, folder.name, warnings)
                    if vol:
                        found.append(vol)
            elif e.is_dir(follow_symlinks=False) and depth < MAX_DEPTH and e.name not in SKIP_DIRS:
                self._walk(p, depth + 1, found, warnings)
        if has_images:
            vol = self._volume_for(folder, folder.parent.name, warnings)
            if vol:
                found.append(vol)

    def _volume_for(self, path: Path, parent: str, warnings: list[str]) -> Volume | None:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        cached = self._cache.get(path)
        if cached and cached.mtime == mtime:
            return cached
        ext = path.suffix.lower()
        try:
            if path.is_dir():
                kind = "dir"
                pages = natsorted(
                    [e.name for e in os.scandir(path) if e.is_file() and not e.name.startswith(".")
                     and Path(e.name).suffix.lower() in IMAGE_EXTS],
                    key=str.lower,
                )
                stem = path.name
            elif ext in ARCHIVE_EXTS:
                kind = "zip"
                with zipfile.ZipFile(path) as zf:
                    pages = natsorted(
                        [n for n in zf.namelist() if not n.endswith("/") and "__MACOSX" not in n
                         and not Path(n).name.startswith(".") and Path(n).suffix.lower() in IMAGE_EXTS],
                        key=str.lower,
                    )
                stem = path.stem
            elif ext in PDF_EXTS:
                mod = _pdf_module()
                if mod is None:
                    warnings.append(f"Skipped {path.name}: PDF needs PyMuPDF (uv add 'mangaprep[pdf]')")
                    return None
                kind = "pdf"
                with self._pdf_lock:
                    doc = mod.open(path)
                    try:
                        pages = [str(i) for i, pg in enumerate(doc) if pg.get_images()]
                    finally:
                        doc.close()
                stem = path.stem
            else:
                return None
        except (OSError, zipfile.BadZipFile, RuntimeError, ValueError) as exc:
            warnings.append(f"Cannot open {path.name}: {exc}")
            return None
        if not pages:
            return None
        key, number, label = parse_name(stem, parent)
        vol = Volume(
            id=_id(str(path)), path=path, kind=kind, title=label, number=number,
            series_key=key, pages=pages, mtime=mtime,
        )
        self._cache[path] = vol
        return vol

    def _group(self, found: list[Volume]) -> None:
        by_key: dict[str, Series] = {}
        for v in found:
            norm = re.sub(r"[\s_\-.]+", " ", v.series_key).strip().lower()
            s = by_key.get(norm)
            if s is None:
                s = by_key[norm] = Series(id=_id(norm), title=pretty_title(v.series_key))
            s.volumes.append(v)
        for s in by_key.values():
            s.volumes = natsorted(
                s.volumes,
                key=lambda v: (v.number is None, v.number if v.number is not None else 0, v.path.name.lower()),
            )
            # A lone unnumbered volume reads better under its own name.
            if len(s.volumes) == 1 and s.volumes[0].number is None:
                s.volumes[0].title = s.title
        self.series = natsorted(by_key.values(), key=lambda s: s.title.lower())
        self.volumes = {v.id: v for s in self.series for v in s.volumes}

    # -- pages --------------------------------------------------------------

    def page_bytes(self, vol: Volume, index: int) -> tuple[bytes, str]:
        """Raw bytes and file extension of one page."""
        name = vol.pages[index]
        if vol.kind == "dir":
            p = vol.path / name
            return p.read_bytes(), p.suffix.lower()
        if vol.kind == "zip":
            with zipfile.ZipFile(vol.path) as zf:
                return zf.read(name), Path(name).suffix.lower()
        mod = _pdf_module()
        with self._pdf_lock:
            doc = mod.open(vol.path)
            try:
                page = doc[int(name)]
                xref = max(page.get_images(full=True), key=lambda im: im[2] * im[3])[0]
                raw = doc.extract_image(xref)
                if raw.get("ext") in ("jpeg", "jpg", "png") and not raw.get("smask"):
                    ext = ".jpg" if raw["ext"] in ("jpeg", "jpg") else ".png"
                    return raw["image"], ext
                pix = mod.Pixmap(doc, xref)
                if pix.n - pix.alpha > 3:
                    pix = mod.Pixmap(mod.csRGB, pix)
                return pix.tobytes("png"), ".png"
            finally:
                doc.close()

    def page_sizes(self, vol: Volume) -> list[tuple[int, int]]:
        """(width, height) per page, read from image headers and cached."""
        with self._lock:
            if vol.sizes is not None and len(vol.sizes) == len(vol.pages):
                return vol.sizes
        sizes: list[tuple[int, int]] = []
        if vol.kind == "pdf":
            mod = _pdf_module()
            with self._pdf_lock:
                doc = mod.open(vol.path)
                try:
                    for name in vol.pages:
                        ims = doc[int(name)].get_images(full=True)
                        best = max(ims, key=lambda im: im[2] * im[3])
                        sizes.append((int(best[2]), int(best[3])))
                finally:
                    doc.close()
        else:
            zf = zipfile.ZipFile(vol.path) if vol.kind == "zip" else None
            try:
                for name in vol.pages:
                    try:
                        if zf is not None:
                            with zf.open(name) as fh, Image.open(fh) as im:  # header only
                                sizes.append(im.size)
                        else:
                            with Image.open(vol.path / name) as im:
                                sizes.append(im.size)
                    except Exception:
                        sizes.append((0, 0))
            finally:
                if zf is not None:
                    zf.close()
        with self._lock:
            vol.sizes = sizes
        return sizes
