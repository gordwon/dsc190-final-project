"""Library scanning for the viewer: find volumes and group them into series.

A volume is a folder that directly contains page images, a .cbz/.zip, or a
.pdf (with PyMuPDF installed). Every PDF page is shown: a page that is one
full-page picture (a scan) is served as that picture, untouched; any other
page (text, or a picture with margins) is rendered as it looks. Volumes are grouped into series by name:
``be-free-v01`` and ``be-free-v02.cbz`` both belong to "Be Free", and a bare
``v01`` or ``03`` takes its series name from the parent folder. mangaprep's
own ``debug/`` folders are skipped.

Everything is read-only. Pages are addressed by volume id and page index, so
the server never maps a URL to a filesystem path.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import struct
import threading
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from natsort import natsorted
from PIL import Image, ImageOps

from ..io_handler import IMAGE_EXTS, PDF_INSTALL

ARCHIVE_EXTS = {".cbz", ".zip"}
PDF_EXTS = {".pdf"}
SKIP_DIRS = {"debug", "__MACOSX", "node_modules"}
MAX_DEPTH = 6
RENDER_DPI = 150         # rendered PDF pages: at most this sharp...
RENDER_MAX_SIDE = 2000   # ...and at most this many pixels on the long side
FULL_RENDER_DPI = 300    # rendered PDF pages in full quality (for zooming in): this sharp...
FULL_RENDER_MAX_SIDE = 6000  # ...up to this many pixels on the long side

_VOL_RE = re.compile(r"(?i)(?:^|[\s._\-\[(])(?:v|vol|volume|tome|t|ln)[\s._\-]*(\d+(?:\.\d+)?)")  # ln: light novel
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


def _pdf_plan(page) -> tuple[str, int, int, int]:
    """How to show one PDF page, with its pixel size.

    ("image", xref, w, h): the page is a single picture filling the page with no
    text (a scan), so the embedded image is served as it is.
    ("render", 0, w, h): anything else is rendered at that size.
    The test avoids image bounding boxes, which are slow on large scans: one
    image whose shape matches the page's is taken to fill it.
    """
    pw, ph = page.rect.width, page.rect.height
    images = page.get_images(full=True)
    if len(images) == 1 and pw > 0 and ph > 0:
        xref, w, h = images[0][0], images[0][2], images[0][3]
        if w and h and abs((w / h) / (pw / ph) - 1) < 0.03 and not page.get_text("text").strip():
            return "image", xref, int(w), int(h)
    zoom = min(RENDER_DPI / 72, RENDER_MAX_SIDE / max(pw, ph, 1))
    box = (page.rect * _pdf_module().Matrix(zoom, zoom)).irect  # the size get_pixmap will give
    return "render", 0, max(1, box.width), max(1, box.height)


def _decode(data: bytes, width: int, exif: bool = False) -> Image.Image:
    """Decode image bytes; a JPEG is decoded at the smallest 1/2, 1/4 or 1/8 scale that is
    still at least `width` wide, which is several times faster than a full decode. With exif,
    the picture is turned the way its EXIF orientation says (as a browser shows an image file;
    PDFs ignore it)."""
    im = Image.open(io.BytesIO(data))
    if im.format == "JPEG":
        turned = exif and _orientation(im) in (5, 6, 7, 8)  # then width is the height
        im.draft(im.mode if im.mode in ("L", "RGB") else "RGB", (1, width) if turned else (width, 1))
    im.load()
    return ImageOps.exif_transpose(im) if exif and _orientation(im) not in (0, 1) else im


def _orientation(im: Image.Image) -> int:
    try:
        return int(im.getexif().get(0x0112, 1))
    except Exception:
        return 1


def _stored_image(doc, xref: int) -> tuple[str, bytes, str, tuple[int, int]] | None:
    """A PDF image's stored bytes, in a form that decodes without PyMuPDF (so outside its lock):
    ("encoded", JPEG or PNG file bytes, mode, size) or ("pixels", zlib data, mode, size).
    Scans are usually a JPEG, or Flate with PNG predictors, which is exactly a PNG's image data.
    None for anything else (masks, other filters, colour spaces, bit depths): use a Pixmap."""
    def key(k: str) -> tuple[str, str]:
        return doc.xref_get_key(xref, k)

    if any(key(k)[0] != "null" for k in ("SMask", "Mask", "Decode")) or key("ImageMask")[1] == "true":
        return None
    filt, cs = key("Filter"), key("ColorSpace")
    if filt[0] != "name" or cs not in (("name", "/DeviceGray"), ("name", "/DeviceRGB")):
        return None
    colors, mode = (1, "L") if cs[1] == "/DeviceGray" else (3, "RGB")
    try:
        w, h = int(key("Width")[1]), int(key("Height")[1])
    except ValueError:
        return None
    if filt[1] == "/DCTDecode":
        return "encoded", doc.xref_stream_raw(xref), mode, (w, h)
    if filt[1] != "/FlateDecode" or key("BitsPerComponent")[1] != "8":
        return None
    dp = key("DecodeParms")
    if dp[0] not in ("null", "dict"):
        return None  # given by reference (or as an array): can't be read reliably here
    parms = dp[1] if dp[0] == "dict" else ""
    p = {k: int(v) for k, v in re.findall(r"/(Predictor|Colors|Columns|BitsPerComponent)\s+(\d+)", parms)}
    raw = doc.xref_stream_raw(xref)
    if p.get("Predictor", 1) == 1:
        return "pixels", raw, mode, (w, h)
    if p["Predictor"] >= 10 and p.get("Colors", 1) == colors and p.get("Columns", 1) == w \
            and p.get("BitsPerComponent", 8) == 8:
        return "encoded", _png(w, h, colors, raw), mode, (w, h)
    return None


def _pixmap_image(mod, doc, xref: int) -> Image.Image:
    """A PDF image decoded by PyMuPDF (call with the PDF lock held), as grey or RGB."""
    pix = mod.Pixmap(doc, xref)
    if pix.alpha or pix.n - pix.alpha not in (1, 3):
        pix = mod.Pixmap(mod.csRGB, pix)
        if pix.alpha:
            pix = mod.Pixmap(pix, 0)
    return Image.frombytes("L" if pix.n == 1 else "RGB", (pix.width, pix.height), pix.samples)


def _png(w: int, h: int, colors: int, idat: bytes) -> bytes:
    """A PNG file around zlib data of PNG-filtered rows (what Flate with predictors >= 10 stores)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0 if colors == 1 else 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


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
    plans: list[tuple[str, int, int, int]] | None = None  # PDFs: _pdf_plan per page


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
            if path.is_dir():
                # a page rewritten in place leaves the folder's own time alone: take the newest file,
                # so a re-processed volume is never shown (or cached) as it was
                for e in os.scandir(path):
                    if e.is_file() and Path(e.name).suffix.lower() in IMAGE_EXTS:
                        mtime = max(mtime, e.stat().st_mtime)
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
                    warnings.append(f"Skipped {path.name}: PDF needs PyMuPDF ({PDF_INSTALL})")
                    return None
                kind = "pdf"
                with self._pdf_lock:
                    doc = mod.open(path)
                    try:
                        pages = [str(i) for i in range(doc.page_count)]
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

    def page_bytes(self, vol: Volume, index: int, full: bool = False) -> tuple[bytes, str]:
        """Raw bytes and file extension of one page. With full, a PDF page that has to be
        rendered (not a scan) is rendered at FULL_RENDER_DPI, sharp enough to zoom into."""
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
                plans = vol.plans
                plan = plans[index] if plans and len(plans) == len(vol.pages) else _pdf_plan(page)
                how, xref, w, _h = plan
                if how == "render":
                    if full:
                        pw, ph = page.rect.width, page.rect.height
                        zoom = max(w / pw, min(FULL_RENDER_DPI / 72, FULL_RENDER_MAX_SIDE / max(pw, ph, 1)))
                    else:
                        zoom = w / page.rect.width
                    pix = page.get_pixmap(matrix=mod.Matrix(zoom, zoom), alpha=False)
                    return pix.tobytes("png"), ".png"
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

    def page_image(self, vol: Volume, index: int, width: int) -> Image.Image:
        """One page decoded as a PIL image at least `width` pixels wide where the page allows
        (it may be wider; the caller scales it). Cheaper than page_bytes for display: JPEGs
        decode at a reduced scale, PDF scans skip the PNG re-encode, and rendered PDF pages
        render straight at the size asked for."""
        name = vol.pages[index]
        if vol.kind in ("dir", "zip"):
            if vol.kind == "dir":
                data = (vol.path / name).read_bytes()
            else:
                with zipfile.ZipFile(vol.path) as zf:
                    data = zf.read(name)
            return _decode(data, width, exif=True)
        mod = _pdf_module()
        with self._pdf_lock:  # PyMuPDF is not thread-safe: keep only its own work in here
            doc = mod.open(vol.path)
            try:
                page = doc[int(name)]
                plans = vol.plans
                how, xref, w, _h = plans[index] if plans and len(plans) == len(vol.pages) else _pdf_plan(page)
                if how == "render":
                    zoom = min(w, width) / page.rect.width
                    pix = page.get_pixmap(matrix=mod.Matrix(zoom, zoom), alpha=False)
                    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                stored = _stored_image(doc, xref)  # the bytes only: decoded below, outside the lock
                if stored is None:
                    return _pixmap_image(mod, doc, xref)
            finally:
                doc.close()
        kind, data, mode, size = stored
        try:
            if kind == "pixels":
                px = zlib.decompress(data)
                if len(px) != size[0] * size[1] * len(mode):
                    raise ValueError("unexpected stream length")
                return Image.frombuffer(mode, size, px, "raw", mode, 0, 1)
            return _decode(data, width)
        except (zlib.error, OSError, ValueError, SyntaxError):
            # a damaged stream that MuPDF still reads (it is lenient): let it
            with self._pdf_lock:
                doc = mod.open(vol.path)
                try:
                    return _pixmap_image(mod, doc, xref)
                finally:
                    doc.close()

    def page_sizes(self, vol: Volume) -> list[tuple[int, int]]:
        """(width, height) per page, cached: from image headers, or for PDFs from
        each page's plan (which is cached too, so serving pages needs no second look)."""
        with self._lock:
            if vol.sizes is not None and len(vol.sizes) == len(vol.pages):
                return vol.sizes
        sizes: list[tuple[int, int]] = []
        if vol.kind == "pdf":
            mod = _pdf_module()
            with self._pdf_lock:
                doc = mod.open(vol.path)
                try:
                    plans = [_pdf_plan(doc[int(name)]) for name in vol.pages]
                finally:
                    doc.close()
            sizes = [(w, h) for _how, _xref, w, h in plans]
            with self._lock:
                vol.plans = plans
        else:
            zf = zipfile.ZipFile(vol.path) if vol.kind == "zip" else None
            try:
                for name in vol.pages:
                    try:
                        # header only; a picture turned by its EXIF orientation is shown turned
                        if zf is not None:
                            with zf.open(name) as fh, Image.open(fh) as im:
                                sizes.append(im.size[::-1] if _orientation(im) in (5, 6, 7, 8) else im.size)
                        else:
                            with Image.open(vol.path / name) as im:
                                sizes.append(im.size[::-1] if _orientation(im) in (5, 6, 7, 8) else im.size)
                    except Exception:
                        sizes.append((0, 0))
            finally:
                if zf is not None:
                    zf.close()
        with self._lock:
            vol.sizes = sizes
        return sizes
