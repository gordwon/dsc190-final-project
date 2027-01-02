"""Input discovery/extraction and output packaging.

These helpers isolate filesystem/archive concerns from image processing so the
pipeline can work on plain paths and always clean up temp extraction dirs.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from natsort import natsorted

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


# mangaprep is not on PyPI, so the PDF extra has to come from GitHub.
PDF_INSTALL = 'uv add "mangaprep[pdf] @ git+https://github.com/gordwon/mangaprep.git"'


class InputError(ValueError):
    """Raised for invalid or unsupported user input."""


def is_image(path: Path) -> bool:
    """Return True for supported image extensions."""
    return path.suffix.lower() in IMAGE_EXTS


def natural_sorted(paths: list[Path]) -> list[Path]:
    """Sort paths by human-natural filename order for deterministic page order."""
    return natsorted(paths, key=lambda p: p.name.lower())


def discover_images(folder: Path) -> list[Path]:
    """Recursively discover supported images, skipping dotfiles and __MACOSX."""
    if not folder.is_dir():
        raise InputError(f"Not a directory: {folder}")
    found: list[Path] = []
    for path in folder.rglob("*"):
        rel = path.relative_to(folder)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if "__MACOSX" in rel.parts:
            continue
        if path.is_file() and is_image(path):
            found.append(path)
    return natural_sorted(found)


def safe_extract_zip(archive: Path, dest: Path) -> None:
    """Extract zip/cbz safely to prevent zip-slip path traversal."""
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = info.filename
            if not name or name.endswith("/"):
                continue
            target = (dest / name).resolve()
            root = dest.resolve()
            if root != target and root not in target.parents:
                raise InputError(f"Unsafe archive path: {name}")
        zf.extractall(dest)


def extract_pdf_images(pdf: Path, dest: Path) -> list[Path]:
    """Extract the largest embedded image per PDF page at native resolution.

    PyMuPDF is imported lazily because PDF input is optional and should not be
    required for normal folder/cbz workflows.
    """
    try:
        import pymupdf as fitz  # type: ignore
    except ImportError:
        try:
            import fitz  # type: ignore  # PyMuPDF < 1.24
        except Exception as exc:  # pragma: no cover - exercised via message
            raise InputError(
                f"PDF input requires PyMuPDF. Install with: {PDF_INSTALL}"
            ) from exc
    except Exception as exc:  # pragma: no cover - exercised via message
        raise InputError(
            f"PDF input requires PyMuPDF. Install with: {PDF_INSTALL}"
        ) from exc

    doc = fitz.open(pdf)
    try:
        out: list[Path] = []
        for page_num, page in enumerate(doc, start=1):
            images = page.get_images(full=True)
            if not images:
                continue
            best = None
            best_area = -1
            for img in images:
                xref = img[0]
                pix = fitz.Pixmap(doc, xref)
                area = pix.width * pix.height
                if area > best_area:
                    if best is not None:
                        best = None
                    best_area = area
                    best = (xref, pix)
                else:
                    pix = None
            if best is None:
                continue
            xref, pix = best
            # Plain RGB/gray JPEGs are copied byte for byte: no generation
            # loss, no decoder differences, and much faster than PNG.
            if not pix.alpha and pix.n in (1, 3):
                try:
                    raw = doc.extract_image(xref)
                except Exception:
                    raw = None
                if raw and raw.get("ext") in ("jpeg", "jpg") and not raw.get("smask"):
                    out_path = dest / f"pdf_{page_num:04d}.jpg"
                    out_path.write_bytes(raw["image"])
                    out.append(out_path)
                    continue
            # Normalize colorspace for stable image writing.
            if pix.n - pix.alpha > 3:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            ext = "png" if pix.alpha or pix.n > 3 else "png"
            out_path = dest / f"pdf_{page_num:04d}.{ext}"
            pix.save(out_path)
            out.append(out_path)
        if not out:
            raise InputError(f"No embedded images found in PDF: {pdf}")
        return natural_sorted(out)
    finally:
        doc.close()


@contextmanager
def open_input(source: str | Path) -> Iterator[list[Path]]:
    """Resolve input to a list of image paths, extracting archives to temp dir.

    Temp extraction is always cleaned up so archive/PDF inputs never leave
    residue and never mutate user files.
    """
    src = Path(source).expanduser()
    if not src.exists():
        raise InputError(f"Input does not exist: {src}")
    temp_dir: Path | None = None
    try:
        if src.is_dir():
            pages = discover_images(src)
        elif src.is_file():
            suffix = src.suffix.lower()
            if is_image(src):
                pages = [src]
            elif suffix in {".cbz", ".zip"}:
                temp_dir = Path(tempfile.mkdtemp(prefix="mangaprep_"))
                safe_extract_zip(src, temp_dir)
                pages = discover_images(temp_dir)
            elif suffix == ".pdf":
                temp_dir = Path(tempfile.mkdtemp(prefix="mangaprep_"))
                pages = extract_pdf_images(src, temp_dir)
            else:
                raise InputError(f"Unsupported input type: {src}")
        else:
            raise InputError(f"Unsupported input: {src}")
        if not pages:
            raise InputError(f"No supported images found in input: {src}")
        yield pages
    finally:
        if temp_dir is not None and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _image_to_pil_rgb(img_path: Path):
    from PIL import Image

    with Image.open(img_path) as im:
        im.load()
        if im.mode in {"RGBA", "LA", "P"}:
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            rgba = im.convert("RGBA")
            bg.alpha_composite(rgba)
            return bg.convert("RGB")
        if im.mode == "L":
            return im.copy()
        if im.mode == "RGB":
            return im.copy()
        return im.convert("RGB")


def write_folder(images: list[Path], out_dir: Path) -> list[Path]:
    """Write images into a folder with deterministic sequential names."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for i, src in enumerate(images, start=1):
        ext = src.suffix.lower()
        if ext not in IMAGE_EXTS:
            ext = ".png"
        dst = out_dir / f"page_{i:04d}{ext}"
        shutil.copy2(src, dst)
        written.append(dst)
    return written


def write_cbz(images: list[Path], out_file: Path) -> Path:
    """Package images into a CBZ (ZIP_STORED for reader compatibility)."""
    _ensure_parent(out_file)
    if out_file.exists():
        out_file.unlink()
    with zipfile.ZipFile(out_file, "w", compression=zipfile.ZIP_STORED) as zf:
        for i, src in enumerate(images, start=1):
            ext = src.suffix.lower()
            if ext not in IMAGE_EXTS:
                ext = ".png"
            arcname = f"page_{i:04d}{ext}"
            zf.write(src, arcname)
    return out_file


def write_pdf(images: list[Path], out_file: Path, reading_order: str = "ltr") -> Path:
    """Package images into a PDF, normalizing modes unsupported by img2pdf.

    For right-to-left books the PDF asks viewers to read right to left
    (ViewerPreferences /Direction /R2L), which two-page views honor.
    """
    import img2pdf
    from PIL import Image

    _ensure_parent(out_file)
    normalized: list[bytes | str] = []
    temp_files: list[Path] = []
    try:
        for src in images:
            with Image.open(src) as im:
                im.load()
                mode = im.mode
            if mode in {"RGB", "L"} and src.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                normalized.append(str(src))
            else:
                pil = _image_to_pil_rgb(src)
                tmp = out_file.parent / f".tmp_{src.stem}_{len(temp_files)}.png"
                pil.save(tmp, format="PNG")
                temp_files.append(tmp)
                normalized.append(str(tmp))
        pdf_bytes = img2pdf.convert(normalized)
        if reading_order == "rtl":
            pdf_bytes = _set_r2l(pdf_bytes)
        out_file.write_bytes(pdf_bytes)
        return out_file
    finally:
        for tmp in temp_files:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass


def _set_r2l(pdf_bytes: bytes) -> bytes:
    """Mark a PDF as right-to-left. pikepdf ships with img2pdf."""
    import io

    import pikepdf

    with pikepdf.open(io.BytesIO(pdf_bytes)) as pdf:
        prefs = pdf.Root.get("/ViewerPreferences", pikepdf.Dictionary())
        prefs["/Direction"] = pikepdf.Name("/R2L")
        pdf.Root["/ViewerPreferences"] = prefs
        buf = io.BytesIO()
        pdf.save(buf)
        return buf.getvalue()


def write_output(images: list[Path], out: Path, *, as_cbz: bool, as_pdf: bool) -> list[Path]:
    """Write output in requested formats; folder is default when no archive flags."""
    outputs: list[Path] = []
    if not as_cbz and not as_pdf:
        return write_folder(images, out)
    if as_cbz:
        cbz_path = out if out.suffix.lower() == ".cbz" else out.with_suffix(".cbz")
        outputs.append(write_cbz(images, cbz_path))
    if as_pdf:
        pdf_path = out if out.suffix.lower() == ".pdf" else out.with_suffix(".pdf")
        outputs.append(write_pdf(images, pdf_path))
    return outputs
