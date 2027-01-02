"""The studio's folder: one subfolder per volume being prepared, and a library of results.

    <workspace>/
      volumes/<id>/volume.json     name, settings, jacket order, chat
      volumes/<id>/scans/          the raw scans (PDFs and archives are unpacked on import)
      volumes/<id>/jackets/        dust jacket / cover scans
      volumes/<id>/preview/        the last preview's pages
      library/                     finished volumes (.cbz, .pdf, folders): what the viewer shows
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from ..io_handler import (
    InputError,
    discover_images,
    extract_pdf_images,
    is_image,
    natural_sorted,
    safe_extract_zip,
)
from . import settings as S

KINDS = ("scans", "jackets")


def default_workspace() -> Path:
    return Path.home() / "mangaprep-studio"


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s[:60] or "volume"


def safe_name(name: str) -> str:
    """A file name with no folders and nothing a filesystem (Windows included) objects to."""
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r'[<>:"|?*\x00-\x1f]', "_", name).strip(" .")
    return name[:150] or "file"


def clean_volume_name(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", str(name)).strip(" .")
    return re.sub(r"\s+", " ", name)[:80]


class Volume:
    def __init__(self, ws: Workspace, vid: str):
        self.ws, self.id = ws, vid
        self.dir = ws.root / "volumes" / vid
        self._lock = threading.RLock()

    # stored state
    @property
    def meta_path(self) -> Path:
        return self.dir / "volume.json"

    def load(self) -> dict[str, Any]:
        try:
            meta = json.loads(self.meta_path.read_text("utf-8"))
        except (OSError, ValueError):
            meta = {}
        meta.setdefault("name", self.id)
        meta["settings"] = S.defaults() | {k: v for k, v in meta.get("settings", {}).items() if k in S.BY_KEY}
        meta.setdefault("jackets", [])
        meta.setdefault("chat", [])
        meta.setdefault("outputs", [])
        return meta

    def save(self, meta: dict[str, Any]) -> None:
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.meta_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(meta, indent=1), "utf-8")
            os.replace(tmp, self.meta_path)

    def update(self, **changes: Any) -> dict[str, Any]:
        with self._lock:
            meta = self.load()
            meta.update(changes)
            self.save(meta)
            return meta

    # files
    def folder(self, kind: str) -> Path:
        if kind not in KINDS:
            raise ValueError(kind)
        return self.dir / kind

    def scans(self) -> list[Path]:
        d = self.folder("scans")
        return discover_images(d) if d.is_dir() else []

    def jackets(self) -> list[Path]:
        d = self.folder("jackets")
        present = {p.name: p for p in d.iterdir() if p.is_file() and is_image(p)} if d.is_dir() else {}
        order = [n for n in self.load()["jackets"] if n in present]  # outside first, as the person set it
        rest = natural_sorted([p for n, p in present.items() if n not in order])
        return [present[n] for n in order] + rest

    def file(self, kind: str, name: str) -> Path | None:
        """A scan or jacket by its file name only; nothing outside the volume's folders."""
        if kind == "preview":
            d = self.dir / "preview"
        elif kind in KINDS:
            d = self.folder(kind)
        else:
            return None
        if name != safe_name(name):
            return None
        p = d / name
        return p if p.is_file() else None

    def add_file(self, kind: str, name: str, data_path: Path) -> list[str]:
        """Add one dropped or imported file: images are kept, PDFs and .cbz/.zip unpacked.
        `data_path` is moved or copied in. Returns the names added."""
        name = safe_name(name)
        dest = self.folder(kind)
        dest.mkdir(parents=True, exist_ok=True)
        suffix = Path(name).suffix.lower()
        stem = Path(name).stem
        added: list[str] = []
        if is_image(Path(name)):
            target = _unique(dest / name)
            shutil.move(str(data_path), target)
            added.append(target.name)
        elif suffix in (".pdf", ".cbz", ".zip"):
            with tempfile.TemporaryDirectory(prefix="mangaprep_import_", dir=self.ws.tmp_dir()) as td:
                tdp = Path(td)
                if suffix == ".pdf":
                    pages = extract_pdf_images(data_path, tdp)
                else:
                    safe_extract_zip(data_path, tdp)
                    pages = discover_images(tdp)
                if not pages:
                    raise InputError(f"no pages found in {name}")
                width = max(3, len(str(len(pages))))
                for n, p in enumerate(pages, start=1):
                    target = _unique(dest / f"{stem}_{n:0{width}d}{p.suffix.lower()}")
                    shutil.move(str(p), target)
                    added.append(target.name)
        else:
            raise InputError(f"{name}: not an image, PDF or .cbz")
        if kind == "jackets":
            meta = self.load()
            self.update(jackets=[n for n in meta["jackets"] if n not in added] + added)
        return added

    def import_path(self, kind: str, path: str) -> list[str]:
        """Copy in a file or a folder of images from this computer."""
        src = Path(path.strip().strip('"')).expanduser()
        if not src.exists():
            raise InputError(f"not found: {src}")
        added: list[str] = []
        files = discover_images(src) if src.is_dir() else [src]
        for f in files:
            with tempfile.TemporaryDirectory(prefix="mangaprep_import_", dir=self.ws.tmp_dir()) as td:
                tmp = Path(td) / safe_name(f.name)
                shutil.copyfile(f, tmp)
                added += self.add_file(kind, f.name, tmp)
        return added

    def remove(self, kind: str, names: list[str] | None) -> None:
        d = self.folder(kind)
        if not d.is_dir():
            return
        targets = [d / safe_name(n) for n in names] if names is not None else [p for p in d.iterdir() if p.is_file()]
        for p in targets:
            if p.parent == d and p.is_file():
                p.unlink()

    def summary(self) -> dict[str, Any]:
        meta = self.load()
        scans = self.scans()
        return {"id": self.id, "name": meta["name"], "scans": len(scans),
                "jackets": len(self.jackets()), "outputs": meta["outputs"],
                "thumb": scans[0].name if scans else None}


def _unique(p: Path) -> Path:
    if not p.exists():
        return p
    for n in range(2, 10000):
        q = p.with_name(f"{p.stem}-{n}{p.suffix}")
        if not q.exists():
            return q
    raise InputError(f"too many files named {p.name}")


class Workspace:
    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()
        (self.root / "volumes").mkdir(parents=True, exist_ok=True)
        self.library.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def library(self) -> Path:
        return self.root / "library"

    def tmp_dir(self) -> Path:
        d = self.root / ".tmp"
        d.mkdir(exist_ok=True)
        return d

    def volumes(self) -> list[Volume]:
        d = self.root / "volumes"
        vols = [Volume(self, p.name) for p in d.iterdir() if p.is_dir() and (p / "volume.json").is_file()]
        return sorted(vols, key=lambda v: v.load()["name"].lower())

    def get(self, vid: str) -> Volume | None:
        if not vid or vid != slugify(vid):
            return None
        v = Volume(self, vid)
        return v if v.meta_path.is_file() else None

    def create(self, name: str) -> Volume:
        name = clean_volume_name(name) or "new volume"
        with self._lock:
            base = slugify(name)
            vid = base
            n = 2
            while (self.root / "volumes" / vid).exists():
                vid = f"{base}-{n}"
                n += 1
            v = Volume(self, vid)
            meta = v.load()
            meta["name"] = name
            v.save(meta)
            return v

    def delete(self, vol: Volume) -> None:
        shutil.rmtree(vol.dir, ignore_errors=True)

    def output_base(self, vol: Volume) -> Path:
        return self.library / (vol.load()["name"] or vol.id)
