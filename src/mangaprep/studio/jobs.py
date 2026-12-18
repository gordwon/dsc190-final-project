"""Previews and full runs of the mangaprep pipeline, one at a time, in a background thread."""

from __future__ import annotations

import itertools
import os
import shutil
import tempfile
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import pipeline
from ..io_handler import InputError, write_cbz, write_pdf
from . import settings as S
from .workspace import Volume, Workspace

PREVIEW_HEIGHT = 1800  # preview pages are made at most this tall: quicker, and plenty for a screen
PREVIEW_SCANS = 6
WORKERS = min(4, os.cpu_count() or 1)  # like the command line


def preview_sample(n_scans: int, at: int) -> list[int]:
    """Which scans (0-based) a preview runs on: the chosen scan and the next one (facing pages and
    two-up pairs need both), plus pairs spread over the volume so tone and crop are judged from more
    than one spot. Always in volume order."""
    if n_scans <= PREVIEW_SCANS:
        return list(range(n_scans))
    at = min(max(0, at), n_scans - 1)
    start = min(at - at % 2, n_scans - 2)
    picked = {start, start + 1}
    spots = [round(k * (n_scans - 2) / 3) for k in range(4)]
    for s in spots:
        if len(picked) >= PREVIEW_SCANS:
            break
        s -= s % 2
        if s in picked or s + 1 in picked:
            continue
        picked |= {s, min(s + 1, n_scans - 1)}
    return sorted(picked)[:PREVIEW_SCANS]


def _remap_rotate_page(specs: list[str], sample: list[int]) -> list[str]:
    """--rotate-page numbers name scans of the whole volume; renumber them for the sample."""
    pos = {i + 1: n + 1 for n, i in enumerate(sample)}
    out = []
    for spec in specs:
        key, _, deg = spec.rpartition(":")
        if key.strip().isdigit():
            if int(key) in pos:
                out.append(f"{pos[int(key)]}:{deg}")
        elif key:
            out.append(spec)
    return out


class Job:
    _ids = itertools.count(1)

    def __init__(self, kind: str, vol: Volume, params: dict[str, Any]):
        self.id = next(self._ids)
        self.kind, self.vol, self.params = kind, vol, params
        self.state = "queued"
        self.phase = "waiting"
        self.done = self.total = 0
        self.error = ""
        self.result: dict[str, Any] = {}
        self.started = self.finished = 0.0

    def json(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "vol": self.vol.id, "state": self.state, "phase": self.phase,
                "done": self.done, "total": self.total, "error": self.error, "result": self.result,
                "seconds": round((self.finished or time.time()) - self.started, 1) if self.started else 0}


class _Progress:
    """Stands in for tqdm inside the pipeline while a job runs, so the page can show progress."""
    def __init__(self, job: Job):
        self.job = job

    def __call__(self, iterable=None, total=None, desc="", **_kw):
        job = self.job
        job.phase = "rendering pages"
        try:
            job.total = total if total is not None else len(iterable)
        except TypeError:
            job.total = 0
        job.done = 0
        for item in iterable:
            yield item
            job.done += 1


class Jobs:
    def __init__(self, ws: Workspace, on_finish: Callable[[Job], None] | None = None):
        self.ws = ws
        self.on_finish = on_finish
        self.jobs: dict[int, Job] = {}
        self.queue: deque[Job] = deque()
        self._cv = threading.Condition()
        self._run_lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True, name="studio-jobs").start()

    def submit(self, kind: str, vol: Volume, params: dict[str, Any] | None = None) -> Job:
        job = Job(kind, vol, params or {})
        with self._cv:
            # a newer preview of the same volume replaces one still waiting
            for old in list(self.queue):
                if old.vol.id == vol.id and old.kind == kind == "preview":
                    self.queue.remove(old)
                    old.state, old.phase = "cancelled", "replaced by a newer preview"
            self.jobs[job.id] = job
            self.queue.append(job)
            self._cv.notify()
        return job

    def get(self, jid: int) -> Job | None:
        return self.jobs.get(jid)

    def active(self) -> list[Job]:
        return [j for j in self.jobs.values() if j.state in ("queued", "running")]

    def _worker(self) -> None:
        while True:
            with self._cv:
                while not self.queue:
                    self._cv.wait()
                job = self.queue.popleft()
            self._run(job)

    def _run(self, job: Job) -> None:
        job.state, job.started = "running", time.time()
        job.phase = "reading scans"
        old_tqdm = pipeline.tqdm
        pipeline.tqdm = _Progress(job)  # type: ignore[assignment]
        try:
            with self._run_lock:
                if job.kind == "preview":
                    self._preview(job)
                else:
                    self._full(job)
            job.state = "done"
            job.phase = "done"
        except InputError as exc:
            job.state, job.error = "error", str(exc)
        except Exception as exc:  # keep the worker alive; show what went wrong
            job.state, job.error = "error", f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            pipeline.tqdm = old_tqdm  # type: ignore[assignment]
            job.finished = time.time()
            if self.on_finish:
                try:
                    self.on_finish(job)
                except Exception:
                    traceback.print_exc()

    def _config(self, vol: Volume, input_path: str, output: str | None) -> pipeline.Config:
        meta = vol.load()
        jackets = [str(p) for p in vol.jackets()]
        return S.to_config(meta["settings"], input_path, output, jackets)

    def _preview(self, job: Job) -> None:
        vol = job.vol
        scans = vol.scans()
        if not scans and not vol.jackets():
            raise InputError("add some scans first")
        at = int(job.params.get("at", 0) or 0)
        sample = preview_sample(len(scans), at) if scans else []
        prev_dir = vol.dir / "preview"
        with tempfile.TemporaryDirectory(prefix="mangaprep_preview_", dir=self.ws.tmp_dir()) as td:
            src = Path(td) / "scans"
            src.mkdir()
            for n, i in enumerate(sample, start=1):
                # numbered so they stay in volume order; hard links are instant where they work
                dst = src / f"{n:03d}_{scans[i].name}"
                try:
                    dst.hardlink_to(scans[i])
                except OSError:
                    shutil.copyfile(scans[i], dst)
            out = Path(td) / "out"
            cfg = self._config(vol, str(src), str(out))
            cfg.cbz = cfg.pdf = False
            cfg.fmt, cfg.quality = "jpg", 90
            cfg.max_height = min(cfg.max_height or PREVIEW_HEIGHT, PREVIEW_HEIGHT)
            cfg.workers = 1
            cfg.rotate_page = _remap_rotate_page(cfg.rotate_page, sample)
            # pair numbers name pages of the whole volume, which the sample doesn't keep
            cfg.join, cfg.no_join, cfg.exclude = [], [], []
            if cfg.join_spreads:
                cfg.join_parity = "any"
            if not sample:  # only jackets: run them alone with a jacket as the "page" input
                cfg.input = cfg.jackets[0]
            job.phase = "finding pages"
            result = pipeline.run(cfg)
            shutil.rmtree(prev_dir, ignore_errors=True)
            prev_dir.mkdir(parents=True)
            names = []
            stamp = int(time.time())
            for p in result.outputs:
                target = prev_dir / f"{stamp}_{p.name}"
                shutil.move(str(p), target)
                names.append(target.name)
        pages = []
        for a in result.plan.pages:
            pages.append({"kind": a.kind, "scan": (sample[a.index - 1] + 1) if a.kind == "page" and a.index - 1 < len(sample) else None,
                          "found": a.page_found, "skew": round(a.skew, 2), "spread": a.is_spread, "mode": a.mode})
        job.result = {"pages": names, "scans": [i + 1 for i in sample], "analysis": pages,
                      "joins": [list(j) for j in result.plan.joins]}
        vol.update(preview=job.result)

    def _full(self, job: Job) -> None:
        """Process the whole volume once into a folder of pages, then package that as asked."""
        vol = job.vol
        s = vol.load()["settings"]
        if not vol.scans():
            raise InputError("add some scans first")
        base = self.ws.output_base(vol)
        with tempfile.TemporaryDirectory(prefix="mangaprep_run_", dir=self.ws.tmp_dir()) as td:
            pages_dir = Path(td) / base.name
            cfg = self._config(vol, str(vol.folder("scans")), str(pages_dir))
            cfg.cbz = cfg.pdf = False
            cfg.workers = max(1, int(job.params.get("workers") or WORKERS))
            job.phase = "finding pages"
            result = pipeline.run(cfg)
            pages = sorted(result.outputs)
            job.phase, job.done, job.total = "packaging", 0, 0
            outputs: list[str] = []
            if s["cbz"]:
                outputs.append(write_cbz(pages, base.with_name(base.name + ".cbz")).name)
            if s["pdf"]:
                outputs.append(write_pdf(pages, base.with_name(base.name + ".pdf"), cfg.reading_order).name)
            if s["folder"] or not outputs:
                if base.exists():
                    shutil.rmtree(base)
                shutil.move(str(pages_dir), base)
                outputs.append(base.name)
        job.result = {"outputs": outputs, "pages": len(pages)}
        vol.update(outputs=outputs)
