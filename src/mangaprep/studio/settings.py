"""Every mangaprep setting the studio shows, in one table.

The same table drives the controls in the browser, turns saved settings into a pipeline
Config, and tells Claude which settings exist and what values they take.
"""

from __future__ import annotations

from typing import Any

from ..pipeline import Config

# type: choice (one of `choices`), bool, int, float, list (comma separated text)
# `cfg` is the Config field the setting fills, when it differs from the key.
SETTINGS: list[dict[str, Any]] = [
    # scans
    {"key": "profile", "group": "scans", "type": "choice", "choices": ["flatbed", "phone"], "default": "flatbed",
     "cfg": "profile_preset", "help": "flatbed or printer scanner, or phone photos"},
    {"key": "rotate", "group": "scans", "type": "choice", "choices": [0, 90, 180, 270], "default": 0,
     "help": "turn every scan clockwise so the pages stand upright"},
    {"key": "two_up", "group": "scans", "type": "bool", "default": False,
     "help": "two pages side by side on each scan"},
    {"key": "two_up_first", "group": "scans", "type": "choice", "choices": ["left", "right"], "default": "left",
     "help": "two-up: which page of a scan comes first, after rotating"},
    {"key": "two_up_order", "group": "scans", "type": "choice", "choices": ["interleave", "sequential"],
     "default": "interleave",
     "help": "two-up: interleave = scan pairs hold pages two apart (1+3, then 2+4); sequential = 1+2"},
    {"key": "rotate_page", "group": "scans", "type": "list", "default": [],
     "help": "turn single scans too, as SCAN:DEGREES, e.g. 12:90"},
    # pages
    {"key": "reading_order", "group": "pages", "type": "choice", "choices": ["rtl", "ltr"], "default": "rtl",
     "help": "right to left (manga) or left to right"},
    {"key": "split_spreads", "group": "pages", "type": "bool", "default": False,
     "help": "cut wide scans that hold two facing pages into two"},
    {"key": "join_spreads", "group": "pages", "type": "bool", "default": False,
     "help": "join facing pages whose art runs into the binding back into one wide page"},
    {"key": "join_parity", "group": "pages", "type": "choice", "choices": ["even", "odd", "any"], "default": "even",
     "help": "facing pages start on even pages (2-3, 4-5) or odd ones"},
    {"key": "join", "group": "pages", "type": "list", "default": [], "help": "always join these pairs, e.g. 4-5"},
    {"key": "no_join", "group": "pages", "type": "list", "default": [], "help": "never join these pairs or pages"},
    {"key": "dewarp", "group": "pages", "type": "bool", "default": False,
     "help": "flatten pages curled at the binding and undo phone-photo perspective"},
    {"key": "exclude", "group": "pages", "type": "list", "default": [],
     "help": "scans left out of the shared crop (covers, inserts), e.g. 1, 30-32"},
    # crop
    {"key": "page_detect", "group": "crop", "type": "bool", "default": True,
     "help": "find the page against the scanner lid anywhere on the glass"},
    {"key": "crop", "group": "crop", "type": "bool", "default": True, "help": "crop to the page"},
    {"key": "deskew", "group": "crop", "type": "bool", "default": True, "help": "straighten by the panel borders"},
    {"key": "padding", "group": "crop", "type": "int", "min": 0, "max": 200, "default": 0,
     "help": "extra pixels kept around the crop"},
    {"key": "edge_trim", "group": "crop", "type": "float", "min": 0, "max": 5, "default": None, "step": 0.1,
     "help": "safety trim in percent of each edge (empty = automatic)"},
    # tone
    {"key": "mode", "group": "tone", "type": "choice", "choices": ["auto", "bw", "color"], "default": "auto",
     "help": "black and white, color, or decide per page"},
    {"key": "paper_white", "group": "tone", "type": "int", "min": 200, "max": 255, "default": 255,
     "help": "how white the paper becomes"},
    {"key": "contrast", "group": "tone", "type": "float", "min": 0.5, "max": 2.0, "step": 0.05, "default": 1.15,
     "help": "black and white contrast"},
    {"key": "saturation", "group": "tone", "type": "float", "min": 0.0, "max": 2.0, "step": 0.05, "default": 1.15,
     "help": "color strength on color pages"},
    {"key": "gamma", "group": "tone", "type": "float", "min": 0.5, "max": 2.0, "step": 0.05, "default": 1.0,
     "help": "midtones: above 1 is lighter"},
    {"key": "whiten", "group": "tone", "type": "bool", "default": True, "help": "turn yellowed paper neutral white"},
    # jackets
    {"key": "jacket_rotate", "group": "jackets", "type": "choice", "choices": ["same", 0, 90, 180, 270],
     "default": "same", "help": "turn jacket scans clockwise (same = like the pages)"},
    {"key": "cover", "group": "jackets", "type": "bool", "default": True,
     "help": "cut the front cover out of the first jacket and put it first"},
    # export
    {"key": "cbz", "group": "export", "type": "bool", "default": True, "help": "write a .cbz"},
    {"key": "pdf", "group": "export", "type": "bool", "default": False, "help": "write a .pdf"},
    {"key": "folder", "group": "export", "type": "bool", "default": False, "help": "write a folder of images"},
    {"key": "fmt", "group": "export", "type": "choice", "choices": ["png", "jpg", "webp"], "default": "png",
     "help": "image format of the pages"},
    {"key": "quality", "group": "export", "type": "int", "min": 50, "max": 100, "default": 92,
     "help": "jpg / webp quality"},
    {"key": "max_height", "group": "export", "type": "int", "min": 0, "max": 10000, "default": None,
     "help": "shrink taller pages to this height (empty = keep)"},
]

BY_KEY = {s["key"]: s for s in SETTINGS}
GROUPS = ["scans", "pages", "crop", "tone", "jackets", "export"]


def defaults() -> dict[str, Any]:
    return {s["key"]: (list(s["default"]) if isinstance(s["default"], list) else s["default"]) for s in SETTINGS}


def _as_list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        v = v.replace(";", ",").split(",")
    return [str(x).strip() for x in v if str(x).strip()]


def coerce(key: str, value: Any) -> Any:
    """One setting's value checked and converted to its type; ValueError when it doesn't fit."""
    s = BY_KEY.get(key)
    if s is None:
        raise ValueError(f"unknown setting: {key}")
    t = s["type"]
    if t == "list":
        return _as_list(value)
    if value is None or value == "":
        if s["default"] is None:
            return None
        raise ValueError(f"{key} needs a value")
    if t == "bool":
        if isinstance(value, str):
            if value.lower() in ("true", "on", "yes", "1"):
                return True
            if value.lower() in ("false", "off", "no", "0"):
                return False
            raise ValueError(f"{key} must be on or off")
        return bool(value)
    if t == "choice":
        for c in s["choices"]:
            if str(c) == str(value).lower():
                return c
        raise ValueError(f"{key} must be one of {', '.join(map(str, s['choices']))}")
    try:
        num = float(value)
    except (TypeError, ValueError):
        num = float("nan")
    if num != num:  # not a number, or NaN
        raise ValueError(f"{key} must be a number")
    num = min(max(num, s.get("min", num)), s.get("max", num))
    if t == "int":
        num = int(round(num))
        if key == "max_height" and num == 0:
            return None
        return num
    return round(num, 3)


def merge(current: dict[str, Any], changes: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Apply changes to settings; returns the new settings and a list of problems (bad ones are skipped)."""
    out = dict(current)
    errors = []
    for k, v in changes.items():
        try:
            out[k] = coerce(k, v)
        except (ValueError, TypeError) as exc:
            errors.append(str(exc))
    return out, errors


def to_config(s: dict[str, Any], input_path: str, output: str | None, jackets: list[str]) -> Config:
    """A pipeline Config from saved settings."""
    full = defaults() | s
    kw: dict[str, Any] = {}
    for spec in SETTINGS:
        k = spec["key"]
        if k in ("folder", "jacket_rotate"):
            continue
        kw[spec.get("cfg", k)] = full[k]
    kw["jacket_rotate"] = None if full["jacket_rotate"] == "same" else int(full["jacket_rotate"])
    kw["rotate"] = int(full["rotate"])
    return Config(input=input_path, output=output, jackets=list(jackets), **kw)
