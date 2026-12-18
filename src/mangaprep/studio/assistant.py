"""Claude in the studio: looks at the scans and the preview, picks settings, and takes plain requests
("these are two to a scan, make a cbz") through the Claude API with the person's own key.

Each reply is JSON in a fixed shape (structured outputs): a short message, setting changes, and
whether to run a preview or the whole volume next. The studio applies the changes itself, through
the same checks as the controls, so Claude can only set what the controls can.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from . import settings as S

MODEL = "claude-opus-5-5"
EFFORT = "medium"
IMAGE_SIDE = 1280      # longest side of a page sent to Claude, in pixels
MAX_SCAN_IMAGES = 3
MAX_PREVIEW_IMAGES = 4
HISTORY_TURNS = 16     # earlier messages sent along, text only


def config_dir() -> Path:
    if os.name == "nt" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "mangaprep"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "mangaprep"


class KeyStore:
    """The API key typed into the studio, kept in a file only this user can read. An
    ANTHROPIC_API_KEY in the environment, or an `ant auth login` sign-in, also works and wins."""
    def __init__(self, folder: Path | None = None):
        self.path = (folder or config_dir()) / "studio.json"

    def _read(self) -> dict[str, Any]:
        try:
            return json.loads(self.path.read_text("utf-8"))
        except (OSError, ValueError):
            return {}

    def get(self) -> str | None:
        return self._read().get("api_key") or None

    def set(self, key: str | None) -> None:
        data = self._read()
        if key:
            data["api_key"] = key.strip()
        else:
            data.pop("api_key", None)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data), "utf-8")
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def status(self) -> dict[str, Any]:
        try:
            import anthropic  # noqa: F401
            installed = True
        except ImportError:
            installed = False
        source = "env" if os.environ.get("ANTHROPIC_API_KEY") else ("saved" if self.get() else None)
        return {"installed": installed, "source": source, "model": MODEL}


def _settings_table() -> str:
    rows = []
    for s in S.SETTINGS:
        kind = s["type"]
        if kind == "choice":
            kind = "one of " + " | ".join(map(str, s["choices"]))
        elif kind in ("int", "float") and "min" in s:
            kind = f"{kind} {s['min']}..{s['max']}"
        elif kind == "list":
            kind = "comma separated list"
        rows.append(f"- {s['key']} ({s['group']}; {kind}; default {json.dumps(s['default'])}): {s['help']}")
    return "\n".join(rows)


SYSTEM = f"""You help someone prepare scanned manga volumes with mangaprep, inside a small app on their computer.
mangaprep finds each page on the scanner glass, turns and straightens it, crops it, evens out paper tone
(yellowed paper to white, ink to black, screentones kept), can join two-page spreads, cut two pages per scan
apart, trim dust jackets, and exports .cbz, .pdf or a folder.

The person sees scan thumbnails, a settings panel, a preview of a few sample scans, and this chat.
You change settings by listing them in `changes` (key and value as text; lists as comma separated text;
an empty value clears a setting that may be empty). The app applies them and shows what changed.

Settings:
{_settings_table()}

How to help:
- Look at the scans you are shown before choosing. Decide `rotate` from which way the printed pages face
  in the raw scan (clockwise degrees needed to make text and art upright). Use two_up when two separate
  pages sit side by side on one scan with lid between them; split_spreads when one wide scan is a single
  printed spread across the binding.
- Only change what the request or the scans call for; leave the rest as they are.
- After changing settings that affect how pages look, set action to "preview" so the person can check.
  Set action to "run" only when the person asks to process or export the whole volume.
- When you are shown preview pages, check them for crops that cut into art, lid or shadow left at the
  edges, pages that are still tilted or upside down, and paper that is not white. Say which preview page
  has the problem and change the setting that fixes it.
- Keep `reply` short and plain: two to four sentences, no markdown headings or bullet lists. Say what you
  changed and why in ordinary words, not setting names alone.
"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "changes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "enum": [s["key"] for s in S.SETTINGS]},
                    "value": {"type": "string"},
                },
                "required": ["key", "value"],
                "additionalProperties": False,
            },
        },
        "action": {"type": "string", "enum": ["none", "preview", "run"]},
    },
    "required": ["reply", "changes", "action"],
    "additionalProperties": False,
}


def image_block(path: Path, side: int = IMAGE_SIDE) -> dict[str, Any]:
    """A page as a JPEG image block, shrunk so its longest side is at most `side`."""
    with Image.open(path) as im:
        im.draft("RGB", (side, side))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((side, side), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        im.save(out, "JPEG", quality=82)
    data = base64.standard_b64encode(out.getvalue()).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def pick_scans(scans: list[Path], at: int | None) -> list[int]:
    """Scans to show Claude: the one the person is looking at, else a few spread through the volume
    (skipping the very first, often a cover or blank)."""
    n = len(scans)
    if not n:
        return []
    if at is not None and 0 <= at < n:
        return sorted({at, min(at + 1, n - 1)})
    if n <= MAX_SCAN_IMAGES:
        return list(range(n))
    return sorted({round(n * f) for f in (0.2, 0.5, 0.8)})[:MAX_SCAN_IMAGES]


def build_user_content(message: str, state: dict[str, Any], scans: list[tuple[int, Path]],
                       preview: list[Path]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for i, p in scans:
        content.append({"type": "text", "text": f"Raw scan {i + 1} ({p.name}):"})
        content.append(image_block(p))
    for n, p in enumerate(preview, start=1):
        content.append({"type": "text", "text": f"Preview page {n} (after processing with the current settings):"})
        content.append(image_block(p))
    content.append({"type": "text", "text": "Current state:\n" + json.dumps(state, indent=1)})
    content.append({"type": "text", "text": message})
    return content


class AssistantError(RuntimeError):
    pass


def ask(message: str, history: list[dict[str, str]], state: dict[str, Any],
        scans: list[tuple[int, Path]], preview: list[Path], api_key: str | None) -> dict[str, Any]:
    """One turn: returns {"reply", "changes": {key: value}, "action"}."""
    try:
        import anthropic
    except ImportError as exc:
        raise AssistantError("the anthropic package isn't installed: install mangaprep with the studio extra") from exc
    try:
        client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    except Exception as exc:
        raise AssistantError(f"no Claude API key yet: add one under claude: key ({exc})") from exc

    messages: list[dict[str, Any]] = []
    for turn in history[-HISTORY_TURNS:]:
        if turn.get("role") in ("user", "assistant") and turn.get("text"):
            messages.append({"role": turn["role"], "content": turn["text"]})
    while messages and messages[0]["role"] != "user":
        messages.pop(0)
    messages.append({"role": "user", "content": build_user_content(message, state, scans, preview)})

    params: dict[str, Any] = dict(
        model=MODEL, max_tokens=16000, system=SYSTEM, messages=messages,
        thinking={"type": "adaptive"},
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA}},
    )
    try:
        try:
            # if a safety check declines, the API retries on a fallback model in the same call
            resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
        except anthropic.BadRequestError as exc:
            if "fallback" not in str(exc).lower():
                raise
            resp = client.messages.create(**params)
    except anthropic.AuthenticationError as exc:
        raise AssistantError("Claude didn't accept the API key: check it under claude: key") from exc
    except anthropic.PermissionDeniedError as exc:
        raise AssistantError(f"the API key can't use {MODEL}: {exc.message}") from exc
    except anthropic.RateLimitError as exc:
        raise AssistantError("Claude is rate limited right now: try again in a minute") from exc
    except anthropic.APIStatusError as exc:
        raise AssistantError(f"Claude API error ({exc.status_code}): {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise AssistantError("couldn't reach the Claude API: check the internet connection") from exc
    except TypeError as exc:  # no credentials anywhere: the SDK can't build auth headers
        raise AssistantError("no Claude API key yet: add one under claude: key") from exc

    if resp.stop_reason == "refusal":
        raise AssistantError("Claude declined this request")
    if resp.stop_reason == "max_tokens":
        raise AssistantError("Claude's answer was cut off: try a shorter request")
    text = next((b.text for b in resp.content if getattr(b, "type", "") == "text"), "")
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise AssistantError("Claude's answer wasn't in the expected form: try again") from exc
    changes = {c["key"]: c["value"] for c in data.get("changes", []) if c.get("key") in S.BY_KEY}
    action = data.get("action") if data.get("action") in ("none", "preview", "run") else "none"
    return {"reply": str(data.get("reply", "")).strip(), "changes": changes, "action": action,
            "usage": {"input": resp.usage.input_tokens, "output": resp.usage.output_tokens}}
