from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from mangaprep.studio import assistant as A
from mangaprep.studio import settings as S
from mangaprep.studio.jobs import _remap_rotate_page, preview_sample
from mangaprep.studio.server import serve
from mangaprep.studio.workspace import Workspace, safe_name


def _scan(path: Path, seed: int = 0) -> None:
    """A page with panel borders lying on a white lid."""
    rng = np.random.default_rng(seed)
    lid = np.full((900, 700, 3), 250, np.uint8)
    page = np.full((640, 450, 3), 225, np.uint8)
    page[..., 2] = 215
    for y in (60, 330):
        page[y:y + 4, 40:410] = 20
        page[y + 220:y + 224, 40:410] = 20
        page[y:y + 224, 40:44] = 20
        page[y:y + 224, 406:410] = 20
    page[100:300:12, 70:380] = 30
    page += rng.integers(0, 3, page.shape, dtype=np.uint8)
    lid[120:760, 120:570] = page
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(lid).save(path)


# --- settings -----------------------------------------------------------------------------------

def test_settings_coerce_and_config() -> None:
    s, errors = S.merge(S.defaults(), {"rotate": "270", "two_up": "on", "contrast": "9", "join": "4-5; 8-9",
                                       "edge_trim": "", "mode": "sepia"})
    assert s["rotate"] == 270 and s["two_up"] is True
    assert s["contrast"] == 2.0  # clamped to the control's range
    assert s["join"] == ["4-5", "8-9"] and s["edge_trim"] is None
    assert errors and "mode" in errors[0] and s["mode"] == "auto"
    cfg = S.to_config(s, "in", "out", ["j.png"])
    assert cfg.rotate == 270 and cfg.two_up and cfg.profile_preset == "flatbed"
    assert cfg.jacket_rotate is None and cfg.jackets == ["j.png"]
    s["jacket_rotate"] = S.coerce("jacket_rotate", "90")
    assert S.to_config(s, "in", "out", []).jacket_rotate == 90


def test_every_setting_reaches_the_config() -> None:
    fields = set(S.to_config(S.defaults(), "in", None, []).__dataclass_fields__)
    for spec in S.SETTINGS:
        if spec["key"] not in ("folder", "jacket_rotate"):
            assert spec.get("cfg", spec["key"]) in fields


def test_preview_sample() -> None:
    assert preview_sample(4, 2) == [0, 1, 2, 3]
    s = preview_sample(40, 13)
    assert 12 in s and 13 in s and len(s) <= 6 and s == sorted(s)
    assert preview_sample(41, 40)[-1] == 40
    assert _remap_rotate_page(["13:90", "2:180", "cover*:90"], [12, 13, 20]) == ["1:90", "cover*:90"]


def test_safe_name() -> None:
    assert safe_name("..\\..\\evil.png") == "evil.png"
    assert safe_name('a:b?.jpg') == "a_b_.jpg"


# --- workspace ----------------------------------------------------------------------------------

def test_import_unpacks_archives_in_order(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    vol = ws.create("Be Free v01")
    assert vol.id == "be-free-v01"
    src = tmp_path / "src"
    for i in (1, 2, 10):
        _scan(src / f"p{i}.png", i)
    with zipfile.ZipFile(tmp_path / "part2.cbz", "w") as zf:
        for i in (1, 2):
            zf.write(src / f"p{i}.png", f"x/{i}.png")
    vol.import_path("scans", str(src))
    vol.import_path("scans", str(tmp_path / "part2.cbz"))
    assert [p.name for p in vol.scans()] == ["p1.png", "p2.png", "p10.png", "part2_001.png", "part2_002.png"]
    vol.import_path("jackets", str(src / "p2.png"))
    vol.import_path("jackets", str(src / "p1.png"))
    assert [p.name for p in vol.jackets()] == ["p2.png", "p1.png"]  # the order they were added
    vol.remove("scans", ["p10.png", "../volume.json"])
    assert len(vol.scans()) == 4 and vol.meta_path.exists()
    assert ws.create("Be Free v01").id == "be-free-v01-2"


# --- server -------------------------------------------------------------------------------------

@pytest.fixture()
def studio(tmp_path: Path):
    httpd = serve(tmp_path / "ws", port=0, keys=A.KeyStore(tmp_path / "cfg"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield httpd, base
    httpd.shutdown()
    httpd.server_close()


def _call(base: str, path: str, body=None, token: str | None = None, raw: bytes | None = None,
          headers: dict | None = None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(base + path, data=data, headers=headers or {})
    if token:
        req.add_header("X-Studio-Token", token)
    with urllib.request.urlopen(req, timeout=120) as r:
        ctype = r.headers.get("Content-Type", "")
        out = r.read()
    return json.loads(out) if "json" in ctype else out


def _wait(base: str, job: dict) -> dict:
    for _ in range(600):
        job = _call(base, f"/api/job/{job['id']}")
        if job["state"] not in ("queued", "running"):
            return job
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_server_needs_token_and_local_host(studio) -> None:
    httpd, base = studio
    html = _call(base, "/")
    token = httpd.app.token
    assert token.encode() in html and b"mangaprep studio" in html
    with pytest.raises(urllib.error.HTTPError) as e:
        _call(base, "/api/volumes", {"name": "x"})
    assert e.value.code == 403
    with pytest.raises(urllib.error.HTTPError) as e:
        _call(base, "/api/state", headers={"Host": "evil.example:80"})
    assert e.value.code == 403
    assert _call(base, "/api/volumes", {"name": "x"}, token)["id"] == "x"


def test_upload_preview_and_run(studio, tmp_path: Path) -> None:
    httpd, base = studio
    tok = httpd.app.token
    vol = _call(base, "/api/volumes", {"name": "demo v01"}, tok)
    vid = vol["id"]
    for i in range(4):
        p = tmp_path / f"s{i}.png"
        _scan(p, i)
        _call(base, f"/api/vol/{vid}/upload?kind=scans&name=scan_{i + 1}.png", token=tok, raw=p.read_bytes())
    vol = _call(base, f"/api/vol/{vid}")
    assert vol["scans"] == [f"scan_{i}.png" for i in range(1, 5)]
    thumb = _call(base, f"/img/{vid}/scans/scan_1.png?w=160")
    assert thumb[:2] == b"\xff\xd8"

    r = _call(base, f"/api/vol/{vid}/settings", {"changes": {"mode": "bw", "pdf": True}}, tok)
    assert r["settings"]["mode"] == "bw" and not r["errors"]

    job = _wait(base, _call(base, f"/api/vol/{vid}/preview", {"at": 1}, tok))
    assert job["state"] == "done", job["error"]
    assert len(job["result"]["pages"]) == 4 and job["result"]["scans"] == [1, 2, 3, 4]
    page = _call(base, f"/img/{vid}/preview/{job['result']['pages'][0]}")
    with Image.open(__import__("io").BytesIO(page)) as im:
        assert im.height <= 1800 and im.width < 600  # found and cropped to the page

    job = _wait(base, _call(base, f"/api/vol/{vid}/run", {}, tok))
    assert job["state"] == "done", job["error"]
    lib = Path(httpd.app.ws.library)
    assert sorted(p.name for p in lib.iterdir()) == ["demo v01.cbz", "demo v01.pdf"]
    with zipfile.ZipFile(lib / "demo v01.cbz") as zf:
        assert zf.namelist() == [f"page_{i:04d}.png" for i in range(1, 5)]


def test_ask_applies_claudes_changes(studio, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    anthropic = pytest.importorskip("anthropic")
    httpd, base = studio
    tok = httpd.app.token
    vid = _call(base, "/api/volumes", {"name": "ask"}, tok)["id"]
    p = tmp_path / "s.png"
    _scan(p)
    _call(base, f"/api/vol/{vid}/upload?kind=scans&name=a.png", token=tok, raw=p.read_bytes())
    seen = {}

    class FakeMessages:
        def create(self, **kw):
            seen.update(kw)
            text = json.dumps({"reply": "the pages lie sideways, so I turned them.",
                               "changes": [{"key": "rotate", "value": "270"}, {"key": "contrast", "value": "lots"}],
                               "action": "preview"})
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)],
                                   usage=SimpleNamespace(input_tokens=10, output_tokens=5))

    class FakeClient:
        def __init__(self, **kw):
            seen["client"] = kw
            self.beta = SimpleNamespace(messages=FakeMessages())

    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    _call(base, "/api/claude/key", {"key": "sk-test"}, tok)
    r = _call(base, f"/api/vol/{vid}/ask", {"message": "sideways scans", "look": True}, tok)
    assert r["changed"] == {"rotate": 270} and r["action"] == "preview"
    assert r["errors"] and "contrast" in r["errors"][0]
    assert seen["client"] == {"api_key": "sk-test"}
    assert seen["model"] == A.MODEL and seen["output_config"]["format"]["type"] == "json_schema"
    content = seen["messages"][-1]["content"]
    assert any(b["type"] == "image" for b in content) and content[-1]["text"] == "sideways scans"
    vol = _call(base, f"/api/vol/{vid}")
    assert vol["settings"]["rotate"] == 270
    assert [m["role"] for m in vol["chat"]] == ["user", "assistant"]
    # the next message carries the conversation so far, as text
    _call(base, f"/api/vol/{vid}/ask", {"message": "thanks", "look": False}, tok)
    assert [m["role"] for m in seen["messages"]] == ["user", "assistant", "user"]
    assert not any(b["type"] == "image" for b in seen["messages"][-1]["content"])


def test_ask_without_key_says_so(studio, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ANTHROPIC_PROFILE", "mangaprep-test-no-such-profile")
    httpd, base = studio
    tok = httpd.app.token
    vid = _call(base, "/api/volumes", {"name": "nokey"}, tok)["id"]
    with pytest.raises(urllib.error.HTTPError) as e:
        _call(base, f"/api/vol/{vid}/ask", {"message": "hi", "look": False}, tok)
    assert e.value.code == 502
    assert "key" in json.loads(e.value.read())["error"]
