from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from mangaprep.viewer import app as view_app
from mangaprep.viewer.library import Library, parse_name
from mangaprep.viewer.server import serve


def _img(path: Path, w: int = 70, h: int = 100, fmt: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((h, w, 3), 240, np.uint8)
    arr[10:20, 10:60] = 20
    Image.fromarray(arr).save(path, format=fmt)


@pytest.fixture()
def library_dir(tmp_path: Path) -> Path:
    root = tmp_path / "lib"
    for v in (1, 2, 10):
        for p in range(3):
            _img(root / f"be-free-v{v:02d}" / f"page_{p + 1:04d}.png")
    _img(root / "be-free-v01" / "debug" / "debug_0001.jpg")  # mangaprep debug: not a volume
    for p in range(2):
        _img(root / "Other Series" / "03" / f"{p + 1}.jpg")
    _img(root / "Other Series" / "03" / "wide.png", w=200, h=100)
    with zipfile.ZipFile(root / "be-free-v03.cbz", "w") as zf:
        for p in range(2):
            src = tmp_path / f"z{p}.png"
            _img(src)
            zf.write(src, f"pages/{p + 1}.png")
    _img(root / "oneshot" / "a.tif", fmt="TIFF")
    return root


@pytest.mark.parametrize("stem,parent,expected", [
    ("be-free-v01", "x", ("be-free", 1.0, "Volume 1")),
    ("Be Free Vol. 12", "x", ("Be Free", 12.0, "Volume 12")),
    ("v03", "My Manga", ("My Manga", 3.0, "Volume 3")),
    ("03", "My Manga", ("My Manga", 3.0, "Volume 3")),
    ("series_ch_5", "x", ("series", 5.0, "Chapter 5")),
    ("oneshot", "x", ("oneshot", None, "oneshot")),
    ("Monogatari - LN 01 - Bakemonogatari Part 1", "x", ("Monogatari", 1.0, "Volume 1")),
])
def test_parse_name(stem: str, parent: str, expected: tuple) -> None:
    assert parse_name(stem, parent) == expected


def test_pdf_shows_every_page(tmp_path: Path) -> None:
    """Text pages are rendered; a full-page scan is served as its embedded image."""
    pymupdf = pytest.importorskip("pymupdf")
    scan = tmp_path / "scan.jpg"
    _img(scan, w=140, h=200, fmt="JPEG")
    pdf = tmp_path / "novel-v01.pdf"
    doc = pymupdf.open()
    for n in range(3):  # three text pages
        doc.new_page(width=300, height=400).insert_text((40, 60), f"chapter text {n}")
    page = doc.new_page(width=140 * 2, height=200 * 2)  # one scanned page, image fills it
    page.insert_image(page.rect, filename=str(scan))
    doc.save(pdf)
    doc.close()

    lib = Library([pdf])
    lib.scan()
    vol = next(iter(lib.volumes.values()))
    assert len(vol.pages) == 4
    sizes = lib.page_sizes(vol)
    assert [p[0] for p in vol.plans] == ["render", "render", "render", "image"]
    assert sizes[3] == (140, 200)
    assert sizes[0][1] / sizes[0][0] == pytest.approx(400 / 300, rel=0.01)
    data, ext = lib.page_bytes(vol, 0)
    assert ext == ".png"
    with Image.open(__import__("io").BytesIO(data)) as im:
        assert im.size == sizes[0]
    data, ext = lib.page_bytes(vol, 3)
    assert ext == ".jpg" and data == scan.read_bytes()


def test_default_roots_prefers_scans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mangaprep.viewer import default_roots

    monkeypatch.chdir(tmp_path)
    assert default_roots() == [Path(".")]
    (tmp_path / "scans").mkdir()
    assert default_roots() == [Path("scans")]


def test_library_groups_series_and_skips_debug(library_dir: Path) -> None:
    lib = Library([library_dir])
    lib.scan()
    by_title = {s.title: s for s in lib.series}
    assert set(by_title) == {"Be Free", "Other Series", "Oneshot"}
    bf = by_title["Be Free"]
    assert [v.title for v in bf.volumes] == ["Volume 1", "Volume 2", "Volume 3", "Volume 10"]
    assert [v.kind for v in bf.volumes] == ["dir", "dir", "zip", "dir"]
    assert len(bf.volumes[0].pages) == 3  # debug/ images are not pages
    assert by_title["Other Series"].volumes[0].title == "Volume 3"
    assert by_title["Oneshot"].volumes[0].title == "Oneshot"
    # Rescans keep ids stable.
    ids = sorted(lib.volumes)
    lib.scan()
    assert sorted(lib.volumes) == ids


@pytest.fixture()
def server(library_dir: Path):
    httpd = serve([library_dir], port=0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _get(url: str, headers: dict | None = None):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}))


def _status(url: str) -> int:
    try:
        return _get(url).status
    except urllib.error.HTTPError as e:
        return e.code


def test_server_api_pages_and_thumbs(server: str, library_dir: Path) -> None:
    r = _get(server + "/")
    assert r.status == 200 and b"mangaprep" in r.read()
    lib = json.load(_get(server + "/api/library"))
    bf = next(s for s in lib["series"] if s["title"] == "Be Free")
    v1, v2 = bf["volumes"][0], bf["volumes"][1]
    vol = json.load(_get(f"{server}/api/volume/{v1['id']}"))
    assert vol["pages"] == 3 and vol["sizes"] == [[70, 100]] * 3
    assert vol["prev"] is None and vol["next"] == v2["id"]
    page = _get(f"{server}/page/{v1['id']}/0")
    assert page.headers["Content-Type"] == "image/png"
    assert page.read() == (library_dir / "be-free-v01" / "page_0001.png").read_bytes()
    th = _get(f"{server}/thumb/{v1['id']}/0?w=300")
    assert th.headers["Content-Type"] == "image/jpeg"
    # Unchanged pages revalidate cheaply.
    etag = page.headers["ETag"]
    try:
        status = _get(f"{server}/page/{v1['id']}/0", {"If-None-Match": etag}).status
    except urllib.error.HTTPError as e:
        status = e.code
    assert status == 304
    # Pages inside a .cbz and wide pages report their real size.
    cbz = next(v for v in bf["volumes"] if v["kind"] == "zip")
    assert _get(f"{server}/page/{cbz['id']}/1").headers["Content-Type"] == "image/png"
    other = json.load(_get(server + "/api/volume/" + next(
        s for s in lib["series"] if s["title"] == "Other Series")["volumes"][0]["id"]))
    assert [200, 100] in other["sizes"]
    # TIFF is converted for the browser.
    tif = next(s for s in lib["series"] if s["title"] == "Oneshot")["volumes"][0]
    assert _get(f"{server}/page/{tif['id']}/0").headers["Content-Type"] == "image/png"


@pytest.mark.parametrize("path", [
    "/page/nope/0", "/page/{vid}/3", "/page/{vid}/-1", "/page/{vid}/x",
    "/api/volume/nope", "/../../etc/passwd", "/page/..%2F..%2Fetc%2Fpasswd/0", "/static/index.html",
])
def test_server_rejects_unknown_and_traversal(server: str, path: str) -> None:
    lib = json.load(_get(server + "/api/library"))
    vid = lib["series"][0]["volumes"][0]["id"]
    assert _status(server + path.format(vid=vid)) == 404


def test_view_cli_help() -> None:
    res = CliRunner().invoke(view_app, ["--help"])
    assert res.exit_code == 0
    assert "--no-browser" in res.stdout


def test_main_cli_view_opens_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mangaprep.viewer as viewer
    from mangaprep.cli import app as main_app

    inp = tmp_path / "inp"
    for i in range(2):
        _img(inp / f"p{i}.png", w=220, h=300)
    seen: list = []
    monkeypatch.setattr(viewer, "launch", lambda roots, **kw: seen.append(roots))
    out = tmp_path / "book.cbz"
    res = CliRunner().invoke(main_app, [str(inp), "-o", str(out), "--cbz", "--view", "--workers", "1"])
    assert res.exit_code == 0, res.output
    assert seen == [[out]]
