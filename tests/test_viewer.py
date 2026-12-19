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
    # full quality: text pages are rendered sharper (300 dpi), scans are still the stored image
    data, ext = lib.page_bytes(vol, 0, full=True)
    with Image.open(__import__("io").BytesIO(data)) as im:
        assert im.size[0] == pytest.approx(300 * 300 / 72, abs=2) and im.size[0] > sizes[0][0]
    data, ext = lib.page_bytes(vol, 3, full=True)
    assert ext == ".jpg" and data == scan.read_bytes()


def test_default_roots_prefers_scans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mangaprep.viewer import default_roots

    monkeypatch.chdir(tmp_path)
    assert default_roots() == [Path(".")]
    (tmp_path / "scans").mkdir()
    assert default_roots() == [Path("scans")]


def test_default_roots_opens_only_clean_builds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mangaprep.viewer import default_roots

    monkeypatch.chdir(tmp_path)
    for d in ("scans/manga/manga-v01", "scans/manga/clean", "scans/manga/pdf",
              "scans/manga/superseded", "scans/novel"):
        (tmp_path / d).mkdir(parents=True)
    assert default_roots() == [Path("scans/manga/clean"), Path("scans/novel")]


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


def test_display_pages_are_screen_sized_jpegs(server: str) -> None:
    """?w= gives a JPEG at most that wide (rounded up to a step, never enlarged); with the
    volume's version in the URL the browser may keep it for good."""
    import io

    lib = json.load(_get(server + "/api/library"))
    other = next(s for s in lib["series"] if s["title"] == "Other Series")["volumes"][0]
    vol = json.load(_get(f"{server}/api/volume/{other['id']}"))
    wide = vol["sizes"].index([200, 100])
    r = _get(f"{server}/page/{other['id']}/{wide}?w=100&v={vol['v']}")
    assert r.headers["Content-Type"] == "image/jpeg"
    assert "immutable" in r.headers["Cache-Control"]
    with Image.open(io.BytesIO(r.read())) as im:
        assert im.format == "JPEG" and im.size == (128, 64)  # 100 rounds up to the 128 step
    r = _get(f"{server}/page/{other['id']}/{wide}?w=4000")  # never enlarged; unversioned: revalidate
    assert r.headers["Cache-Control"] == "no-cache"
    with Image.open(io.BytesIO(r.read())) as im:
        assert im.size == (200, 100)
    # the same page again comes from the cache, byte for byte
    a = _get(f"{server}/page/{other['id']}/{wide}?w=100").read()
    assert a == _get(f"{server}/page/{other['id']}/{wide}?w=100").read()


def test_full_quality_pages_are_the_original_files(server: str, library_dir: Path) -> None:
    lib = json.load(_get(server + "/api/library"))
    other = next(s for s in lib["series"] if s["title"] == "Other Series")["volumes"][0]
    vol = json.load(_get(f"{server}/api/volume/{other['id']}"))
    r = _get(f"{server}/page/{other['id']}/0?full=1&v={vol['v']}")
    assert r.read() == (library_dir / "Other Series" / "03" / "1.jpg").read_bytes()
    assert "immutable" in r.headers["Cache-Control"]
    assert r.headers["ETag"] != _get(f"{server}/page/{other['id']}/0").headers["ETag"]


def test_display_handles_every_pdf_page_kind(tmp_path: Path) -> None:
    """Rendered text pages, embedded JPEG scans and embedded PNG (flate) scans all come out at
    the asked-for width."""
    import io

    pymupdf = pytest.importorskip("pymupdf")
    from mangaprep.viewer.server import make_display

    jpg, png = tmp_path / "scan.jpg", tmp_path / "scan.png"
    _img(jpg, w=700, h=1000, fmt="JPEG")
    _img(png, w=700, h=1000, fmt="PNG")
    pdf = tmp_path / "mixed-v01.pdf"
    doc = pymupdf.open()
    doc.new_page(width=300, height=400).insert_text((40, 60), "text")
    for src in (jpg, png):
        page = doc.new_page(width=350, height=500)
        page.insert_image(page.rect, filename=str(src))
    doc.save(pdf)
    doc.close()
    lib = Library([pdf])
    lib.scan()
    vol = next(iter(lib.volumes.values()))
    lib.page_sizes(vol)
    assert [p[0] for p in vol.plans] == ["render", "image", "image"]
    for n in range(3):
        body = make_display(lib.page_image(vol, n, 256), 256)
        with Image.open(io.BytesIO(body)) as im:
            assert im.format == "JPEG" and im.width == 256
    # the PNG scan is decoded outside PyMuPDF (its lock), and must give exactly PyMuPDF's pixels
    doc = pymupdf.open(pdf)
    pix = pymupdf.Pixmap(doc, vol.plans[2][1])
    ref = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    doc.close()
    assert np.array_equal(np.asarray(lib.page_image(vol, 2, 10_000)), ref)


def test_damaged_pdf_stream_falls_back_to_pymupdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pymupdf")
    import pymupdf

    from mangaprep.viewer import library as L

    png = tmp_path / "scan.png"
    _img(png, w=70, h=100, fmt="PNG")
    pdf = tmp_path / "x-v01.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=70, height=100)
    page.insert_image(page.rect, filename=str(png))
    doc.save(pdf)
    doc.close()
    lib = Library([pdf])
    lib.scan()
    vol = next(iter(lib.volumes.values()))
    lib.page_sizes(vol)
    good = np.asarray(lib.page_image(vol, 0, 1000))
    for broken in [("pixels", b"not zlib", "RGB", (70, 100)), ("encoded", b"\x89PNG\r\n\x1a\nbroken", "RGB", (70, 100))]:
        monkeypatch.setattr(L, "_stored_image", lambda *a, b=broken: b)
        assert np.array_equal(np.asarray(lib.page_image(vol, 0, 1000)), good)


def test_exif_turned_pages_are_shown_turned(tmp_path: Path) -> None:
    """A JPEG with EXIF orientation 6 (turned 90°) is sized and shown the way a browser shows it."""
    root = tmp_path / "lib" / "photos-v01"
    root.mkdir(parents=True)
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("L", (200, 100), 255).save(root / "1.jpg", exif=exif)
    lib = Library([tmp_path / "lib"])
    lib.scan()
    vol = next(iter(lib.volumes.values()))
    assert lib.page_sizes(vol) == [(100, 200)]
    assert lib.page_image(vol, 0, 50).size[0] < lib.page_image(vol, 0, 50).size[1]


def test_folder_version_follows_page_files(tmp_path: Path) -> None:
    """Re-processing a volume rewrites its pages in place, which leaves the folder's own time
    alone: the volume's version must still change, or stale pages would be shown and cached."""
    import os
    import time as _time

    root = tmp_path / "lib"
    _img(root / "be-free-v01" / "1.png")
    lib = Library([root])
    lib.scan()
    before = next(iter(lib.volumes.values())).mtime
    folder_time = (root / "be-free-v01").stat().st_mtime
    _img(root / "be-free-v01" / "1.png", w=80)  # same name, new content
    later = _time.time() + 5
    os.utime(root / "be-free-v01" / "1.png", (later, later))
    os.utime(root / "be-free-v01", (folder_time, folder_time))  # folder time unchanged
    lib.scan()
    vol = next(iter(lib.volumes.values()))
    assert vol.mtime > before and lib.page_sizes(vol) == [(80, 100)]


@pytest.mark.parametrize("w,expected", [("100", 128), ("128", 128), ("0", 0), ("", 0), (None, 0),
                                        ("²", 0), ("9" * 5000, 0), ("99999", 4096), ("-5", 0)])
def test_display_width_parsing(w, expected) -> None:
    from mangaprep.viewer.server import display_width

    assert display_width(w) == expected


def test_pdf_flate_image_wrapped_as_png_is_exact() -> None:
    """Flate data with PNG predictors is a PNG's image data: wrapping it must decode exactly,
    for grey and colour, across every PNG row filter."""
    import io
    import zlib

    from mangaprep.viewer.library import _png

    rng = np.random.default_rng(0)
    for colors in (1, 3):
        arr = rng.integers(0, 256, (37, 53, colors), np.uint8).squeeze()
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, "PNG", optimize=False)
        # pull the IDAT data back out of a real PNG (all filter types are used by Pillow's encoder)
        data, pos, idat = buf.getvalue(), 8, b""
        while pos < len(data):
            n = int.from_bytes(data[pos:pos + 4], "big")
            if data[pos + 4:pos + 8] == b"IDAT":
                idat += data[pos + 8:pos + 8 + n]
            pos += 12 + n
        assert zlib.decompress(idat)  # well-formed
        with Image.open(io.BytesIO(_png(53, 37, colors, idat))) as im:
            assert np.array_equal(np.asarray(im), arr)


@pytest.mark.parametrize("mode", ["1", "L", "LA", "P", "RGB", "RGBA", "CMYK", "I;16"])
def test_display_any_image_mode(mode: str) -> None:
    import io

    from mangaprep.viewer.server import make_display

    im = Image.new(mode, (300, 400))
    with Image.open(io.BytesIO(make_display(im, 128))) as out:
        assert out.size == (128, 171) and out.mode in ("L", "RGB")


def test_disk_cache_survives_restart(library_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mangaprep.viewer.server import DisplayPages

    lib = Library([library_dir])
    lib.scan()
    vol = next(v for v in lib.volumes.values() if v.kind == "dir")
    first = DisplayPages(lib, tmp_path / "cache").get(vol, 0, 128)
    # a new server (fresh memory) finds it on disk without making it again
    monkeypatch.setattr(lib, "page_image", lambda *a: pytest.fail("page made again"))
    assert DisplayPages(lib, tmp_path / "cache").get(vol, 0, 128) == first


def test_disk_cache_prunes_oldest(tmp_path: Path) -> None:
    import os
    import time as _time

    from mangaprep.viewer.server import DiskCache

    cache = DiskCache(tmp_path / "c", max_bytes=10_000)
    for k in range(5):  # written directly, so no background prune runs meanwhile
        cache._path(("k", k)).write_bytes(b"x" * 3000)
        os.utime(cache._path(("k", k)), (_time.time() + k, _time.time() + k))  # k=0 oldest
    cache.prune()
    left = [k for k in range(5) if cache.get(("k", k)) is not None]
    assert left == [3, 4] and sum(f.stat().st_size for f in (tmp_path / "c").iterdir()) <= 8000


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
