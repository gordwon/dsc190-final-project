# mangaprep

mangaprep cleans raw manga scans. It finds each page on the scanner glass,
straightens it, evens out paper tone across a volume, joins two-page spreads
back into one image, trims dust jackets, and packages the result as a folder,
.cbz, or .pdf. A built-in viewer (`mangaprep-view`) lets you check the result
in your browser.

It is built for flatbed and printer scanners (`--profile flatbed`, the
default). Small pages can sit anywhere on the glass, even sideways in a
corner: the page is found against the lid, straightened by its panel borders,
and cropped tight. Phone photos work too, with `--profile phone`. See
[the docs](docs/index.md#scanning) for scanning tips, and the
[tutorial](docs/tutorial.md) for a step-by-step walkthrough.

## Examples

Every example below is a real flatbed scan of an aged volume (600 dpi, white
lid, one page per scan), processed in a single command:

```bash
mangaprep be-free-v01_p001-028.pdf --rotate 270 --split-spreads --join-spreads \
  --jacket be-free-v01_jacket-outside.pdf --jacket be-free-v01_jacket-inside.pdf \
  --cbz --pdf -o be-free-v01
```

### Two-page spreads, joined

A spread printed across two facing pages has to be scanned one page at a time,
because the book won't lie flat across the glass. With `--join-spreads`,
mangaprep spots facing pages whose art runs into the binding on both sides,
and puts them back together as one wide page in right-to-left order.

**As scanned:** two separate flatbed scans, each page sideways in a corner.

![Two flatbed scans, one per half of the spread](docs/img/spread_flatbed_before.jpg)

**After:** one page, upright, cleaned, and joined at the binding.

![The same spread joined into one page](docs/img/spread_joined.jpg)

Only facing pages (2-3, 4-5, ...) are considered, so the front and back of one
sheet are never joined. Use `--join 4-5` or `--no-join 4-5` to override
detection, and `--join-parity odd` for books whose facing pairs start on odd
pages.

### Two pages per scan

Loose sheets can go on the glass two at a time, side by side with a strip of
lid between them, to halve the number of scans. With `--two-up`, mangaprep
cuts each scan between the two pages and handles each one exactly like a
one-page scan: found against the lid, straightened, cropped, and cleaned.
Speed and output match scanning each page on its own.

```bash
mangaprep two-up.pdf --rotate 270 --two-up --cbz -o volume
```

Flip both sheets together, so one scan holds pages that are two apart and the
next holds their backs: scan 1 = pages 1 and 3, scan 2 = pages 2 and 4, scan 3
= pages 5 and 7, and so on. mangaprep puts them back in page order. The left
page (after `--rotate`) comes first; use `--two-up-first right` if you put
the earlier page on the right, and `--two-up-order sequential` if each scan
holds two consecutive pages instead. Keep both pages fully on the glass:
anything past the edge of the glass is not scanned.

### Pages in the corner of the glass

A small page laid sideways in the corner of a letter-size scan, with the white
lid around it. mangaprep finds the page against the lid, turns it upright with
`--rotate 270`, straightens it, and crops it tight. Yellowed paper becomes
white, ink becomes deep black, and screentones are kept. Paper color is
measured from the page, not the lid.

| As scanned | After |
|---|---|
| ![Page sideways in the corner of a flatbed scan](docs/img/flatbed_before.jpg) | ![Same page found, upright, deskewed and cleaned](docs/img/flatbed_after.jpg) |
| ![Action page sideways in the corner of a flatbed scan](docs/img/flatbed2_before.jpg) | ![Action page upright and cleaned](docs/img/flatbed2_after.jpg) |

The print on old pages is often slightly rotated relative to the paper, so the
angle comes from the panel borders, which are what must look straight:

![Panel border before and after deskew](docs/img/flatbed_deskew.jpg)

### Dust jackets

A glossy white jacket on a white lid is hard to tell apart from the lid by
color. With `--jacket`, mangaprep finds the jacket by its outline, straightens
it, and trims it with no lid left at any edge. The jackets go at the front of
the volume, led by the front cover, which is cut out of the jacket at its
spine (`--no-cover` to skip that).

| As scanned | Front cover |
|---|---|
| ![Outside jacket on the flatbed, sideways](docs/img/jacket_flatbed_before.jpg) | ![Front cover cut from the jacket](docs/img/cover_flatbed_after.jpg) |

![The full outside jacket, trimmed and upright](docs/img/jacket_flatbed_after.jpg)

### Phone photos

Phone photos of pages work with `--profile phone`: the same paper and ink
cleanup, with color kept on color pages.

| Before | After |
|---|---|
| ![B&W phone photo before](docs/img/bw_before.jpg) | ![B&W phone photo after](docs/img/bw_after.jpg) |
| ![Color cover phone photo before](docs/img/cover_before.jpg) | ![Color cover phone photo after](docs/img/cover_after.jpg) |

## Usage

Install from GitHub:

```bash
uv add "git+https://github.com/gordwon/dsc190-final-project.git"
```

Run without adding to a project:

```bash
uvx --from git+https://github.com/gordwon/dsc190-final-project.git mangaprep --help
```

Clean a flatbed volume where each page lies sideways in a corner of the glass:

```bash
mangaprep volume.pdf --rotate 270 --split-spreads -o volume_out
```

Add the dust jackets at the front and join two-page spreads:

```bash
mangaprep volume.pdf --rotate 270 --split-spreads --join-spreads \
  --jacket jacket-outside.pdf --jacket jacket-inside.pdf --cbz --pdf -o volume
```

Clean a raw B&W volume into a .cbz:

```bash
mangaprep raw_volume/ -o clean.cbz --cbz --mode bw --split-spreads
```

Tune on a 5-page sample first with dry-run and debug-vis:

```bash
mkdir -p sample_pages
cp raw_volume/page_0001.png raw_volume/page_0002.png raw_volume/page_0003.png raw_volume/page_0004.png raw_volume/page_0005.png sample_pages/
mangaprep sample_pages/ --dry-run
mangaprep sample_pages/ -o sample_out --debug-vis
# inspect sample_out/debug/, then adjust --padding, --gamma, --exclude as needed
```

Mixed volume with B&W chapters and color pages:

```bash
mangaprep mixed_volume/ -o mixed_out --mode auto --exclude cover*.png --exclude 1
```

`--mode auto` classifies pages after neutralizing paper tint and keeps B/W and
color normalization profiles separate. Use `--exclude` for covers or inserts so
they do not affect consensus crop.

Key options: `--paper-white` (target paper white), `--contrast` (B/W S-curve),
`--saturation` (color chroma multiplier), `--whiten/--no-whiten` (neutral
paper snap), `--edge-trim` (safety trim percent), `--no-page-detect`
(skip finding the page against the lid), `--rotate-page PAGE:DEG`
(per-page clockwise rotation; e.g. a page whose text reads top-to-bottom was
rotated 90° clockwise and needs `270`), `--jacket FILE` (dust jacket or
cover scan placed before the pages; repeat, outside first), `--jacket-rotate`,
`--cover/--no-cover` (cut the front cover out of the first jacket),
`--join-spreads` (join facing pages that bleed into the binding),
`--dewarp` (flatten pages curled at the binding and undo phone-photo
perspective, from the page outline; off by default), `--join 4-5`
and `--no-join 4-5` (force or block a join), `--join-parity even|odd|any`,
`--two-up` (two pages side by side on each scan), `--two-up-first left|right`,
`--two-up-order interleave|sequential`.
PDFs of right-to-left books are marked right to left, so two-page views in PDF
readers show spreads in the right order.

## Studio: an app with Claude to help

`mangaprep-studio` puts mangaprep in a small app that opens in your browser,
with the same look as the viewer. Drop in a volume's scans (images, PDFs or
.cbz), set options with clicks instead of flags, preview a few sample pages,
and process the whole volume into a .cbz, .pdf or folder. Claude can help:
ask it to pick settings from your scans, check the preview for bad crops or
tilted pages, or just say what you want ("two pages per scan, sideways, join
the spreads and make a cbz"). It changes the settings itself, shows what it
changed, and runs a preview.

```bash
uv tool install "mangaprep[studio] @ git+https://github.com/gordwon/dsc190-final-project.git"
mangaprep-studio                 # opens http://localhost:8191
```

![The studio: scans, preview, settings and Claude](docs/img/studio.jpg)

- **Volumes** live in `~/mangaprep-studio` (or the folder you pass). Each
  keeps its scans, jackets, settings and chat, so you can stop and pick up
  later. Finished files go to `~/mangaprep-studio/library`.
- **Scans:** drop files on the page, or paste a path such as
  `C:\scans\volume01.pdf` to copy it in without uploading. PDFs and .cbz
  files are unpacked into pages. Dust jackets have their own box; the first
  one is the outside.
- **Preview** runs the current settings on up to six scans (the one you
  clicked, the next one, and a few spread through the volume), in seconds.
  Click a page to see it large beside its raw scan.
- **Settings** are every mangaprep option, grouped as scans, pages, crop,
  tone, jackets and export. Hover a setting to see what it does.
- **Process** runs the whole volume with a progress bar, then *open in the
  viewer* shows the result in `mangaprep-view`, which the studio starts
  alongside it.
- **Claude** needs your own API key from
  [console.anthropic.com](https://console.anthropic.com): paste it on the
  studio's home page (it is saved on this computer only, in
  `%APPDATA%\mangaprep` on Windows) or set `ANTHROPIC_API_KEY`. It uses
  Claude Opus 5.5. Each message costs a little on your API account, more
  when Claude looks at pages (a few scans and up to four preview pages,
  shrunk to 1280 px); untick *show claude the pages* for a plain question.
  Everything else works without a key.

The studio only answers this computer (`localhost`), and changes need a
token that is written into the page, so other websites can't use it.

## Check your volumes

`mangaprep-view` opens a plain viewer in your browser for checking how
processed pages look. It reads anything mangaprep writes: output folders,
`.cbz` files and `.pdf` files, or a folder that holds many of them. It runs
locally (nothing is uploaded) and needs no extra dependencies.

```bash
mangaprep-view library/                         # a whole library
mangaprep raw/ -o volume01.cbz --cbz --view     # process, then check
```

![Every page of a volume as a thumbnail](docs/img/viewer_volume.jpg)

- **Library:** every volume listed by file name, grouped into series by name
  (`be-free-v01`, `be-free-v02.cbz` → *be free*), with pages read and type.
  The list is rescanned each time the page loads.
- **Volume page:** every page as a numbered thumbnail, so a bad crop or a
  missed page stands out. Click one to open it.
- **Reader:** single page, double page, or strip (every page in one column
  you scroll through). In strip, every page of the volume is fetched as soon as it
  opens, nearest pages first, with a progress line under the bar, so nothing
  loads as you scroll (`preload: near` in the bar, or `P`, goes back to
  loading pages as they come near). Right to left by default (switch to left to right for
  western comics). In double layout the first page stands alone, and wide
  pages such as unsplit spreads or jackets get the whole screen. Fit height,
  fit width, or original size. In fit height, pages of the volume's usual shape
  all get the same width, so small differences in how each scan was cropped
  don't make the page edges shift as you read. Pages have a thin grey edge so
  crops are easy to judge (`O` turns it off).

![A joined two-page spread in the reader](docs/img/viewer_reader.jpg)

| Key | Action |
|---|---|
| `←` `→`, or *prev* / *next* in the bar | Turn the page (follows the reading direction); clicking a page does nothing |
| `Space` / `Shift+Space` | Scroll down / up; the *scroll* slider sets how far (10–100% of the screen) |
| `Home` `End` | First / last page |
| `M` `D` `W` | Cycle layout / direction / fit |
| `+` `-` `0` | Zoom in / out / back to 100%; the *zoom* slider goes from 25% to 400% of the fit |
| `Q` | Quality: screen / full (the original scans, for zooming in) |
| `O` | Outlines around pages on / off |
| `B` | Bookmark the page you are on, or remove the bookmark (*progress: bookmark*) |
| `Esc` | Back to the volume page |

**Reading progress.** Each volume in the library starts with how many of its
pages you have read (`34 / 210`); click the count to carry on where you were.
Double-click it, or the page number in the reader, to mark the whole volume
read; double-click again to undo that.
The *progress* setting, in the library and the reader, picks how pages are
counted. *Automatic* counts every page that has been on screen. *Bookmark*
counts nothing until you press *bookmark this page* (or `B`), then counts the
pages up to that one. The two are kept separately, so switching loses nothing,
and the volume page can clear either. Progress is stored in your browser, for
the address the viewer runs at, so a different browser or `--port` starts fresh.

With no path, `mangaprep-view` opens `scans/` if the current folder has one,
and the current folder otherwise. PDFs show every page: scanned pages as their
original images, and text pages (light novels, for example) rendered as they
look.

Pages are sent at the size they are shown on your screen, as high-quality
JPEGs, and the next few are prepared and decoded ahead, so turning a page is
instant. The *zoom* slider fetches sharper copies as you zoom in, but the
browser's own zoom (pinching) can show less detail, so switch *quality* to *full*
(`Q`) to see the untouched scans at full resolution in any fit, with
text-only PDF pages rendered at 300 dpi. Full pages are larger, so they load
a little slower. Fit *original* always shows the untouched file. Prepared pages are
kept in `~/.cache/mangaprep/pages` (at most 1 GB, oldest removed first) so
volumes you have opened before load instantly after a restart; delete the
folder any time.

Options: `--port` (default 8190), `--no-browser`, `--host` (keep the default
`127.0.0.1` unless you mean to share the library on your network). PDFs need
the `pdf` extra.
