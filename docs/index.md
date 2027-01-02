---
description: "Turn raw manga scans into clean, straight, ready-to-read volumes (.cbz or .pdf), and read them in a built-in browser viewer."
---

# mangaprep

**Turn raw manga scans into clean, straight, ready-to-read volumes (`.cbz` or `.pdf`), and read them in a built-in browser viewer.**

mangaprep cleans raw manga scans. Raw scans often have scanner beds, skew,
uneven paper tone, and inconsistent page sizes; mangaprep automates cleanup,
joins two-page spreads scanned one page at a time back into one image, trims
dust jackets, and repackages the result as a folder, `.cbz`, or `.pdf`. It is
built for flatbed scanners, with one or two pages per scan. A built-in viewer
shows the result in your browser and keeps track of what you have read.

![A two-page spread, scanned as two flatbed scans and joined by mangaprep](img/spread_joined.jpg)

**New here? Start with the [tutorial](tutorial.md).**

Repository: <https://github.com/gordwon/mangaprep>

## Install

```bash
uv add "mangaprep[pdf] @ git+https://github.com/gordwon/mangaprep.git"
```

Run without adding to a project:

```bash
uvx --from "mangaprep[pdf] @ git+https://github.com/gordwon/mangaprep.git" mangaprep --help
```

The `[pdf]` part adds PyMuPDF, which reading PDFs needs. Leave it out if you
only use images and `.cbz` files. Run `mangaprep-view` the same way.

The commands below are written for bash, where `\` continues a line. In
Windows PowerShell, put the command on one line or end each line with a
backtick (`` ` ``) instead.

## Usage

Clean a flatbed volume (pages sideways in a corner of the glass), put the dust
jackets at the front, and join two-page spreads:

```bash
mangaprep volume.pdf --rotate 270 --split-spreads --join-spreads \
  --jacket jacket-outside.pdf --jacket jacket-inside.pdf --cbz --pdf -o volume
```

Clean a volume of loose sheets scanned two pages at a time:

```bash
mangaprep two-up.pdf --rotate 270 --two-up --join-spreads \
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
# Inspect sample_out/debug/, then rerun with --padding, --gamma, or --exclude.
```

Mixed volume with B&W chapters and color pages:

```bash
mangaprep mixed_volume/ -o mixed_out --mode auto --exclude cover*.png --exclude 1
```

`--mode auto` classifies pages after paper-tint neutralization and keeps B/W
and color volume profiles separate. `--exclude` removes covers/inserts from
consensus crop statistics while still processing them.

## Options

| Option | Description |
|---|---|
| `INPUT` / `--input,-i` | Folder, image, `.cbz/.zip`, or `.pdf` (PDF needs optional PyMuPDF). |
| `--output,-o` | Output folder/file. Required unless `--dry-run`. |
| `--mode {auto,bw,color}` | Normalization mode; default `auto`. |
| `--split-spreads/--no-split-spreads` | Split landscape spreads; default off. |
| `--no-split TEXT` | Never split this page. Repeatable. |
| `--spread-threshold FLOAT` | How wide a page must be, as width ÷ height, to count as a spread to split; default 1.2. |
| `--join-spreads/--no-join-spreads` | Join facing pages whose art runs into the binding into one wide page; default off. |
| `--join PAIR` / `--no-join PAIR` | Always join (`4-5`), or never join a pair (`4-5`) or page (`4`). Repeatable. |
| `--join-parity {even,odd,any}` | Which pages face each other: `even` means 2-3, 4-5, ...; default `even`. |
| `--two-up/--no-two-up` | Two pages side by side on each scan: cut them apart and put them in page order; default off. |
| `--two-up-first {left,right}` | Which page of a two-up scan comes first, after `--rotate`; default `left`. |
| `--two-up-order {interleave,sequential}` | `interleave`: pairs of scans hold pages two apart (1+3, then their backs 2+4); `sequential`: each scan holds consecutive pages (1+2); default `interleave`. |
| `--jacket FILE` | Dust jacket or cover scan (image or 1-page PDF), placed before the pages. Repeat for more, outside first. |
| `--jacket-rotate {0,90,180,270}` | Rotation for jackets; default same as `--rotate`. |
| `--cover/--no-cover` | Cut the front cover out of the first jacket and put it first; default on. |
| `--reading-order {rtl,ltr}` | Spread order; manga default `rtl`. PDFs of `rtl` books are marked right to left. |
| `--no-crop` | Disable content crop. |
| `--no-deskew` | Disable skew correction. |
| `--page-detect/--no-page-detect` | Find the page against a uniform lid or bed anywhere on the glass; default on. |
| `--dewarp/--no-dewarp` | Flatten curled pages and undo perspective, traced from the page outline against the lid, bed or table; default off. See [Curled or tilted pages](#curled-or-tilted-pages). |
| `--padding INT` | Extra crop padding in full-res px. |
| `--rotate {0,90,180,270}` | Explicit rotation before processing. |
| `--rotate-page PAGE:DEG` | Per-page clockwise rotation; repeatable. A page whose text reads top-to-bottom was rotated 90° clockwise and needs `270`. |
| `--exclude TEXT` | Exclude page index/range/glob from consensus stats. Repeatable. |
| `--max-width/--max-height` | Resize limits; never upscale. |
| `--format {png,jpg,jpeg,webp}` | Output image format. |
| `--quality INT` | JPEG/WebP quality, default 92. |
| `--cbz` / `--pdf` | Package outputs; both allowed. |
| `--paper-white INT` | Target paper white; default 255. |
| `--contrast FLOAT` | B/W S-curve strength; default 1.15. |
| `--saturation FLOAT` | Color chroma multiplier; default 1.15. |
| `--whiten/--no-whiten` | Neutralize near-neutral paper tint; default on. |
| `--edge-trim PCT` | Safety edge trim percent; default 0.5 flatbed, 1.5 phone. |
| `--gamma FLOAT` | Gamma adjustment. |
| `--threshold INT` | Optional B/W binarization; off by default to preserve screentones. |
| `--profile {flatbed,phone}` | Preset detection defaults. |
| `--workers INT` | Render workers; default `min(4,cpu_count)`. |
| `--dry-run` | Print plan/profile; write nothing. |
| `--debug-vis` | Write before/after overlays and crop/gutter diagnostics. |
| `--view` | Open the result in the viewer when done (see [Check your volumes](#check-your-volumes)). |
| `--version` | Print the version. |

## Check your volumes

`mangaprep-view` opens a plain viewer in your browser for checking how
processed pages look. It reads anything mangaprep writes: output folders,
`.cbz` files and `.pdf` files, or a folder that holds many of them. It runs
locally (nothing is uploaded) and needs no extra dependencies.

```bash
mangaprep-view library/                         # a whole library
mangaprep raw/ -o volume01.cbz --cbz --view     # process, then check
```

![Every page of a volume as a thumbnail](img/viewer_volume.jpg)

- **Library:** every volume listed by file name, grouped into series by name
  (`be-free-v01`, `be-free-v02.cbz` → *be free*), with pages read and type.
  The list is rescanned each time the page loads.
- **Volume page:** every page as a numbered thumbnail, so a bad crop or a
  missed page stands out. Click one to open it. Pages you have read are marked,
  and a link at the top continues where you stopped.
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

![A joined two-page spread in the reader](img/viewer_reader.jpg)

| Key | Action |
|---|---|
| `←` `→`, or *prev* / *next* in the bar | Turn the page (follows the reading direction); clicking a page does nothing |
| `Space` / `Shift+Space` | Scroll down / up; the *scroll* slider sets how far (10–100% of the screen) |
| `Home` `End` | First / last page |
| `M` `D` `W` | Cycle layout / direction / fit |
| `+` `-` `0` | Zoom in / out / back to 100%; the *zoom* slider goes from 25% to 400% of the fit |
| `Q` | Quality: screen / full (the original scans, for zooming in) |
| `P` | Preload: all / near (strip layout) |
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

With no path, `mangaprep-view` looks for a `scans/` folder in the current
folder and opens each series in it. If a series has a `clean` folder
(`scans/be-free/clean/`), only that is opened, so raw scans, PDF copies and older
builds next to it stay out of the library. Without `scans/`, it opens the
current folder. PDFs show every page: scanned pages as their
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

## Scanning

mangaprep is tuned for flatbed and printer scanners (`--profile flatbed`, the
default). Scan with the lid closed. A white, gray, or black lid around the page
is detected and trimmed, and small residual skew is corrected precisely.

Small pages can go anywhere on the glass. A page placed in a corner, covering
well under half of the scan and even running off the glass on two sides, is
found against the lid, deskewed, and cropped tight; paper color and spread
detection are measured on the page, not the lid. For example, sideways pages
in the corner of a letter-size scan:

```bash
mangaprep volume.pdf --rotate 270 --split-spreads -o volume_out
```

**Two-page spreads** won't lie flat across the glass, so scan each half as
its own page, like any other page, and add `--join-spreads`. mangaprep joins
facing pages whose art runs into the binding on both sides. `--dry-run` lists
the pairs it would join, so you can correct them with `--join 4-5` and
`--no-join 4-5` before the real run.

**Two pages per scan** halves the number of scans for loose sheets: put two
sheets on the glass side by side, with a strip of lid between them, and add
`--two-up`. Each scan is cut along that strip, and each half then goes through
exactly the same steps as a one-page scan, so quality and speed are the same.
Flip both sheets together: scan 1 holds pages 1 and 3, scan 2 their backs,
pages 2 and 4, and mangaprep puts them back in order (`--two-up-order
sequential` if each scan holds consecutive pages, `--two-up-first right` if
the earlier page is on the right). A scan with only one page on it is fine,
for example the last sheet of a volume. Keep both pages fully on the glass.

**Dust jackets** can be scanned flat (flaps folded in) on the white lid
and passed with `--jacket`. They are found by their outline, not their color,
so white paper on a white lid works here.

Phone scans are supported with `--profile phone`. It uses a wider safety inset
and per-page crops, since framing varies between shots. Phone scanning apps
usually straighten and crop already, so mangaprep leaves skew alone unless the
evidence is strong.

### Curled or tilted pages

Pages scanned from a bound book bend near the binding, and phone photos
taken at an angle make the page a trapezoid. Add `--dewarp` and mangaprep
flattens them from the page's outline:

```bash
mangaprep volume.pdf --rotate 270 --dewarp -o volume_out
mangaprep phone_photos/ --profile phone --dewarp -o volume_out
```

![Synthetic examples: a page curled at the binding on a scanner lid, and a phone photo at an angle on a table, each before and after --dewarp](img/dewarp_synthetic.jpg)

*Synthetic test pages, from the test suite.*

The whole outline has to be visible against the background: a lid or bed
for flatbed scans, or a darker table for phone photos. **Leave a margin of
lid around the page** when you scan for `--dewarp`. A page that runs off the
glass is missing the edge that would show its bend there, and flattening it
from the other edges alone would bend it the other way, so such a page is
deskewed as usual instead. Pages that are already flat are left to the usual
deskew too, so `--dewarp` never changes them. `--dry-run` shows what was
found per page in the `warp` column (`curl`, `persp` or `p+curl`, or `skip`
with the reason printed below the table), and `--debug-vis` draws the traced
outline.

## How It Works

mangaprep uses a two-pass design. Pass 1 downscales each page (longest side
~1400px), estimates skew, content box, spread/gutter, page mode, and tone stats,
then aggregates a volume plan with robust medians. Pass 2 applies the plan at
full resolution in deterministic order, optionally using a process pool with one
image per worker.

- **Page classification**: a page is color only if enough pixels keep strong
  chroma after subtracting the local paper tint, so unevenly yellowed B&W pages
  stay B&W.
- **Page detection**: the lid or bed is the most common flat, near-neutral
  color along the scan border; its tolerance comes from its own noise, so
  bleached paper is not mistaken for it. The page is the largest region not
  connected to that background, so dust specks on the lid never grow the crop.
  The scanner's thin dark edge strip is dropped too, so a page pushed right into
  the corner of the glass is still found by its own edges.
  Pages without a clear lid (phone shots, already-cropped pages, white paper
  on a white lid) fall back to the edge trimming below.
- **Deskew**: for a found page, the order is find page -> deskew -> tight crop.
  The printed content decides the angle, since panel borders are what must
  look straight: rows and columns are scored separately within about a degree
  of the paper-edge angle, on a tapered window so screentone and paper grain
  do not pull the estimate toward 0. Pages without strong straight lines
  (covers, title pages) use the paper edges against the lid. Print on sheets cut
  out of a book can sit more than a degree off the cut edge, so a wider range is
  searched when the first finds no clear answer. After rotation,
  the crop is the largest box inside the page, so no lid wedge shows at any
  edge; torn spine edges are tolerated. Old paste-ups are not perfectly square
  (panels on one page can differ by a few tenths of a degree), so expect
  about 0.1 deg of residual on such pages. Without a found page: projection-
  profile search over near-axis edges. Rows and columns
  must both align, so slanted panel dividers, italic logos, and striped covers
  do not count as skew. The page is rotated only on strong evidence. A page
  edge against the lid gives that evidence, and accuracy is within about 0.05°.
- **Dewarp** (`--dewarp`): the page's four edges are traced against the
  background and fitted with robust cubic splines, so tears, notches and lint
  are ignored while a bend near the binding is followed; past the fitted
  range the edges continue in a straight line, so a strong bend can't throw
  a corner off. A page with a side cut off by the edge of the scan is only
  measured (its cut side takes the direction of the opposite side, to tell a
  flat page from a distorted one) and never warped. A
  homography takes the four corners to a rectangle, which removes
  perspective exactly; a Coons patch then maps the remaining bend of the
  edges onto the rectangle's straight sides. The page is warped only when the
  outline is more than 0.5% of the page size (at least 2 px) off a rotated
  rectangle; flat pages take the plain deskew path. The panel borders of the
  flattened page still decide a final small rotation (print is often a little
  rotated on its paper), applied in the same resample. The crop is the
  largest box inside the flattened paper.
- **Edge trimming**: removes a lid, bed, or table strip only when it is uniform
  along the edge, differs from the page paper, and ends in a sharp, straight
  step. Page margins, lettering near the edge, and spine shadows are kept.
  Without a strip, only the `--edge-trim` safety inset is applied.
- **Consensus crop**: per-page content boxes converted to normalized margins;
  median/trimmed stats with outlier clamping prevent bleed/shadow pages from
  shrinking the volume.
- **Background flattening**: tiled 90th-percentile paper estimate that rejects
  ink-dominated tiles, applied as a luminance gain that never lifts dark ink.
- **Tone**: B&W pages map paper to `--paper-white` and ink near 0 with a gentle
  S-curve. The paper level comes from the brightest part of the page, so a page
  covered mostly in grey tone is not washed out. Color pages white-balance from paper-like pixels only and work in
  LAB, so saturated ink keeps its color.
- **Spread joining**: only facing pages are candidates (2-3, 4-5, ... with
  `--join-parity even`), since an odd page and the next even page are the
  front and back of one sheet. A pair is joined when both inner edges carry
  ink across at least 12% of their height (ordinary pages have a white gutter
  margin there). Each half is straightened by its top paper edge when the print
  agrees with it, and its binding side is trimmed back onto paper. The second page
  is scaled to the first's height, and the halves are shifted up or down until
  the art on both sides of the seam lines up, then cropped to the rows they share.
  Any thin white strip left at the seam is filled from the art beside it, and
  a small step in grey is blended out.
- **Jackets**: everything darker than the lid, with holes filled, gives the
  jacket's silhouette; its minimum-area rectangle gives the tilt, and after
  deskew the crop is the largest box inside the silhouette, so no lid shows.
  The front cover is cut at the spine, found as the straight, full-height
  color edge about one page width from the cover's outer edge.
- **Screentone preservation**: no harsh binarization by default; optional
  `--threshold` is explicit.

## Before / After

Real flatbed scans of an aged volume (600 dpi, white lid, one page per scan).
The [tutorial](tutorial.md) explains each step.

**Two-page spread, joined.** Two separate flatbed scans, each half sideways
in a corner:

![Two flatbed scans, one per half of the spread](img/spread_flatbed_before.jpg)

become one upright, cleaned page with `--join-spreads`:

![The same spread joined into one page](img/spread_joined.jpg)

**Pages in the corner of the glass.** mangaprep finds the page against the
lid, turns it upright with `--rotate 270`, straightens it by its panel
borders, and crops it tight. Yellowed paper becomes white, ink becomes deep
black, and screentones are kept.

| As scanned | After |
|---|---|
| ![Page sideways in the corner of a flatbed scan](img/flatbed_before.jpg) | ![Same page found, upright, deskewed and cleaned](img/flatbed_after.jpg) |
| ![Action page sideways in the corner of a flatbed scan](img/flatbed2_before.jpg) | ![Action page upright and cleaned](img/flatbed2_after.jpg) |

The print on old pages is often slightly rotated relative to the paper, so the
angle comes from the panel borders, which are what must look straight:

![Panel border before and after deskew](img/flatbed_deskew.jpg)

**Dust jacket.** A glossy white jacket on a white lid, trimmed with no lid at
any edge, with the front cover cut out at the spine (`--jacket`).

| As scanned | Front cover |
|---|---|
| ![Outside jacket on the flatbed, sideways](img/jacket_flatbed_before.jpg) | ![Front cover cut from the jacket](img/cover_flatbed_after.jpg) |

![The full outside jacket, trimmed and upright](img/jacket_flatbed_after.jpg)

**Phone photos** (`--profile phone`): the same paper and ink cleanup, with
color kept on color pages.

| Before | After |
|---|---|
| ![B&W phone photo before](img/bw_before.jpg) | ![B&W phone photo after](img/bw_after.jpg) |
| ![Color cover phone photo before](img/cover_before.jpg) | ![Color cover phone photo after](img/cover_after.jpg) |

## Limitations

- `--dewarp` works from the page outline only. It straightens the edges and
  everything between them, but cannot see depth: content right at the
  binding, where the page dips away from the glass, stays slightly
  compressed. A page whose outline isn't fully visible (running off the
  glass, already cropped, or white paper on a white lid) is not dewarped.
- Heuristic detection can need `--dry-run`/`--debug-vis` tuning.
- Not intended for already 1-bit scans or destructive binarization workflows.
- Process only scans you own and never commit commercial scans.

## GitHub Pages

This docs site is served from `docs/` at
<https://gordwon.github.io/mangaprep/>. To set it up, choose
**Settings → Pages → Build and deployment → Source: Deploy from a branch**, then
branch **main** and folder **/docs**. GitHub builds the Markdown with Jekyll on
every push to `main`; there is no workflow or `_config.yml` to maintain, and
links to `.md` files are turned into links to the built pages.
