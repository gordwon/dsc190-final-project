---
description: "Step-by-step guide to turning a raw manga scan into a clean .cbz or .pdf with mangaprep."
---

# mangaprep tutorial

[← Back to overview](index.md)

This walkthrough takes a raw scan to a clean `.cbz`. Run the commands from the
project folder with `uv run mangaprep ...`. If mangaprep is installed as a tool,
use `mangaprep ...` instead.

## What you get

These examples are real flatbed scans of an aged volume (600 dpi, white lid,
one page per scan), processed by mangaprep.

**Two-page spread.** The book won't lie flat across the glass, so the spread
was scanned as two pages, each sideways in a corner:

![Two flatbed scans, one per half of the spread](img/spread_flatbed_before.jpg)

`--join-spreads` turns them upright, cleans them and joins them at the binding,
in right-to-left order:

![The same spread joined into one page](img/spread_joined.jpg)

**B&W interior pages.** The page is found in the corner of the scan, turned
upright, straightened and cropped. The yellowed paper becomes white and the
ink becomes deep black. Screentones are kept.

| As scanned | After |
|---|---|
| ![Page sideways in the corner of a flatbed scan](img/flatbed_before.jpg) | ![Same page found, upright, deskewed and cleaned](img/flatbed_after.jpg) |
| ![Action page sideways in the corner of a flatbed scan](img/flatbed2_before.jpg) | ![Action page upright and cleaned](img/flatbed2_after.jpg) |

**Dust jacket.** The white jacket on the white lid is trimmed by its outline,
and the front cover is cut out at the spine to open the volume. The red
lettering and the rose keep their color.

| As scanned | Front cover |
|---|---|
| ![Outside jacket on the flatbed, sideways](img/jacket_flatbed_before.jpg) | ![Front cover cut from the jacket](img/cover_flatbed_after.jpg) |

![The full outside jacket, trimmed and upright](img/jacket_flatbed_after.jpg)

## 1. Scan

- **Flatbed or printer scanner (the main use).** Scan at 300–600 dpi, in
  **color** even for B&W pages, and close the lid. mangaprep detects whether
  each page is B&W or color and trims the lid around the page.
- **Two-page spreads.** Scan each half as its own page, in order. Add
  `--join-spreads` in step 4 to put them back together.
- **Two pages per scan.** Loose sheets can go two at a time: one on the left,
  one on the right (as you see the page upright), with a little lid between
  them and both fully on the glass. Put the fronts of two sheets down (pages
  1 and 3), scan, flip both in place (pages 2 and 4), scan, and repeat. Add
  `--two-up` in step 4.
- **Dust jacket.** Take it off the book and scan it flat on the lid, outside
  and inside as separate scans. Pass them with `--jacket` in step 4.
- **Phone.** A scanning app such as Adobe Scan is fine. Add `--profile phone`
  to the commands below.
- **Input** can be a folder of images (`png`, `jpg`, `tif`, `webp`, `bmp`), a
  `.cbz` or `.zip`, or a `.pdf` (PDF input needs the optional `pdf` extra).
  Pages are processed in natural filename order, so `page2` comes before
  `page10`.

## 2. Preview a few pages first

Copy around 5 pages into a folder, then:

```bash
uv run mangaprep sample/ --dry-run
```

This writes nothing. For each page it prints:

- the size
- **mode** (bw or color)
- whether it's a **spread**
- the detected **skew**
- the **trims** in pixels
- the paper color

Check that the modes are right and the trims look sensible. With
`--join-spreads`, it also lists the pairs of pages it would join. Compare them
with the book: add a spread it missed with `--join 4-5`, and block a wrong pair
with `--no-join 4-5`.

## 3. Look at the result

```bash
uv run mangaprep sample/ -o sample_out --debug-vis
```

Open `sample_out/debug/`. Each image shows the original on the left and the
processed page on the right, with its settings printed at the top:

![Debug visualization](img/debug_example.jpg)

- **green box:** final crop
- **yellow box:** a detected lid or background strip
- **orange box:** only the small safety inset was used
- **blue line:** where a spread will be split

On a flatbed scan where the page was found against the lid, the green box
hugs the page and is drawn tilted, exactly as it will be cut from the scan
after deskew. The label says `page found on lid`, the margins removed, and
whether the skew came from the printed content or the paper edges:

![Debug visualization of a page found against the lid](img/debug_flatbed.jpg)

## 4. Process the whole volume

```bash
uv run mangaprep raw_volume/ -o volume01.cbz --cbz --split-spreads
```

For the flatbed volume above (pages sideways in a corner, plus jackets and
spreads), the whole volume is one command, writing both a `.cbz` and a `.pdf`
with the jackets first:

```bash
uv run mangaprep be-free-v01_p001-028.pdf --rotate 270 --split-spreads --join-spreads \
  --jacket be-free-v01_jacket-outside.pdf --jacket be-free-v01_jacket-inside.pdf \
  --cbz --pdf -o be-free-v01
```

For loose sheets scanned two at a time, add `--two-up` and leave out
`--split-spreads`:

```bash
uv run mangaprep two-up.pdf --rotate 270 --two-up --join-spreads \
  --jacket jacket-outside.pdf --jacket jacket-inside.pdf \
  --cbz --pdf -o volume01
```

In Windows PowerShell, put each command on one line, or end lines with a
backtick (`` ` ``) instead of `\`.

Use `--pdf` for a PDF, or give a folder name as the output for loose images.
The input is never modified.

Check it in the built-in viewer (add `--view` to the command above to open it
straight away):

```bash
uv run mangaprep-view volume01.cbz
```

![Every page of the volume as a thumbnail](img/viewer_volume.jpg)

Every page shows as a thumbnail, so a bad crop or a missed page stands out.
Click one to open it. Right to left is the default. The bar at the top
switches layout (single, double, strip), direction, fit, and the thin outline
around each page (`O` toggles it), and its *zoom* slider enlarges the page. Your choices are remembered.

The viewer also keeps track of what you have read. The library shows a count
for each volume (`34 / 210`): click it to carry on where you stopped, or
double-click it to mark the whole volume read. Set *progress* to *bookmark* if
you would rather mark your place yourself with `B`.
[All viewer controls](index.md#check-your-volumes)

## 5. Fix common problems

| Problem | Fix |
|---|---|
| Page is sideways | `--rotate-page 5:270` (page 5, degrees clockwise). If the text runs top-to-bottom, use `270`. Repeat the option for more pages. |
| Whole volume is sideways or upside down | `--rotate 90` / `180` / `270` |
| A wide page shouldn't be split | `--no-split 3` |
| A cover or insert throws off the crop | `--exclude 1` or `--exclude "cover*"` |
| Flatbed: output is the whole sheet, page not found | Scan with the lid closed. White paper on a white lid cannot be told apart for pages: lay a dark sheet behind the page instead. For a jacket or cover, pass it with `--jacket`, which finds white paper by its outline. |
| A spread wasn't joined | `--join 4-5` (the two page numbers). If none join, the book's facing pages may start on odd pages: `--join-parity odd`. |
| Two pages were joined that shouldn't be | `--no-join 4-5` |
| Front cover cut in the wrong place | `--no-cover` keeps just the full jacket |
| Flatbed: page detection picks the wrong region | `--no-page-detect` falls back to strip trimming and the volume crop |
| Panel borders bend near the binding, or a phone photo is a trapezoid | `--dewarp` flattens the page from its outline. Leave lid, bed or table showing all around the page: a page that runs off the glass is only deskewed (`--dry-run` says `skip`) |
| Crop is too tight | `--padding 20` (adds pixels) or `--no-crop` |
| Background strip still visible at an edge | raise `--edge-trim`, e.g. `--edge-trim 2` (percent) |
| Paper too white or too gray | `--paper-white 245` |
| Blacks not deep enough, or too harsh | `--contrast 1.3` / `--contrast 1.0` |
| Colors too strong or too weak | `--saturation 1.0` / `--saturation 1.3` |
| You want to keep the cover's cream paper color | `--no-whiten` |
| A page got the wrong mode | `--mode bw` or `--mode color` for the whole run |
| Western comic (left-to-right) | `--reading-order ltr` |
| Smaller files | `--format jpg --quality 90 --max-height 2400` |

## 6. Check quality by the numbers (optional)

```bash
uv run python scripts/measure_output.py volume_out/
```

For a clean result:

- paper RGB is around 250–255 with R, G and B equal
- `p0.3` (the darkest ink) is 15 or below
- color pages keep a high `chromaTop5`

## Example: a phone scan

Phone photos clean up the same way. These came from a 6-page phone scan:

| Before | After |
|---|---|
| ![B&W phone photo before](img/bw_before.jpg) | ![B&W phone photo after](img/bw_after.jpg) |
| ![Color cover phone photo before](img/cover_before.jpg) | ![Color cover phone photo after](img/cover_after.jpg) |

Pages 3 and 5 were sideways, page 5 is a spread, and page 3 is a full cover
jacket that should not be split:

```bash
uv run mangaprep scan.pdf -o volume01.cbz --cbz --profile phone \
  --rotate-page 3:270 --rotate-page 5:270 --split-spreads --no-split 3
```

Run `uv run mangaprep --help` to see every option, or see the
[options table](index.md#options).
