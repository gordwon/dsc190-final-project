# mangaprep tutorial

[← Back to overview](index.md)

This walkthrough takes a raw scan to a clean `.cbz`. Run the commands from the
project folder with `uv run mangaprep ...`. If mangaprep is installed as a tool,
use `mangaprep ...` instead.

## What you get

These examples are real phone scans of an aged volume, processed by mangaprep.

**B&W interior page.** The gray, yellowed paper becomes white and the ink
becomes deep black. Screentones and the last panel are kept.

| Before | After |
|---|---|
| ![B&W page before](img/bw_before.jpg) | ![B&W page after](img/bw_after.jpg) |

**Large black areas.** The hair stays solid black, with no gray blotches.

| Before | After |
|---|---|
| ![Page with dark hair before](img/bw2_before.jpg) | ![Page with dark hair after](img/bw2_after.jpg) |

**Color cover.** Only the paper tint is removed. The red lettering and the rose
keep their color.

| Before | After |
|---|---|
| ![Cover before](img/cover_before.jpg) | ![Cover after](img/cover_after.jpg) |

| Before | After |
|---|---|
| ![Back cover before](img/back_before.jpg) | ![Back cover after](img/back_after.jpg) |

**Sideways page.** The full jacket was scanned sideways. `--rotate-page 3:270`
turns it upright, and it is cleaned like any other color page.

| Before | After |
|---|---|
| ![Jacket scanned sideways](img/jacket_before.jpg) | ![Jacket after rotation and cleanup](img/jacket_after.jpg) |

**Two-page spread.** A spread is split at the gutter in right-to-left reading
order.

![Spread before](img/spread_before.jpg)

| First page (right half) | Second page (left half) |
|---|---|
| ![Spread right half](img/spread_after_1.jpg) | ![Spread left half](img/spread_after_2.jpg) |

## 1. Scan

- **Flatbed or printer scanner (the main use).** Scan at 300–600 dpi, in
  **color** even for B&W pages, and close the lid. mangaprep detects whether
  each page is B&W or color and trims the lid around the page.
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

Check that the modes are right and the trims look sensible.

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

Use `--pdf` for a PDF, or give a folder name as the output for loose images.
The input is never modified.

Read it in the built-in reader (add `--view` to the command above to open it
straight away):

```bash
uv run mangaprep-view volume01.cbz
```

![The reader's series page](img/viewer_series.jpg)

It remembers where you stopped in each volume. Right to left is the default;
press `S` for layout (single, double, long strip), direction and fit.

## 5. Fix common problems

| Problem | Fix |
|---|---|
| Page is sideways | `--rotate-page 5:270` (page 5, degrees clockwise). If the text runs top-to-bottom, use `270`. Repeat the option for more pages. |
| Whole volume is sideways or upside down | `--rotate 90` / `180` / `270` |
| A wide page shouldn't be split | `--no-split 3` |
| A cover or insert throws off the crop | `--exclude 1` or `--exclude "cover*"` |
| Flatbed: output is the whole sheet, page not found | Scan with the lid closed. White paper on a white lid cannot be told apart: lay a dark sheet behind the page instead. |
| Flatbed: page detection picks the wrong region | `--no-page-detect` falls back to strip trimming and the volume crop |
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

## Example: the sample above

The images on this page came from a 6-page phone scan. Pages 3 and 5 were
sideways, page 5 is a spread, and page 3 is a full cover jacket that should not
be split:

```bash
uv run mangaprep scan.pdf -o volume01.cbz --cbz --profile phone \
  --rotate-page 3:270 --rotate-page 5:270 --split-spreads --no-split 3
```

Run `uv run mangaprep --help` to see every option, or see the
[options table](index.md#options).
