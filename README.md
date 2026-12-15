# mangaprep

mangaprep cleans raw manga scans. It crops scanner margins, straightens skewed
pages, evens out paper tone across a volume, and repackages the result as a
folder, .cbz, or .pdf.

It is tuned for flatbed and printer scanners (`--profile flatbed`, the
default). Small pages can sit anywhere on the glass, even in a corner: the
page is found against the lid, straightened by its panel borders, and cropped
tight. Phone scans work with `--profile phone`. See
[the docs](docs/index.md#scanning) for scanning tips, and the
[tutorial](docs/tutorial.md) for a step-by-step walkthrough with real
before/after examples.

## Examples

Real scans of aged volumes, processed with mangaprep.

**B&W pages:** the yellowed paper becomes white, ink becomes deep black, and
screentones are kept.

| Before | After |
|---|---|
| ![B&W page before](docs/img/bw_before.jpg) | ![B&W page after](docs/img/bw_after.jpg) |
| ![Page with dark hair before](docs/img/bw2_before.jpg) | ![Page with dark hair after](docs/img/bw2_after.jpg) |

**Color pages:** the paper tint is removed and the ink keeps its color.

| Before | After |
|---|---|
| ![Cover before](docs/img/cover_before.jpg) | ![Cover after](docs/img/cover_after.jpg) |
| ![Back cover before](docs/img/back_before.jpg) | ![Back cover after](docs/img/back_after.jpg) |

**Sideways page:** the jacket was scanned sideways and fixed with
`--rotate-page 3:270`.

| Before | After |
|---|---|
| ![Jacket scanned sideways](docs/img/jacket_before.jpg) | ![Jacket after rotation and cleanup](docs/img/jacket_after.jpg) |

**Flatbed scan, page in a corner:** a small page laid sideways in the corner
of a letter-size flatbed scan, with a white lid around it. mangaprep finds the
page against the lid, turns it upright with `--rotate 270`, straightens it by
its panel borders, and crops it tight. Paper color is measured from the page,
not the lid, and the page is not mistaken for a two-page spread.

| Before (as scanned) | After |
|---|---|
| ![Page sideways in the corner of a flatbed scan](docs/img/flatbed_before.jpg) | ![Same page found, upright, deskewed and cleaned](docs/img/flatbed_after.jpg) |

The print on old pages is often slightly rotated relative to the paper, so the
angle comes from the panel borders, which are what must look straight:

![Panel border before and after deskew](docs/img/flatbed_deskew.jpg)

**Two-page spread:** split at the gutter in right-to-left order with
`--split-spreads`.

![Spread before](docs/img/spread_before.jpg)

| First page (right half) | Second page (left half) |
|---|---|
| ![Spread right half](docs/img/spread_after_1.jpg) | ![Spread left half](docs/img/spread_after_2.jpg) |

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
rotated 90° clockwise and needs `270`).
