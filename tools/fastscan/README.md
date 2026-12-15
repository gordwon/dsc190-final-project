# FastScan

A small Windows (tkinter) app that scans from the HP DeskJet 2855e over eSCL/AirScan,
skipping HP Smart. It saves multi-page PDFs that mangaprep reads directly.

Run it from Windows:

```
pythonw.exe \\wsl.localhost\Ubuntu\home\titan\dsc190-final-project\tools\fastscan\fastscan.pyw
```

It needs Python 3.12 with Pillow on the Windows side. The desktop shortcut "Fast Scan" points here.

Keys: Space scans a page, Ctrl+S saves the PDF, Ctrl+Z removes the last page.
Drag thumbnails to reorder them. Right-click a thumbnail to remove it.

## Naming

Type a **Name prefix** (for example `be-free-v01`) and pages save as:

- **Save JPGs**: `be-free-v01_p001.jpg`, `be-free-v01_p002.jpg`, ...
- **Save PDF**: one file, `be-free-v01_p001-028.pdf`

Numbering continues from the files already in the save folder, so the next session starts at
`p029`. Each thumbnail shows the name it will get. With no prefix, files get a timestamp name.
Non-page scans like the dust jacket are easiest to name by hand, e.g.
`be-free-v01_jacket-outside.pdf`; names like that don't affect the page numbering.

For mangaprep, JPGs are the handier choice: a volume folder of `<prefix>_pNNN.jpg` files can
go straight in as `mangaprep scans/be-free/be-free-v01/ ...`. A folder input only picks up
images, though; PDFs have to be passed one file at a time.

There's no PNG option on purpose. The printer only sends JPEG (or PDF wrapping that same
JPEG), so a PNG would just be the same pixels at about 5x the size.

## Config

Settings live in `config.json` next to the script. The app writes this file itself, and git
ignores it. Copy `config.example.json` to start. For manga, use the
**Photo - Color 600 dpi** preset, as the scanning guide in `docs/tutorial.md` says, and point
`save_dir` at the volume you're scanning under `scans/be-free/`.
