"""
Fast Scan - quick network scanning for the HP DeskJet 2855e (and other eSCL/AirScan scanners).

Talks to the printer directly over eSCL (plain HTTP), skipping HP Smart.
Speed comes mainly from sensible presets: grayscale 300 dpi takes about 5 s a page, while
HP Smart's 600 dpi color takes about 60 s.

Keys: Space = scan page, Ctrl+S = save PDF, Ctrl+Z = remove last page.
Drag thumbnails to reorder them; right-click one to remove it.

Name prefix: files are saved as <prefix>_p001.jpg, <prefix>_p002.jpg, ... (or one PDF named
<prefix>_p001-028.pdf). Numbering continues from the files already in the save folder, so
you can scan a volume across several sessions.
"""
import io
import json
import os
import queue
import re
import socket
import subprocess
import threading
import time
import tkinter as tk
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(APP_DIR, "config.json")
DEFAULT_CONFIG = {
    "host": "192.168.1.207",
    "fallback_host": "HP48EA62197906.local",
    "preset": "Document - Gray 300 dpi (~5s)",
    "page_size": "Letter",
    "save_dir": os.path.join(os.path.expanduser("~"), "OneDrive", "Documents", "Scans"),
    "prefix": "",
}

# label -> (color mode, dpi)
PRESETS = {
    "Quick - Gray 150 dpi (~4s)": ("Grayscale8", 150),
    "Document - Gray 300 dpi (~5s)": ("Grayscale8", 300),
    "Color - 200 dpi (~13s)": ("RGB24", 200),
    "Color - 300 dpi (~13s)": ("RGB24", 300),
    "Photo - Color 600 dpi (~60s)": ("RGB24", 600),
}
# size in 1/300 inch
PAGE_SIZES = {
    "Letter": (2550, 3300),
    "A4": (2480, 3508),
    "Full glass": (2550, 3508),
}

NS = {"pwg": "http://www.pwg.org/schemas/2010/12/sm",
      "scan": "http://schemas.hp.com/imaging/escl/2011/05/03"}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    except OSError:
        pass


def clean_prefix(text):
    """Make a prefix safe for a filename: trim it and swap characters Windows forbids for '-'."""
    return re.sub(r'[\\/:*?"<>|\s]+', "-", text.strip()).strip("-.")


def next_page_number(folder, prefix):
    """First unused page number for prefix in folder, looking at <prefix>_pNNN.jpg and
    <prefix>_pNNN-MMM.pdf files already there."""
    pat = re.compile(re.escape(prefix) + r"_p(\d+)(?:-(\d+))?\.(?:jpe?g|pdf)$", re.IGNORECASE)
    last = 0
    try:
        names = os.listdir(folder)
    except OSError:
        names = []
    for name in names:
        m = pat.match(name)
        if m:
            last = max(last, int(m.group(2) or m.group(1)))
    return last + 1


# ---------------------------------------------------------------- eSCL client
class Scanner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base = None

    def _get(self, path, timeout=5):
        return urllib.request.urlopen(self.base + path, timeout=timeout).read()

    def connect(self):
        """Find the printer: configured host first, then its .local name (in case DHCP changed the IP)."""
        for host in (self.cfg["host"], self.cfg.get("fallback_host")):
            if not host:
                continue
            try:
                ip = socket.gethostbyname(host)
                self.base = f"http://{ip}"
                self._get("/eSCL/ScannerStatus", timeout=4)
                if ip != self.cfg["host"]:
                    self.cfg["host"] = ip
                    save_config(self.cfg)
                return ip
            except (OSError, urllib.error.URLError):
                continue
        self.base = None
        raise ConnectionError("Can't reach the printer. Is it on and on the same Wi-Fi?")

    def state(self):
        root = ET.fromstring(self._get("/eSCL/ScannerStatus"))
        el = root.find("pwg:State", NS)
        return el.text if el is not None else "Unknown"

    def wait_idle(self, timeout=90, on_wait=None):
        end = time.time() + timeout
        while time.time() < end:
            try:
                if self.state() == "Idle":
                    return
            except (OSError, ET.ParseError):
                pass
            if on_wait:
                on_wait()
            time.sleep(1)
        raise TimeoutError("The scanner stayed busy. Try again in a moment.")

    def scan(self, color, dpi, size, on_wait=None):
        if not self.base:
            self.connect()
        w, h = size
        body = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<scan:ScanSettings xmlns:scan="http://schemas.hp.com/imaging/escl/2011/05/03" '
            'xmlns:pwg="http://www.pwg.org/schemas/2010/12/sm">'
            '<pwg:Version>2.63</pwg:Version>'
            '<scan:Intent>Document</scan:Intent>'
            '<pwg:ScanRegions pwg:MustHonor="false"><pwg:ScanRegion>'
            '<pwg:ContentRegionUnits>escl:ThreeHundredthsOfInches</pwg:ContentRegionUnits>'
            f'<pwg:XOffset>0</pwg:XOffset><pwg:YOffset>0</pwg:YOffset>'
            f'<pwg:Width>{w}</pwg:Width><pwg:Height>{h}</pwg:Height>'
            '</pwg:ScanRegion></pwg:ScanRegions>'
            '<pwg:InputSource>Platen</pwg:InputSource>'
            '<pwg:DocumentFormat>image/jpeg</pwg:DocumentFormat>'
            '<scan:DocumentFormatExt>image/jpeg</scan:DocumentFormatExt>'
            f'<scan:XResolution>{dpi}</scan:XResolution><scan:YResolution>{dpi}</scan:YResolution>'
            f'<scan:ColorMode>{color}</scan:ColorMode>'
            '</scan:ScanSettings>'
        ).encode()

        for attempt in range(3):
            req = urllib.request.Request(self.base + "/eSCL/ScanJobs", data=body, method="POST",
                                         headers={"Content-Type": "text/xml"})
            try:
                resp = urllib.request.urlopen(req, timeout=15)
                break
            except urllib.error.HTTPError as e:
                if e.code == 503 and attempt < 2:   # still busy with the previous page
                    self.wait_idle(on_wait=on_wait)
                    continue
                raise RuntimeError(f"Printer refused the scan (HTTP {e.code}).")
        loc = resp.headers.get("Location", "")
        job = loc if loc.startswith("http") else self.base + loc
        data = urllib.request.urlopen(job.rstrip("/") + "/NextDocument", timeout=300).read()
        if not data:
            raise RuntimeError("Printer returned an empty page.")
        return data


# ---------------------------------------------------------------- PDF writer
def write_pdf(path, pages):
    """pages: list of (jpeg_bytes, dpi). JPEGs go in as they are (DCTDecode), so nothing is re-compressed."""
    objs = []  # index i is object number i+3

    def add(b):
        objs.append(b)
        return len(objs) + 2

    kids = []
    for jpeg, dpi in pages:
        im = Image.open(io.BytesIO(jpeg))
        pw, ph = im.width * 72.0 / dpi, im.height * 72.0 / dpi
        cs = {"L": "/DeviceGray", "CMYK": "/DeviceCMYK"}.get(im.mode, "/DeviceRGB")
        img = add(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace %s "
                  b"/BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n"
                  % (im.width, im.height, cs.encode(), len(jpeg)) + jpeg + b"\nendstream")
        content = b"q %.2f 0 0 %.2f 0 0 cm /Im0 Do Q" % (pw, ph)
        cnt = add(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        kids.append(add(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] "
                        b"/Resources << /XObject << /Im0 %d 0 R >> >> /Contents %d 0 R >>"
                        % (pw, ph, img, cnt)))
    all_objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
                b"<< /Type /Pages /Kids [%s] /Count %d >>"
                % (b" ".join(b"%d 0 R" % k for k in kids), len(kids))] + objs
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, o in enumerate(all_objs, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + o + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(all_objs) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(all_objs) + 1, xref))
    with open(path, "wb") as f:
        f.write(out.getvalue())


# ---------------------------------------------------------------- UI
class App:
    THUMB_H = 220

    def __init__(self, root):
        self.root = root
        self.cfg = load_config()
        self.scanner = Scanner(self.cfg)
        self.pages = []      # dicts: data (jpeg bytes), dpi, thumb (small PIL image)
        self.thumbs = []     # keep PhotoImage refs
        self.slots = []      # (x, width) of each thumbnail on the canvas
        self.drag = None     # page being dragged: index, last pointer x
        self.busy = False
        self.ui_queue = queue.Queue()  # worker threads hand UI updates to the main thread

        root.title("Fast Scan - HP DeskJet 2855e")
        root.geometry("1000x500")
        root.minsize(640, 400)

        top = ttk.Frame(root, padding=10)
        top.pack(fill="x")
        ttk.Label(top, text="Quality:").pack(side="left")
        self.preset = tk.StringVar(value=self.cfg["preset"] if self.cfg["preset"] in PRESETS
                                   else DEFAULT_CONFIG["preset"])
        ttk.Combobox(top, textvariable=self.preset, values=list(PRESETS), state="readonly",
                     width=30).pack(side="left", padx=(4, 14))
        ttk.Label(top, text="Page:").pack(side="left")
        self.size = tk.StringVar(value=self.cfg["page_size"] if self.cfg["page_size"] in PAGE_SIZES
                                 else "Letter")
        ttk.Combobox(top, textvariable=self.size, values=list(PAGE_SIZES), state="readonly",
                     width=11).pack(side="left", padx=(4, 14))
        ttk.Label(top, text="Name prefix:").pack(side="left")
        self.prefix = tk.StringVar(value=self.cfg.get("prefix", ""))
        ttk.Entry(top, textvariable=self.prefix, width=18).pack(side="left", padx=4)
        self.prefix.trace_add("write", lambda *_: self._redraw(scroll_end=False))

        style = ttk.Style()
        style.configure("Big.TButton", font=("Segoe UI", 13, "bold"), padding=10)
        self.scan_btn = ttk.Button(root, text="Scan page   (Space)", style="Big.TButton",
                                   command=self.scan_page)
        self.scan_btn.pack(fill="x", padx=10)

        # thumbnail strip
        strip = ttk.Frame(root, padding=(10, 8))
        strip.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(strip, height=self.THUMB_H + 30, bg="#2b2b2b", highlightthickness=0)
        sb = ttk.Scrollbar(strip, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(xscrollcommand=sb.set)
        self.canvas.pack(fill="both", expand=True)
        sb.pack(fill="x")
        self.canvas.bind("<ButtonPress-1>", self._drag_start)
        self.canvas.bind("<B1-Motion>", self._drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._drag_end)
        self.canvas.bind("<Button-3>", self._context_menu)

        bottom = ttk.Frame(root, padding=10)
        bottom.pack(fill="x")
        ttk.Button(bottom, text="Save PDF  (Ctrl+S)", command=self.save_pdf).pack(side="left")
        ttk.Button(bottom, text="Save JPGs", command=self.save_jpgs).pack(side="left", padx=6)
        ttk.Button(bottom, text="Remove last (Ctrl+Z)", command=self.remove_last).pack(side="left")
        ttk.Button(bottom, text="Clear", command=self.clear).pack(side="left", padx=6)
        ttk.Button(bottom, text="Open", command=self.open_folder).pack(side="right")
        ttk.Button(bottom, text="Change folder...", command=self.choose_folder).pack(side="right", padx=6)
        self.folder_label = tk.StringVar()
        ttk.Label(bottom, textvariable=self.folder_label, foreground="#555").pack(side="right")
        self._show_folder()

        self.status = tk.StringVar(value="Connecting...")
        ttk.Label(root, textvariable=self.status, padding=(10, 0, 10, 8),
                  foreground="#555").pack(fill="x")

        root.bind("<space>", lambda e: None if self._typing(e) else self.scan_page())
        root.bind("<Control-s>", lambda e: self.save_pdf())
        root.bind("<Control-z>", lambda e: None if self._typing(e) else self.remove_last())
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._pump()
        threading.Thread(target=self._connect, daemon=True).start()

    # -- helpers
    @staticmethod
    def _typing(event):
        return isinstance(event.widget, (tk.Entry, ttk.Entry))

    def _prefix(self):
        return clean_prefix(self.prefix.get())

    def _show_folder(self):
        d = self.cfg["save_dir"].replace("\\", "/").rstrip("/")
        self.folder_label.set("Saving to: " + d.split("/")[-1])

    def _pump(self):
        try:
            while True:
                fn, args = self.ui_queue.get_nowait()
                fn(*args)
        except queue.Empty:
            pass
        self.root.after(50, self._pump)

    def call_ui(self, fn, *args):
        self.ui_queue.put((fn, args))

    def set_status(self, text):
        self.call_ui(self.status.set, text)

    def _connect(self):
        try:
            ip = self.scanner.connect()
            self.set_status(f"Ready - printer at {ip}. Put a page on the glass and press Space.")
        except Exception as e:
            self.set_status(str(e))

    def scan_page(self):
        if self.busy:
            return
        self.busy = True
        self.scan_btn.state(["disabled"])
        color, dpi = PRESETS[self.preset.get()]
        size = PAGE_SIZES[self.size.get()]
        self.status.set(f"Scanning page {len(self.pages) + 1}...")
        t0 = time.time()

        def work():
            try:
                data = self.scanner.scan(color, dpi, size,
                                         on_wait=lambda: self.set_status("Waiting for scanner to finish..."))
                self.call_ui(self._add_page, data, dpi, time.time() - t0)
            except Exception as e:
                self.scanner.base = None  # reconnect next time
                self.call_ui(self._scan_failed, str(e))

        threading.Thread(target=work, daemon=True).start()

    def _done(self):
        self.busy = False
        self.scan_btn.state(["!disabled"])

    def _scan_failed(self, msg):
        self._done()
        self.status.set(f"Scan failed: {msg}")

    def _add_page(self, data, dpi, secs):
        self._done()
        im = Image.open(io.BytesIO(data))
        im.draft("RGB", (self.THUMB_H, self.THUMB_H))  # fast reduced-size JPEG decode
        im = im.convert("RGB")
        im.thumbnail((self.THUMB_H, self.THUMB_H))
        self.pages.append({"data": data, "dpi": dpi, "thumb": im})
        self._redraw()
        self.status.set(f"Page {len(self.pages)} scanned in {secs:.1f}s. "
                        "Swap the page and press Space, or Ctrl+S to save.")

    def _redraw(self, scroll_end=True):
        self.canvas.delete("all")
        self.thumbs.clear()
        self.slots.clear()
        prefix = self._prefix()
        first = next_page_number(self.cfg["save_dir"], prefix) if prefix and self.pages else 1
        x = 10
        for i, page in enumerate(self.pages):
            im = page["thumb"]
            ph = ImageTk.PhotoImage(im)
            self.thumbs.append(ph)
            tag = ("page", f"p{i}")
            self.canvas.create_image(x, 8, image=ph, anchor="nw", tags=tag)
            label = f"{i + 1}  ({prefix}_p{first + i:03d})" if prefix else str(i + 1)
            self.canvas.create_text(x + im.width / 2, self.THUMB_H + 20, text=label,
                                    fill="white", tags=tag)
            self.slots.append((x, im.width))
            x += im.width + 12
        self.canvas.configure(scrollregion=(0, 0, x, self.THUMB_H + 30))
        if scroll_end:
            self.canvas.xview_moveto(1.0)

    # -- drag to reorder, right-click to remove
    def _page_at(self, event):
        cx = self.canvas.canvasx(event.x)
        for i, (x, w) in enumerate(self.slots):
            if x - 6 <= cx <= x + w + 6:
                return i
        return None

    def _drag_start(self, event):
        i = self._page_at(event)
        if i is not None and not self.busy:
            self.drag = {"index": i, "x": self.canvas.canvasx(event.x)}
            self.canvas.tag_raise(f"p{i}")

    def _drop_index(self, cx):
        """Where the dragged page would land if dropped with the pointer at canvas x = cx."""
        src = self.drag["index"]
        others = [(x + w / 2) for j, (x, w) in enumerate(self.slots) if j != src]
        return sum(1 for c in others if cx > c)

    def _drag_move(self, event):
        if not self.drag:
            return
        # scroll when dragging near the edges of the strip
        if event.x < 40:
            self.canvas.xview_scroll(-1, "units")
        elif event.x > self.canvas.winfo_width() - 40:
            self.canvas.xview_scroll(1, "units")
        cx = self.canvas.canvasx(event.x)
        self.canvas.move(f"p{self.drag['index']}", cx - self.drag["x"], 0)
        self.drag["x"] = cx
        # show where it will land
        self.canvas.delete("marker")
        dst = self._drop_index(cx)
        rest = [s for j, s in enumerate(self.slots) if j != self.drag["index"]]
        if dst < len(rest):
            mx = rest[dst][0] - 6
        elif rest:
            mx = rest[-1][0] + rest[-1][1] + 6
        else:
            mx = 10
        self.canvas.create_line(mx, 4, mx, self.THUMB_H + 28, fill="#4da3ff", width=3,
                                tags="marker")

    def _drag_end(self, event):
        if not self.drag:
            return
        src = self.drag["index"]
        dst = self._drop_index(self.canvas.canvasx(event.x))
        self.drag = None
        if dst != src:
            self.pages.insert(dst, self.pages.pop(src))
            self.status.set(f"Moved page {src + 1} to position {dst + 1}.")
        self._redraw(scroll_end=False)

    def _context_menu(self, event):
        i = self._page_at(event)
        if i is None or self.busy:
            return
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label=f"Remove page {i + 1}", command=lambda: self.remove_page(i))
        menu.tk_popup(event.x_root, event.y_root)

    def remove_page(self, i):
        del self.pages[i]
        self._redraw(scroll_end=False)
        self.status.set(f"Removed page {i + 1}. {len(self.pages)} page(s) left.")

    def _save_dir(self):
        d = self.cfg["save_dir"]
        os.makedirs(d, exist_ok=True)
        return d

    def save_pdf(self):
        if not self.pages:
            self.status.set("Nothing to save yet.")
            return
        prefix = self._prefix()
        if prefix:
            first = next_page_number(self.cfg["save_dir"], prefix)
            name = f"{prefix}_p{first:03d}-{first + len(self.pages) - 1:03d}.pdf"
        else:
            name = datetime.now().strftime("Scan_%Y-%m-%d_%H%M%S.pdf")
        path = filedialog.asksaveasfilename(initialdir=self._save_dir(), initialfile=name,
                                            defaultextension=".pdf", filetypes=[("PDF", "*.pdf")])
        if not path:
            return
        try:
            write_pdf(path, [(p["data"], p["dpi"]) for p in self.pages])
        except OSError as e:
            messagebox.showerror("Save failed", str(e))
            return
        self.cfg["save_dir"] = os.path.dirname(path)
        self._show_folder()
        save_config(self.cfg)
        n = len(self.pages)
        self.clear()
        self.status.set(f"Saved {n} page(s) to {path}")

    def save_jpgs(self):
        if not self.pages:
            self.status.set("Nothing to save yet.")
            return
        d = self._save_dir()
        prefix = self._prefix()
        if prefix:
            first = next_page_number(d, prefix)
            names = [f"{prefix}_p{first + i:03d}.jpg" for i in range(len(self.pages))]
        else:
            stamp = datetime.now().strftime("Scan_%Y-%m-%d_%H%M%S")
            names = [f"{stamp}_p{i:03d}.jpg" for i in range(1, len(self.pages) + 1)]
        clash = [n for n in names if os.path.exists(os.path.join(d, n))]
        if clash:
            messagebox.showerror("Save failed", f"{clash[0]} already exists. Nothing was saved.")
            return
        for name, page in zip(names, self.pages):
            with open(os.path.join(d, name), "wb") as f:
                f.write(page["data"])
        n = len(self.pages)
        self.clear()
        self.status.set(f"Saved {n} JPG(s) to {d}: {names[0]} ... {names[-1]}")

    def remove_last(self):
        if self.pages:
            self.pages.pop()
            self._redraw()
            self.status.set(f"Removed last page. {len(self.pages)} page(s) left.")

    def clear(self):
        self.pages.clear()
        self._redraw()

    def choose_folder(self):
        d = filedialog.askdirectory(initialdir=self._save_dir(), title="Save scans to")
        if d:
            self.cfg["save_dir"] = d
            save_config(self.cfg)
            self._show_folder()
            self._redraw(scroll_end=False)

    def open_folder(self):
        subprocess.Popen(["explorer", self._save_dir()])

    def on_close(self):
        if self.pages and not messagebox.askyesno("Unsaved scans",
                                                  f"You have {len(self.pages)} unsaved page(s). Quit anyway?"):
            return
        self.cfg["preset"] = self.preset.get()
        self.cfg["page_size"] = self.size.get()
        self.cfg["prefix"] = self.prefix.get().strip()
        save_config(self.cfg)
        self.root.destroy()


if __name__ == "__main__":
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on high-DPI screens
    except Exception:
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()
