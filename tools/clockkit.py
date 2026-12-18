"""Toolkit for making EleksTube IPS clock image sets.

A *theme* is a Python file (see tools/themes/) that defines
    OPTIONS = {"A-some-name": render_fn, ...}
where render_fn(tile) returns a W x H (540x960, 4x) PIL image or float RGB array.
`tile` is "0".."9", "date" or "month".

CLI:
  python3 tools/clockkit.py render tools/themes/<theme>.py [OPTION ...] [--digits-only]
      -> drafts/<theme>/<option>/{0..9,date,month}.bmp + drafts/<theme>/previews/*.png
         (overview.png, <option>-clock.png showing 10:24:59, <option>-date.png showing
         18 December as the clock does: 1 2 MONTH DATE 1 8)
  python3 tools/clockkit.py save drafts/<theme>/<option> sets/<name> [--force]
      -> also writes the set's README preview and rebuilds docs/gallery.png
  python3 tools/clockkit.py check <folder> [...]
  python3 tools/clockkit.py sheets [sets/<name> ...]
      -> docs/previews/<name>.png (every tile of a set, for the README) and
         docs/gallery.png (one tile from each set); no arguments = every set
  python3 tools/clockkit.py fonts <name-or-path> [...]
      -> drafts/fontcheck.png: each font's 0-9, DATE, MONTH and arrows, to spot
         missing glyphs or demo fonts whose digits are watermarks
"""
import argparse
import functools
import glob
import importlib.util
import os
import shutil
import struct
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ips_bmp import save_ips_bmp  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = 4                       # supersampling factor
W, H = 135 * S, 240 * S     # drawing canvas; downscaled to 135x240 on save
DIGITS = [str(i) for i in range(10)]
LABEL_TILES = ["date", "month"]
TILES = DIGITS + LABEL_TILES
# Label tiles: a word plus an arrow (matches the vendor's date.bmp / month.bmp).
# In date mode the tubes read: month, month, month.bmp, date.bmp, day, day,
# so each arrow points out at its own digits.
LABELS = {"date": ("DATE", "→"), "month": ("MONTH", "←")}
DATE_MODE = ["1", "2", "month", "date", "1", "8"]   # how the clock shows 18 December
KANJI = {**dict(zip(DIGITS, "零一二三四五六七八九")), "date": "日", "month": "月"}
BMP_SIZE = 98042

FONTS = {
    "sans_bi": "/usr/share/fonts/opentype/urw-base35/NimbusSans-BoldItalic.otf",
    "sans_b": "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf",
    "narrow_b": "/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Bold.otf",
    "serif_bi": "/usr/share/fonts/opentype/urw-base35/C059-BdIta.otf",
    "serif_b": "/usr/share/fonts/opentype/urw-base35/C059-Bold.otf",
    "roman_b": "/usr/share/fonts/opentype/urw-base35/NimbusRoman-Bold.otf",
    "fira_b": os.path.expanduser("~/.fonts/FiraSans-Bold.ttf"),
    "roboto_b": os.path.expanduser("~/.fonts/Roboto-Bold.ttf"),
    "dejavu_b": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "mono_b": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "cjk_b": "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
}


def is_label(tile):
    return tile in LABEL_TILES


def fx(tile, label_scale=0.5):
    """Scale factor for stroke widths, offsets and glitch amounts. Label words are
    much smaller than digits, so effects tuned for digits swamp them: multiply by this."""
    return label_scale if is_label(tile) else 1.0


# ---------- colour & arrays (float RGB, 0..1) ----------

def hexc(h):
    if not isinstance(h, str):
        return np.asarray(h, dtype=float)
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def ramp(t, stops):
    """t: array in 0..1 -> colours; stops: [(pos, '#hex'), ...]"""
    t = np.clip(t, 0, 1)
    pos = np.array([p for p, _ in stops])
    cols = np.array([hexc(c) for _, c in stops])
    return np.stack([np.interp(t, pos, cols[:, i]) for i in range(3)], axis=-1)


def vgrad(stops, h=H, w=W):
    """Vertical gradient image (h, w, 3)."""
    t = np.linspace(0, 1, h)[:, None].repeat(w, 1)
    return ramp(t, stops)


def box_ramp(mask, stops):
    """Vertical gradient spanning the bounding box of `mask` (e.g. chrome on a glyph)."""
    l, t, r, b = mask.getbbox()
    rel = (np.arange(H)[:, None].repeat(W, 1) - t) / (b - t)
    return ramp(rel, stops)


def arr(mask):
    """L mask -> float alpha (H, W, 1)."""
    return np.asarray(mask, dtype=np.float32)[..., None] / 255


def mask_img(a):
    """float alpha (H, W[, 1]) or bool -> L mask."""
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 3:
        a = a[..., 0]
    return Image.fromarray(np.uint8(np.clip(a, 0, 1) * 255), "L")


def blur(mask, r):
    return mask.filter(ImageFilter.GaussianBlur(r))


def over(base, col, a):
    """Paint col (hex, colour or array) over base with alpha a (H, W, 1)."""
    return base * (1 - a) + (hexc(col) if isinstance(col, str) else col) * a


def add(base, col, a):
    """Additive light (glows, neon)."""
    return np.clip(base + (hexc(col) if isinstance(col, str) else col) * a, 0, 1)


def glow(base, col, mask, radius, strength=1.0):
    return add(base, col, arr(blur(mask, radius)) * strength)


def scanlines(img, strength=0.18, period=2 * S):
    y = np.arange(img.shape[0])
    f = np.where((y // (period // 2)) % 2 == 1, 1 - strength, 1.0)[:, None, None]
    return img * f


def noise(img, sigma=0.035, seed=0):
    return img + np.random.default_rng(seed).normal(0, sigma, (img.shape[0], img.shape[1], 1))


def to_image(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")


def to_array(im):
    return np.asarray(im.convert("RGB"), np.float32) / 255


def tile_seed(tile):
    return TILES.index(tile)


# ---------- text ----------

def font(name, size):
    return ImageFont.truetype(FONTS.get(name, name), size)


@functools.lru_cache(maxsize=None)
def _fit_size(name, maxw, maxh, chars):
    lo, hi = 10, 2000
    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        f = font(name, mid)
        ok = True
        for c in chars:
            l, t, r, b = d.textbbox((0, 0), c, font=f)
            if r - l > maxw or b - t > maxh:
                ok = False
                break
        if ok:
            lo = mid
        else:
            hi = mid - 1
    return lo


def fit_font(name, maxw, maxh, chars="0123456789"):
    """Largest font at which every string in `chars` fits maxw x maxh.
    Fitting over all digits keeps every digit the same size across the set."""
    return font(name, _fit_size(name, maxw, maxh, tuple(chars)))


def text_mask(text, f, center, stroke=0, size=(W, H)):
    """L mask of text, visually centred on `center` by its unstroked ink box."""
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    x, y = center[0] - (l + r) / 2, center[1] - (t + b) / 2
    d.text((x, y), text, font=f, fill=255, stroke_width=stroke, stroke_fill=255)
    return m


def glyph(tile, fontname, maxw, maxh, center, stroke=0, arrow_font="dejavu_b"):
    """Mask for a tile's main glyph: the digit, or for date/month the word plus arrow.

    Use this wherever a theme draws its digit, so date/month labels get the
    same treatment (outline, glow, chrome...). Digits are sized to fit maxw x maxh;
    the label word is fitted to the same width and ~30% of the height.
    """
    if not is_label(tile):
        return text_mask(tile, fit_font(fontname, maxw, maxh), center, stroke)
    word, arrow = LABELS[tile]
    wf = fit_font(fontname, maxw * 0.95, maxh * 0.30, [w for w, _ in LABELS.values()])
    af = fit_font(arrow_font, maxw * 0.45, maxh * 0.22, [a for _, a in LABELS.values()])
    m1 = text_mask(word, wf, (center[0], center[1] - maxh * 0.13), stroke)
    m2 = text_mask(arrow, af, (center[0], center[1] + maxh * 0.22), stroke)
    return ImageChops.lighter(m1, m2)


# ---------- scenery ----------

def grid_mask(horizon, n_h=9, n_v=13, spread=150, width=3, h=H, w=W):
    """Perspective (synthwave) floor grid below `horizon`, fading toward it."""
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    cx = w / 2
    for i in range(-n_v, n_v + 1):
        d.line([(cx, horizon), (cx + i * spread, h)], fill=255, width=width)
    for k in range(1, n_h + 1):
        y = horizon + (h - horizon) * (k / n_h) ** 2
        d.line([(0, y), (w, y)], fill=255, width=width)
    a = np.asarray(m, dtype=np.float32)
    yy = np.arange(h)[:, None]
    a = a * np.clip((yy - horizon) / ((h - horizon) * 0.35), 0, 1)
    a[: int(horizon)] = 0
    return Image.fromarray(a.astype(np.uint8), "L")


# ---------- theme loading & rendering ----------

def load_theme(path):
    spec = importlib.util.spec_from_file_location("theme_" + os.path.splitext(os.path.basename(path))[0], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def render_tile(fn, tile):
    out = fn(tile)
    if isinstance(out, np.ndarray):
        out = to_image(out)
    out = out.convert("RGB")
    if out.size != (W, H):
        raise ValueError(f"theme returned {out.size}, expected {(W, H)}")
    return out.resize((135, 240), Image.LANCZOS)


def render(theme_path, names=None, digits_only=False):
    theme = load_theme(theme_path)
    slug = os.path.splitext(os.path.basename(theme_path))[0]
    base = os.path.join(ROOT, "drafts", slug)
    tiles = DIGITS if digits_only else TILES
    for name in names or list(theme.OPTIONS):
        fn = theme.OPTIONS[name]
        d_out = os.path.join(base, name)
        os.makedirs(d_out, exist_ok=True)
        for tile in tiles:
            save_ips_bmp(render_tile(fn, tile), os.path.join(d_out, f"{tile}.bmp"))
        print("wrote", os.path.relpath(d_out, ROOT))
    previews(base, list(theme.OPTIONS))
    print("previews in", os.path.relpath(os.path.join(base, "previews"), ROOT))


def _load_set(folder):
    return {t: Image.open(os.path.join(folder, f"{t}.bmp")).convert("RGB")
            for t in TILES if os.path.exists(os.path.join(folder, f"{t}.bmp"))}


def clock_mockup(ims, tiles, z=2):
    """Six tubes side by side, pixels at z x, with gaps between the pairs."""
    tw, th = 135 * z, 240 * z
    mk = Image.new("RGB", (6 * tw + 5 * 24 + 2 * 40 + 80, th + 80), "#0a0a0c")
    dr = ImageDraw.Draw(mk)
    x = 40
    for j, t in enumerate(tiles):
        mk.paste(ims[t].resize((tw, th), Image.NEAREST), (x, 40))
        dr.rectangle((x - 3, 37, x + tw + 2, 40 + th + 2), outline="#2a2a30", width=3)
        x += tw + 24 + (40 if j in (1, 3) else 0)
    return mk


def previews(base, option_order):
    """overview.png (every rendered option, all tiles) + <option>-clock.png (10:24:59)
    + <option>-date.png (date mode for 18 December: 1 2 MONTH DATE 1 8)."""
    pdir = os.path.join(base, "previews")
    os.makedirs(pdir, exist_ok=True)
    sets = {n: _load_set(os.path.join(base, n)) for n in option_order
            if os.path.exists(os.path.join(base, n, "9.bmp"))}
    lab = font("dejavu_b", 22)
    gap, pad, lh = 8, 16, 34
    ncol = max(len(s) for s in sets.values())
    ov = Image.new("RGB", (pad * 2 + ncol * 135 + (ncol - 1) * gap, pad + len(sets) * (lh + 240 + pad)), "#1b1b1f")
    dr = ImageDraw.Draw(ov)
    y = pad
    for name, ims in sets.items():
        dr.text((pad, y), name, font=lab, fill="#e8e8f0")
        for i, t in enumerate(t for t in TILES if t in ims):
            ov.paste(ims[t], (pad + i * (135 + gap), y + lh))
        y += lh + 240 + pad
        clock_mockup(ims, list("102459")).save(os.path.join(pdir, f"{name}-clock.png"))
        if all(t in ims for t in LABEL_TILES):
            clock_mockup(ims, DATE_MODE).save(os.path.join(pdir, f"{name}-date.png"))
    ov.save(os.path.join(pdir, "overview.png"))


# ---------- check & save ----------

def check_file(path):
    d = open(path, "rb").read()
    if len(d) != BMP_SIZE:
        return f"size {len(d)} != {BMP_SIZE}"
    sig, _, _, _, off = struct.unpack("<2sIHHI", d[:14])
    hs, w, h, _, bpp, comp = struct.unpack("<IiiHHI", d[14:34])
    if (sig, off, hs, w, h, bpp, comp) != (b"BM", 122, 108, 135, 240, 24, 0):
        return f"header {(sig, off, hs, w, h, bpp, comp)}"
    return None


def check(folder):
    ok = True
    for t in TILES:
        p = os.path.join(folder, f"{t}.bmp")
        if not os.path.exists(p):
            if t in DIGITS:
                print(f"  MISSING {t}.bmp")
                ok = False
            continue
        err = check_file(p)
        if err:
            print(f"  BAD {t}.bmp: {err}")
            ok = False
    extra = [f for f in os.listdir(folder) if f not in {f"{t}.bmp" for t in TILES}]
    if extra:
        print(f"  NOTE: extra files {extra} would also be packed if copied into the upload tool's img/")
    print(("OK  " if ok else "FAIL") + " " + folder)
    return ok


def save(src, dest, force=False):
    if os.path.exists(dest) and not force:
        sys.exit(f"{dest} already exists (use --force to overwrite)")
    if not check(src):
        sys.exit("source set failed checks; not saving")
    os.makedirs(dest, exist_ok=True)
    for t in TILES:
        p = os.path.join(src, f"{t}.bmp")
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(dest, f"{t}.bmp"))
    check(dest)
    if os.path.dirname(os.path.abspath(dest)) == SETS_DIR:
        sheets([dest])
        name = os.path.basename(os.path.abspath(dest))
        print(f"next: add {name} to README.md (a row in the sets table and a section showing "
              f"docs/previews/{name}.png)")


SETS_DIR = os.path.join(ROOT, "sets")
DOCS_DIR = os.path.join(ROOT, "docs")


def _framed(canvas, im, xy):
    x, y = xy
    ImageDraw.Draw(canvas).rectangle((x - 2, y - 2, x + 136, y + 241), outline="#2c2c34", width=2)
    canvas.paste(im, (x, y))


def demo_sheet(folder, gap=12, pad=20):
    """All of a set's tiles at panel size: 0-5 on the first row, 6-9, date, month on the second."""
    ims = _load_set(folder)
    rows = [DIGITS[:6], [t for t in DIGITS[6:] + LABEL_TILES if t in ims]]
    sheet = Image.new("RGB", (2 * pad + 6 * 135 + 5 * gap, 2 * pad + 2 * 240 + gap), "#141418")
    for r, tiles in enumerate(rows):
        for c, t in enumerate(tiles):
            _framed(sheet, ims[t], (pad + c * (135 + gap), pad + r * (240 + gap)))
    return sheet


def gallery(folders, cols=5, gap=12, pad=20):
    """One tile per set, reading 1, 2, 3 ... so the README opens with every style at once."""
    rows = -(-len(folders) // cols)
    g = Image.new("RGB", (2 * pad + cols * 135 + (cols - 1) * gap, 2 * pad + rows * 240 + (rows - 1) * gap), "#141418")
    for i, f in enumerate(folders):
        im = _load_set(f)[DIGITS[(i + 1) % 10]]
        _framed(g, im, (pad + (i % cols) * (135 + gap), pad + (i // cols) * (240 + gap)))
    return g


# Order of sets in docs/gallery.png (neighbours contrast); sets not listed go at the end.
GALLERY_ORDER = [
    "nixie-tube", "80s-memphis", "vaporwave-window", "graffiti-chrome-throwup", "christmas-reindeer",
    "lcd-blue-backlit", "graffiti-brick-piece", "split-flap", "dos-text-mode", "80s-sunset-stripes",
    "arcade-pixel-score", "graffiti-shutter-tag", "hanko-tall-seal", "vaporwave-glitch", "nixie-aluminium-panel",
    "90s-slime", "graffiti-stencil", "art-deco-gilt-lacquer", "lcd-dot-matrix-green", "sumi-ink",
]


def sheets(folders):
    out = os.path.join(DOCS_DIR, "previews")
    os.makedirs(out, exist_ok=True)
    for f in folders or sorted(glob.glob(os.path.join(SETS_DIR, "*", ""))):
        f = f.rstrip("/")
        p = os.path.join(out, os.path.basename(f) + ".png")
        demo_sheet(f).save(p, optimize=True)
        print("wrote", os.path.relpath(p, ROOT))
    every = sorted(os.path.basename(d.rstrip("/")) for d in glob.glob(os.path.join(SETS_DIR, "*", "")))
    order = [n for n in GALLERY_ORDER if n in every] + [n for n in every if n not in GALLERY_ORDER]
    p = os.path.join(DOCS_DIR, "gallery.png")
    gallery([os.path.join(SETS_DIR, n) for n in order]).save(p, optimize=True)
    print("wrote", os.path.relpath(p, ROOT))


def fontcheck(names):
    """Sample sheet of digits and label words for each font (catches demo/limited fonts)."""
    sample = "0123456789 DATE MONTH → ←"
    rows = []
    for n in names:
        try:
            f = font(n, 64)
        except OSError as e:
            print(f"  cannot load {n}: {e}")
            continue
        im = Image.new("RGB", (1500, 110), "#ffffff")
        d = ImageDraw.Draw(im)
        d.text((10, 4), n, font=font("dejavu_b", 18), fill="#888888")
        d.text((10, 30), sample, font=f, fill="#000000")
        rows.append(im)
    if not rows:
        sys.exit("no fonts loaded")
    sheet = Image.new("RGB", (1500, 110 * len(rows)), "#ffffff")
    for i, r in enumerate(rows):
        sheet.paste(r, (0, 110 * i))
    out = os.path.join(ROOT, "drafts", "fontcheck.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet.save(out)
    print("wrote", os.path.relpath(out, ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("theme")
    r.add_argument("options", nargs="*")
    r.add_argument("--digits-only", action="store_true")
    s = sub.add_parser("save")
    s.add_argument("src")
    s.add_argument("dest")
    s.add_argument("--force", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("folders", nargs="+")
    sh = sub.add_parser("sheets")
    sh.add_argument("folders", nargs="*")
    fo = sub.add_parser("fonts")
    fo.add_argument("names", nargs="+")
    a = ap.parse_args()
    if a.cmd == "render":
        render(a.theme, a.options, a.digits_only)
    elif a.cmd == "fonts":
        fontcheck(a.names)
    elif a.cmd == "sheets":
        sheets(a.folders)
    elif a.cmd == "save":
        save(a.src, a.dest, a.force)
    else:
        sys.exit(0 if all([check(f) for f in a.folders]) else 1)


if __name__ == "__main__":
    main()
