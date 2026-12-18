"""Retro computer and arcade theme: eight options.

A-D are screens and arcade pixels; E-H are the hardware and its output
(front panel, text-mode window, beige monitor, dot-matrix printout).

Render: python3 tools/clockkit.py render tools/themes/retro_computer.py [OPTION ...]
Saved sets: F -> sets/dos-text-mode/, S -> sets/nixie-tube/, T -> sets/nixie-aluminium-panel/
Options Q-T load OFL fonts from tools/fonts/, which the repo doesn't ship: download
Jura and Antonio from Google Fonts into tools/fonts/ (see FD below) to render them.

No pixel fonts are installed, so this theme carries its own: a hand-made 5x7 bitmap
font (FONT5x7) for the pixel options and a 4x6 stroke font (VEC) for the vector one.
Both cover the digits, the letters needed for captions and DATE/MONTH, and arrows.
"""
import functools
import math
import os
import random

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from clockkit import (H, W, add, arr, blur, font, fx, glyph, hexc, is_label, mask_img, noise, over, ramp, scanlines,
                      text_mask, tile_seed, to_array, to_image, vgrad)

# ---------- 5x7 bitmap font ----------

_F = {
    "0": ".###. #...# #..## #.#.# ##..# #...# .###.",
    "1": "..#.. .##.. ..#.. ..#.. ..#.. ..#.. .###.",
    "2": ".###. #...# ....# ...#. ..#.. .#... #####",
    "3": "##### ...#. ..#.. ...#. ....# #...# .###.",
    "4": "...#. ..##. .#.#. #..#. ##### ...#. ...#.",
    "5": "##### #.... ####. ....# ....# #...# .###.",
    "6": "..##. .#... #.... ####. #...# #...# .###.",
    "7": "##### ....# ...#. ..#.. .#... .#... .#...",
    "8": ".###. #...# #...# .###. #...# #...# .###.",
    "9": ".###. #...# #...# .#### ....# ...#. .##..",
    "A": ".###. #...# #...# ##### #...# #...# #...#",
    "C": ".###. #...# #.... #.... #.... #...# .###.",
    "D": "###.. #..#. #...# #...# #...# #..#. ###..",
    "E": "##### #.... #.... ####. #.... #.... #####",
    "H": "#...# #...# #...# ##### #...# #...# #...#",
    "M": "#...# ##.## #.#.# #.#.# #...# #...# #...#",
    "N": "#...# #...# ##..# #.#.# #..## #...# #...#",
    "O": ".###. #...# #...# #...# #...# #...# .###.",
    "R": "####. #...# #...# ####. #.#.. #..#. #...#",
    "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "Y": "#...# #...# .#.#. ..#.. ..#.. ..#.. ..#..",
    ".": "..... ..... ..... ..... ..... .##.. .##..",
    ">": "#.... .#... ..#.. ...#. ..#.. .#... #....",
    " ": "..... ..... ..... ..... ..... ..... .....",
    "#": "##### ##### ##### ##### ##### ##### #####",  # cursor block
    "→": "......#... ......##.. #########. ########## #########. ......##.. ......#...",
    "←": "...#...... ..##...... .######### ########## .######### ..##...... ...#......",
}
FONT5x7 = {k: np.array([[c == "#" for c in row] for row in v.split()]) for k, v in _F.items()}
WORD = {"date": ("DATE", "→"), "month": ("MONTH", "←")}


def bitmap(text, bold=False):
    """Bool array (7 rows) for `text`, 1 column between characters.
    bold ORs each glyph with itself shifted right, like 8-bit home computer fonts."""
    parts = []
    for ch in text:
        g = FONT5x7[ch]
        if bold:
            g = np.hstack([g, np.zeros((7, 1), bool)])
            g = g | np.roll(g, 1, axis=1)
        parts += [g, np.zeros((7, 1), bool)]
    return np.hstack(parts[:-1])


def snap(v, q=4):
    """Round to whole panel pixels (4 px at 4x) so pixel edges stay crisp."""
    return int(round(v / q) * q)


def place(bm, cell, center):
    """Cells (x, y, size, row_frac) for a bitmap centred on `center`."""
    rows, cols = bm.shape
    x0, y0 = snap(center[0] - cols * cell / 2), snap(center[1] - rows * cell / 2)
    return [(x0 + c * cell, y0 + r * cell, cell, r / (rows - 1)) for r, c in zip(*np.nonzero(bm))]


def pixel_glyph(tile, cell, center, word_cell, arrow_cell, bold=False):
    """The tile's main glyph as pixel cells: a big digit, or a word with an arrow below."""
    if not is_label(tile):
        return place(bitmap(tile, bold), cell, center)
    word, arrow = WORD[tile]
    gap = 2 * word_cell
    total = 7 * word_cell + gap + 7 * arrow_cell
    top = center[1] - total / 2
    return (place(bitmap(word, bold), word_cell, (center[0], top + 3.5 * word_cell))
            + place(bitmap(arrow), arrow_cell, (center[0], top + 7 * word_cell + gap + 3.5 * arrow_cell)))


def cells_mask(cells, inset=0, radius=0, dx=0, dy=0):
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for x, y, s, _ in cells:
        box = (x + inset + dx, y + inset + dy, x + s - inset - 1 + dx, y + s - inset - 1 + dy)
        if radius:
            d.rounded_rectangle(box, radius=radius, fill=255)
        else:
            d.rectangle(box, fill=255)
    return m


def vignette(img, strength=0.55):
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
    return img * (1 - strength * np.clip(r - 0.55, 0, 1) ** 1.5)[..., None]


# ---------- A: green phosphor terminal ----------

def opt_a(tile):
    img = np.zeros((H, W, 3)) + hexc("#020a04")
    cells = pixel_glyph(tile, 68, (W / 2, H * 0.45), 16, 32)
    dots = cells_mask(cells, inset=2 if is_label(tile) else 7, radius=4 if is_label(tile) else 14)
    # phosphor bloom, then the dots themselves
    img = add(img, hexc("#0f8a2e"), arr(blur(dots, 60)) * 0.55)
    img = add(img, hexc("#22ff66"), arr(blur(dots, 16)) * 0.75)
    img = over(img, hexc("#39ff7a"), arr(dots))
    img = add(img, hexc("#c8ffd8"), arr(cells_mask(cells, inset=5 if is_label(tile) else 22, radius=3 if is_label(tile) else 8)) * 0.55)

    # prompt with block cursor at the bottom
    p = place(bitmap(">"), 12, (W / 2 - 54, H * 0.88)) + place(bitmap("#"), 12, (W / 2 + 30, H * 0.88))
    pm = cells_mask(p)
    img = add(img, hexc("#22ff66"), arr(blur(pm, 10)) * 0.5)
    img = over(img, hexc("#2fe86a"), arr(pm) * 0.85)

    img = scanlines(img, 0.32)
    img = vignette(img)
    return to_image(noise(img, 0.012, seed=tile_seed(tile)))


# ---------- B: arcade rainbow blocks ----------

SPRITES = {
    "heart": (" .rr.rr. rwrrrrr rrrrrrr rrrrrrr .rrrrr. ..rrr.. ...r...",
              {"r": "#ff2a4d", "w": "#ffd6de"}),
    "coin": ("..oooo.. .oyyyyo. oyywyyyo oyywyyyo oyywyyyo oyyyyyyo .oyyyyo. ..oooo..",
             {"o": "#e07b00", "y": "#ffd23f", "w": "#fff7c2"}),
    "gem": (".ccccc. cwccccC CCCCCCC .cccCC. ..ccC.. ...C...",
            {"c": "#33e1ff", "C": "#1673e0", "w": "#e8fbff"}),
    "star": ("...y... ..yyy.. yyyyyyy .yyyyy. ..yyy.. .yy.yy. yy...yy",
             {"y": "#ffe14a"}),
    "bomb": (".....y. ....o.y ..kkk.. .kwkkk. kwkkkkk kkkkkkk .kkkkk. ..kkk..",
             {"k": "#5a4fa8", "w": "#c9c2ff", "o": "#ff8a2a", "y": "#ffe14a"}),
}
SPRITE_ORDER = ["heart", "coin", "gem", "star", "bomb"]
RAINBOW = ["#ff3b5c", "#ff7a2f", "#ffd23f", "#4be36a", "#2fd5ff", "#4f7dff", "#b25cff"]


def draw_sprite(img, name, cell, center):
    rows, pal = SPRITES[name]
    rows = rows.split()
    h, w = len(rows), max(len(r) for r in rows)
    x0, y0 = snap(center[0] - w * cell / 2), snap(center[1] - h * cell / 2)
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            if ch in pal:
                d.rectangle((x0 + c * cell, y0 + r * cell, x0 + (c + 1) * cell - 1, y0 + (r + 1) * cell - 1), fill=pal[ch])
    return np.asarray(pil, np.float32) / 255


def opt_b(tile):
    rng = random.Random(500 + tile_seed(tile))
    img = vgrad([(0, "#000000"), (0.7, "#07031a"), (1, "#140838")])
    # starfield: single panel pixels and a few plus-shaped twinklers
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    for _ in range(38):
        x, y = snap(rng.uniform(0, W - 8)), snap(rng.uniform(0, H - 8))
        col = rng.choice(["#ffffff", "#9fb4ff", "#ffd6f5", "#7a7a9a"])
        d.rectangle((x, y, x + 3, y + 3), fill=col)
    for _ in range(3):
        x, y = snap(rng.uniform(24, W - 24)), snap(rng.uniform(24, H - 24))
        d.rectangle((x - 8, y, x + 11, y + 3), fill="#ffffff")
        d.rectangle((x, y - 8, x + 3, y + 11), fill="#ffffff")
    img = np.asarray(pil, np.float32) / 255

    cells = pixel_glyph(tile, 64, (W / 2, H * 0.42), 16, 32)
    k = fx(tile)
    s = cells[0][2]
    # hard drop shadow
    img = over(img, hexc("#2a0f5c"), arr(cells_mask(cells, dx=round(s * 0.3), dy=round(s * 0.3))))
    # blocks coloured by row, each with a bevel
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    for x, y, sz, rf in cells:
        base = ramp(np.array(rf), [(i / 6, c) for i, c in enumerate(RAINBOW)])
        lit = tuple(int(255 * min(1, v * 0.55 + 0.45)) for v in base)
        dark = tuple(int(255 * v * 0.55) for v in base)
        mid = tuple(int(255 * v) for v in base)
        b = max(4, snap(sz * 0.16))
        d.rectangle((x, y, x + sz - 1, y + sz - 1), fill=dark)
        d.rectangle((x, y, x + sz - 1 - b, y + sz - 1 - b), fill=lit)
        d.rectangle((x + b, y + b, x + sz - 1 - b, y + sz - 1 - b), fill=mid)
    img = np.asarray(pil, np.float32) / 255
    # thin black grout between blocks so they read as separate pixels
    grid = np.zeros((H, W), bool)
    for x, y, sz, _ in cells:
        grid[y:y + sz, x:x + 4] = True
        grid[y:y + 4, x:x + sz] = True
    img = over(img, hexc("#000000"), grid[..., None] * 0.6 * k)

    img = draw_sprite(img, SPRITE_ORDER[tile_seed(tile) % len(SPRITE_ORDER)], 16, (W / 2, H * 0.86))
    return to_image(img)


# ---------- C: 8-bit home computer boot screen ----------

def opt_c(tile):
    border, screen, ink = hexc("#8a7ff0"), hexc("#3527a6"), hexc("#a99eff")
    bw = 36
    img = np.zeros((H, W, 3)) + border
    yy, xx = np.mgrid[0:H, 0:W]
    inside = ((xx >= bw) & (xx < W - bw) & (yy >= 96) & (yy < H - 96))[..., None]
    img = np.where(inside, screen, img)

    cells = pixel_glyph(tile, 64, (W / 2, H * 0.53), 12, 28, bold=True)
    img = over(img, ink, arr(cells_mask(cells)))

    # "READY." at the top of the screen and a cursor block under the digit
    top = place(bitmap("READY."), 12, (W / 2, 96 + 60))
    img = over(img, ink, arr(cells_mask(top)))
    cur = place(bitmap("#"), 12, (bw + 12 + 30, H - 96 - 60))
    img = over(img, ink, arr(cells_mask(cur)))
    img = scanlines(img, 0.10)
    return to_image(img)


# ---------- D: vector arcade ----------

VEC = {  # strokes on a 4 x 6 grid (y down)
    "0": [[(0, 0), (4, 0), (4, 6), (0, 6), (0, 0)], [(0, 6), (4, 0)]],
    "1": [[(1, 1), (2, 0), (2, 6)], [(1, 6), (3, 6)]],
    "2": [[(0, 0), (4, 0), (4, 3), (0, 3), (0, 6), (4, 6)]],
    "3": [[(0, 0), (4, 0), (4, 6), (0, 6)], [(1, 3), (4, 3)]],
    "4": [[(3, 6), (3, 0), (0, 4), (4, 4)]],
    "5": [[(4, 0), (0, 0), (0, 3), (4, 3), (4, 6), (0, 6)]],
    "6": [[(4, 0), (0, 0), (0, 6), (4, 6), (4, 3), (0, 3)]],
    "7": [[(0, 0), (4, 0), (1.5, 6)]],
    "8": [[(0, 0), (4, 0), (4, 6), (0, 6), (0, 0)], [(0, 3), (4, 3)]],
    "9": [[(4, 3), (0, 3), (0, 0), (4, 0), (4, 6), (0, 6)]],
    "D": [[(0, 0), (2, 0), (4, 2), (4, 4), (2, 6), (0, 6), (0, 0)]],
    "A": [[(0, 6), (0, 2), (2, 0), (4, 2), (4, 6)], [(0, 4), (4, 4)]],
    "T": [[(0, 0), (4, 0)], [(2, 0), (2, 6)]],
    "E": [[(4, 0), (0, 0), (0, 6), (4, 6)], [(0, 3), (3, 3)]],
    "M": [[(0, 6), (0, 0), (2, 2), (4, 0), (4, 6)]],
    "O": [[(0, 0), (4, 0), (4, 6), (0, 6), (0, 0)]],
    "N": [[(0, 6), (0, 0), (4, 6), (4, 0)]],
    "H": [[(0, 0), (0, 6)], [(4, 0), (4, 6)], [(0, 3), (4, 3)]],
    "→": [[(0, 3), (4, 3)], [(2, 1), (4, 3), (2, 5)]],
    "←": [[(4, 3), (0, 3)], [(2, 1), (0, 3), (2, 5)]],
}


def vec_text(text, scale, center, width, dots=False):
    """Mask of stroke-font text; with dots=True only the vertices (bright beam-dwell points)."""
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    n = len(text)
    tw = (4 * n + 2 * (n - 1)) * scale
    x0, y0 = center[0] - tw / 2, center[1] - 3 * scale
    r = width / 2
    for i, ch in enumerate(text):
        ox = x0 + i * 6 * scale
        for stroke in VEC[ch]:
            pts = [(ox + x * scale, y0 + y * scale) for x, y in stroke]
            if not dots:
                d.line(pts, fill=255, width=round(width), joint="curve")
            for px, py in pts:
                rr = r * (1.25 if dots else 1)
                d.ellipse((px - rr, py - rr, px + rr, py + rr), fill=255)
    return m


def vec_glyph(tile, center, dots=False):
    if not is_label(tile):
        return vec_text(tile, 78, center, 18, dots)
    word, arrow = WORD[tile]
    a = vec_text(word, 15, (center[0], center[1] - 70), 10, dots)
    b = vec_text(arrow, 26, (center[0], center[1] + 90), 12, dots)
    return Image.fromarray(np.maximum(np.asarray(a), np.asarray(b)))


def mountains_mask():
    """Vector mountain range along the bottom, periodic in W so it joins up tube to tube."""
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    base = H * 0.86
    xs = np.linspace(0, W, 10)
    ys = base - 70 * np.abs(np.sin(xs / W * 3 * math.pi)) - 40 * np.abs(np.sin(xs / W * 7 * math.pi + 0.6))
    ys[-1] = ys[0]
    pts = list(zip(xs, ys))
    d.line(pts, fill=255, width=7, joint="curve")
    # flat ground line below the ridge
    d.line([(0, base + 40), (W, base + 40)], fill=255, width=8)
    return m


def opt_d(tile):
    rng = random.Random(900 + tile_seed(tile))
    img = np.zeros((H, W, 3))
    # sparse dot stars in the upper part
    st = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(st)
    for _ in range(26):
        x, y = rng.uniform(8, W - 8), rng.uniform(8, H * 0.7)
        rr = rng.choice([3, 3, 4, 6])
        d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=rng.randint(120, 255))
    img = add(img, hexc("#cfe6ff"), arr(st))

    mt = mountains_mask()
    img = add(img, hexc("#19ff8c"), arr(blur(mt, 10)) * 0.7)
    img = add(img, hexc("#8bffc4"), arr(mt))

    c = (W / 2, H * 0.43)
    g = vec_glyph(tile, c)
    img = add(img, hexc("#1ec8ff"), arr(blur(g, 40)) * 0.7)
    img = add(img, hexc("#2fd8ff"), arr(blur(g, 12)) * 1.0)
    img = over(img, hexc("#bff4ff"), arr(g))
    img = add(img, hexc("#ffffff"), arr(blur(vec_glyph(tile, c, dots=True), 3)) * 0.8)
    return to_image(noise(img, 0.01, seed=tile_seed(tile)))


# ---------- E: minicomputer front panel ----------

PANEL_BANDS = ["#c9561c", "#c9561c", "#6e2015", "#6e2015"]  # pairs of switches share a colour


def bits(tile):
    if tile == "date":
        return [1, 0, 1, 0]
    if tile == "month":
        return [0, 1, 0, 1]
    n = int(tile)
    return [(n >> b) & 1 for b in (3, 2, 1, 0)]


def opt_e(tile):
    img = vgrad([(0, "#1f1712"), (1, "#130e0b")])
    # brushed metal: the same faint horizontal streaks on every tile
    img = img + np.random.default_rng(42).normal(0, 0.008, (H, 1, 1))

    # silkscreened digit
    fill = glyph(tile, "narrow_b", W * 0.80, 500, (W / 2, 300))
    img = over(img, hexc("#efe2bf"), arr(fill))

    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    d.rectangle((0, 592, W, 599), fill="#efe2bf")  # rule across the panel, lines up tube to tube
    wf = font("narrow_b", 46)
    on = bits(tile)
    col_w = W / 4
    for i, b in enumerate(on):
        cx = col_w * (i + 0.5)
        d.text((cx, 640), str(8 >> i), font=wf, fill="#efe2bf", anchor="mm")
        # switch band and toggle paddle
        d.rectangle((col_w * i + 6, 788, col_w * (i + 1) - 6, 944), fill=PANEL_BANDS[i])
        d.rounded_rectangle((cx - 30, 846, cx + 30, 886), radius=10, fill="#1a120d")
        y0, y1 = (796, 872) if b else (860, 936)
        d.rounded_rectangle((cx - 24, y0, cx + 24, y1), radius=10, fill="#b9ad90")
        d.rounded_rectangle((cx - 24, y0, cx + 20, y1 - 6), radius=10, fill="#f3ead2")
        # lamp bezel
        d.ellipse((cx - 38, 682, cx + 38, 758), fill="#080605")
    img = to_array(pil)

    # lamps: lit ones glow amber, unlit ones are dark glass with a glint
    lit, dark, glint = (Image.new("L", (W, H), 0) for _ in range(3))
    dl, dd, dg = ImageDraw.Draw(lit), ImageDraw.Draw(dark), ImageDraw.Draw(glint)
    for i, b in enumerate(on):
        cx = col_w * (i + 0.5)
        (dl if b else dd).ellipse((cx - 30, 690, cx + 30, 750), fill=255)
        if not b:
            dg.ellipse((cx - 16, 700, cx - 4, 712), fill=255)
    img = over(img, hexc("#3d2b20"), arr(dark))
    img = add(img, hexc("#6b5444"), arr(blur(glint, 2)) * 0.8)
    img = add(img, hexc("#ff7a14"), arr(blur(lit, 34)) * 0.9)
    img = over(img, hexc("#ffb347"), arr(lit))
    img = add(img, hexc("#fff4cf"), arr(blur(lit, 10)) * arr(lit) * 0.9)
    return to_image(img)


# ---------- F: text-mode window (CGA palette, ANSI-art digit) ----------

def checker(phase=0):
    """1-panel-pixel checkerboard, the look of the shade characters."""
    yy, xx = np.mgrid[0:H, 0:W]
    return ((xx // 4 + yy // 4 + phase) % 2 == 0)[..., None]


def opt_f(tile):
    # desktop: sparse grey dots on black, a dark version of the classic shaded desktop
    yy, xx = np.mgrid[0:H, 0:W]
    dots = ((xx // 4) % 2 == 0) & ((yy // 4) % 4 == 0) & ((xx // 8 + yy // 16) % 2 == 0)
    img = np.where(dots[..., None], hexc("#555555"), hexc("#000000"))

    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    mf = font("mono_b", 36)
    # menu bar and status bar
    d.rectangle((0, 0, W, 39), fill="#aaaaaa")
    d.text((14, 20), "≡  File  Edit", font=mf, fill="#000000", anchor="lm")
    d.rectangle((0, H - 40, W, H), fill="#aaaaaa")
    d.text((14, H - 20), "F1", font=mf, fill="#aa0000", anchor="lm")
    d.text((14 + 3 * 22, H - 20), "Help", font=mf, fill="#000000", anchor="lm")
    # window: drop shadow, blue body, double frame, close button and title
    win = (20, 80, 500, 880)
    d.rectangle((win[0] + 20, win[1] + 40, win[2] + 20, win[3] + 40), fill="#000000")
    d.rectangle(win, fill="#0000aa")
    for inset in (4, 16):
        d.rectangle((win[0] + inset, win[1] + inset, win[2] - inset, win[3] - inset), outline="#ffffff", width=6)
    title = f" {tile.upper()}.TXT "
    tb = d.textbbox((W / 2 - 10, win[1] + 13), title, font=mf, anchor="mm")
    d.rectangle((tb[0], win[1], tb[2], win[1] + 26), fill="#0000aa")
    d.text((W / 2 - 10, win[1] + 13), title, font=mf, fill="#ffffff", anchor="mm")
    d.rectangle((50, win[1], 116, win[1] + 26), fill="#0000aa")
    d.text((52, win[1] + 13), "[", font=mf, fill="#ffffff", anchor="lm")
    d.text((74, win[1] + 13), "■", font=mf, fill="#55ff55", anchor="lm")
    d.text((96, win[1] + 13), "]", font=mf, fill="#ffffff", anchor="lm")
    img = to_array(pil)

    c = (W / 2 - 10, 486)
    if is_label(tile):
        body = arr(cells_mask(pixel_glyph(tile, 0, c, 12, 28, bold=True)))[..., 0] > 0.5
        half = np.zeros_like(body)
        sh = 8
    else:
        # rasterise the digit onto 20 x 20 half-character cells (text mode with half blocks)
        m = arr(glyph(tile, "sans_b", 340, 600, c))[..., 0]
        cov = m.reshape(H // 20, 20, W // 20, 20).mean(axis=(1, 3))
        up = lambda a: np.kron(a, np.ones((20, 20))) > 0.5  # noqa: E731
        body, half = up(cov > 0.55), up((cov > 0.22) & (cov <= 0.55))
        sh = 20
    ys = np.nonzero((body | half).any(axis=1))[0]
    t = np.clip((np.arange(H) - ys[0]) / max(1, ys[-1] - ys[0]), 0, 1)[:, None, None] + np.zeros((1, W, 1))
    # stepped CGA colours with a dithered row where two colours meet
    ck = checker()
    col = np.where(t < 0.18, hexc("#ffffff"), hexc("#55ffff"))
    col = np.where((t >= 0.18) & (t < 0.24) & ck, hexc("#ffffff"), col)
    col = np.where(t >= 0.62, hexc("#00aaaa"), col)
    col = np.where((t >= 0.62) & (t < 0.68) & ck, hexc("#55ffff"), col)

    shadow = np.roll(np.roll(body | half, sh, axis=0), sh, axis=1)
    img = over(img, hexc("#000000"), shadow[..., None] * 1.0)
    img = over(img, col, body[..., None] * 1.0)
    img = over(img, col, (half[..., None] & ck) * 1.0)
    return to_image(img)


# ---------- G: beige all-in-one monitor ----------

def rrect(box, r):
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).rounded_rectangle(box, radius=r, fill=255)
    return m


def opt_g(tile):
    img = noise(vgrad([(0, "#e4d9be"), (1, "#cdbf9e")]), 0.008, seed=7)

    # recessed bezel: shadowed along the top-left inner edge, lit along the bottom-right
    bez = rrect((38, 38, 502, 748), 50)
    img = over(img, hexc("#c3b593"), arr(bez))
    inner_tl = np.clip(arr(bez) - arr(rrect((46, 46, 510, 756), 50)), 0, 1)
    inner_br = np.clip(arr(bez) - arr(rrect((30, 30, 494, 740), 50)), 0, 1)
    img = over(img, hexc("#8f8265"), arr(blur(mask_img(inner_tl), 2)))
    img = over(img, hexc("#f2ead6"), arr(blur(mask_img(inner_br), 2)) * 0.8)

    # the CRT glass, darker toward its curved edges
    scr = rrect((64, 64, 476, 722), 44)
    sa = arr(blur(scr, 2))
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((xx - 270) / 230) ** 2 + ((yy - 393) / 360) ** 2)
    glass = (hexc("#151d17") * (1 - 0.6 * np.clip(r - 0.5, 0, 1))[..., None])
    screen = glass.copy()

    # amber phosphor digit
    fill = glyph(tile, "mono_b", 330, 470, (270, 378))
    screen = add(screen, hexc("#ff6a00"), arr(blur(fill, 34)) * 0.55)
    screen = add(screen, hexc("#ff9a10"), arr(blur(fill, 9)) * 0.7)
    screen = over(screen, hexc("#ffb733"), arr(fill))
    screen = add(screen, hexc("#fff0c0"), arr(blur(fill, 3)) * arr(fill) * 0.35)
    cur = rrect((360, 650, 412, 664), 0)
    screen = add(screen, hexc("#ff9a10"), arr(blur(cur, 8)) * 0.5)
    screen = over(screen, hexc("#ffb733"), arr(cur))
    screen = scanlines(screen, 0.28)
    # soft glare in the top-left of the glass
    gl = Image.new("L", (W, H), 0)
    ImageDraw.Draw(gl).ellipse((60, 40, 300, 240), fill=255)
    screen = add(screen, hexc("#ffffff"), arr(blur(gl, 60)) * 0.07)
    img = over(img, screen, sa)

    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    # case seam, floppy drive slot with eject button, power LED, vents
    d.rectangle((0, 776, W, 779), fill="#a99b7a")
    d.rectangle((0, 780, W, 782), fill="#f1e9d4")
    d.rounded_rectangle((170, 818, 450, 846), radius=12, fill="#3a3326")
    d.rectangle((182, 830, 438, 836), fill="#14110c")
    d.rectangle((174, 848, 446, 851), fill="#f1e9d4")
    d.rounded_rectangle((404, 860, 446, 874), radius=4, fill="#b3a684")
    for y in range(900, 960, 18):
        d.rectangle((0, y, W, y + 5), fill="#a89a79")
        d.rectangle((0, y + 6, W, y + 7), fill="#efe6cf")
    img = to_array(pil)
    led = Image.new("L", (W, H), 0)
    ImageDraw.Draw(led).ellipse((84, 822, 104, 842), fill=255)
    img = add(img, hexc("#2bff5a"), arr(blur(led, 10)) * 0.5)
    img = over(img, hexc("#5cff7c"), arr(led))
    return to_image(img)


# ---------- H: dot-matrix printout on tractor-feed paper ----------

def opt_h(tile):
    rng = random.Random(700 + tile_seed(tile))
    yy, xx = np.mgrid[0:H, 0:W]
    m0, m1 = 64, W - 64
    band = ((yy // 80) % 2 == 1) & (xx > m0) & (xx < m1)
    img = np.where(band[..., None], hexc("#cfe6c6"), hexc("#fbfbf3"))
    img = noise(img, 0.012, seed=3)

    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    # perforations: margin strips and the page fold, then the sprocket holes
    for x in (m0, m1):
        for y in range(0, H, 20):
            d.rectangle((x - 2, y, x + 1, y + 11), fill="#b9b9aa")
    for x in range(0, W, 20):
        d.rectangle((x, 878, x + 11, 881), fill="#b9b9aa")
    for x in (32, W - 32):
        for y in range(30, H, 60):
            d.ellipse((x - 14, y - 14, x + 14, y + 14), fill="#000000")
    img = to_array(pil)

    # the digit, struck as overlapping round dots of ribbon ink
    k = fx(tile)
    pitch = 16 if k == 1 else 8
    m = arr(glyph(tile, "sans_b", 370, 560, (W / 2, 450)))[..., 0]
    ink = Image.new("L", (W, H), 0)
    di = ImageDraw.Draw(ink)
    rad = pitch * 0.58
    for y in range(pitch // 2, H, pitch):
        for x in range(pitch // 2, W, pitch):
            if m[y, x] > 0.5:
                jx, jy = rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)
                di.ellipse((x + jx - rad, y + jy - rad, x + jx + rad, y + jy + rad), fill=rng.randint(225, 255))
    a = arr(blur(ink, 1.2))
    # a worn stripe of ribbon prints a little lighter
    y0 = rng.uniform(250, 650)
    a = a * (1 - 0.18 * np.exp(-((yy[..., None] - y0) / 26) ** 2))
    img = over(img, hexc("#1b1c24"), a * 0.97)
    return to_image(img)


# ---------- I-L: variations on the binary front panel (E) ----------

def draw_lamps(img, centres, on, r, lit="#ffb347", halo="#ff7a14", off="#3d2b20", glint="#6b5444", halo_r=34):
    """Round lamps: lit ones glow, unlit ones are dark glass with a small glint."""
    lm, dm, gm = (Image.new("L", (W, H), 0) for _ in range(3))
    dl, dd, dg = ImageDraw.Draw(lm), ImageDraw.Draw(dm), ImageDraw.Draw(gm)
    for (cx, cy), b in zip(centres, on):
        (dl if b else dd).ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
        if not b:
            g = r * 0.22
            dg.ellipse((cx - r * 0.5 - g, cy - r * 0.5 - g, cx - r * 0.5 + g, cy - r * 0.5 + g), fill=255)
    img = over(img, hexc(off), arr(dm))
    img = add(img, hexc(glint), arr(blur(gm, 2)) * 0.8)
    img = add(img, hexc(halo), arr(blur(lm, halo_r)) * 0.9)
    img = over(img, hexc(lit), arr(lm))
    img = add(img, hexc("#fff4cf"), arr(blur(lm, r / 3)) * arr(lm) * 0.9)
    return img


def col_x(i, n=4):
    return W / n * (i + 0.5)


# I: amber-lit legend on black, chrome bat-handle toggles, no panel paint (floats)

def opt_i(tile):
    img = np.zeros((H, W, 3)) + hexc("#050403")
    fill = glyph(tile, "narrow_b", W * 0.80, 500, (W / 2, 300))
    img = add(img, hexc("#ff5a00"), arr(blur(fill, 44)) * 0.55)
    img = add(img, hexc("#ff8a10"), arr(blur(fill, 12)) * 0.8)
    img = over(img, hexc("#ffb347"), arr(fill))
    img = add(img, hexc("#fff0c8"), arr(blur(fill, 4)) * arr(fill) * 0.45)

    on = bits(tile)
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    wf = font("narrow_b", 46)
    for i, b in enumerate(on):
        cx = col_x(i)
        d.text((cx, 636), str(8 >> i), font=wf, fill="#a8661c", anchor="mm")
        d.ellipse((cx - 36, 664, cx + 36, 736), fill="#16120f")
        # toggle: knurled nut, then a tapered chrome bat pointing up (1) or down (0)
        cy, tip = 862, (-70 if b else 70)
        d.ellipse((cx - 34, cy - 34, cx + 34, cy + 34), fill="#55555c")
        d.ellipse((cx - 25, cy - 25, cx + 25, cy + 25), fill="#9a9aa3")
        d.polygon([(cx - 9, cy), (cx + 9, cy), (cx + 14, cy + tip), (cx - 14, cy + tip)], fill="#c9c9d2")
        d.polygon([(cx + 3, cy), (cx + 9, cy), (cx + 14, cy + tip), (cx + 6, cy + tip)], fill="#7d7d86")
        d.ellipse((cx - 17, cy + tip - 17, cx + 17, cy + tip + 17), fill="#e6e6ee")
        d.ellipse((cx - 9, cy + tip - 12, cx + 1, cy + tip - 2), fill="#ffffff")
    img = to_array(pil)
    img = draw_lamps(img, [(col_x(i), 700) for i in range(4)], on, 30, off="#2a201a")
    return to_image(img)


# J: binary first -- four big lamps stacked down the tile, the decimal digit small on top

def opt_j(tile):
    img = vgrad([(0, "#1f1712"), (1, "#130e0b")])
    img = img + np.random.default_rng(42).normal(0, 0.008, (H, 1, 1))
    if is_label(tile):
        fill = glyph(tile, "narrow_b", 470, 300, (W / 2, 150))
    else:
        fill = glyph(tile, "narrow_b", 300, 200, (W / 2, 140))
    img = over(img, hexc("#efe2bf"), arr(fill))

    on = bits(tile)
    rows = [340, 500, 660, 820]
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    d.rectangle((0, 262, W, 269), fill="#efe2bf")
    wf = font("narrow_b", 80)
    for i, (cy, b) in enumerate(zip(rows, on)):
        d.text((78, cy), str(8 >> i), font=wf, fill="#efe2bf", anchor="mm")
        d.ellipse((230 - 66, cy - 66, 230 + 66, cy + 66), fill="#080605")
        d.rectangle((340, cy - 72, 520, cy + 72), fill=PANEL_BANDS[i])
        d.rounded_rectangle((398, cy - 18, 462, cy + 18), radius=10, fill="#1a120d")
        y0, y1 = (cy - 64, cy + 6) if b else (cy - 6, cy + 64)
        d.rounded_rectangle((404, y0, 456, y1), radius=10, fill="#b9ad90")
        d.rounded_rectangle((404, y0, 452, y1 - 6), radius=10, fill="#f3ead2")
    img = to_array(pil)
    img = draw_lamps(img, [(230, cy) for cy in rows], on, 56, halo_r=50)
    return to_image(img)


# K: magenta and purple console, red LEDs, white digit

def opt_k(tile):
    img = vgrad([(0, "#2e163b"), (1, "#1b0c24")])
    fill = glyph(tile, "fira_b", W * 0.80, 480, (W / 2, 296))
    img = over(img, hexc("#f6f0fb"), arr(fill))

    on = bits(tile)
    bands = ["#d2347f", "#d2347f", "#6a2c94", "#6a2c94"]
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    d.rectangle((0, 0, W, 15), fill="#d2347f")
    d.rectangle((0, 592, W / 2, 599), fill="#d2347f")
    d.rectangle((W / 2, 592, W, 599), fill="#8a3fc0")
    wf = font("fira_b", 46)
    for i, b in enumerate(on):
        cx = col_x(i)
        d.text((cx, 640), str(8 >> i), font=wf, fill="#e9dcf2", anchor="mm")
        d.ellipse((cx - 26, 694, cx + 26, 746), fill="#0c0610")
        d.rectangle((col_x(i) - W / 8 + 6, 788, col_x(i) + W / 8 - 6, 944), fill=bands[i])
        d.rounded_rectangle((cx - 30, 846, cx + 30, 886), radius=10, fill="#140a1a")
        y0, y1 = (796, 872) if b else (860, 936)
        d.rounded_rectangle((cx - 24, y0, cx + 24, y1), radius=10, fill="#bdb4c6")
        d.rounded_rectangle((cx - 24, y0, cx + 20, y1 - 6), radius=10, fill="#fbf8ff")
    img = to_array(pil)
    img = draw_lamps(img, [(col_x(i), 720) for i in range(4)], on, 20, lit="#ff3b30", halo="#ff1a1a",
                     off="#4a1218", glint="#8a3a40", halo_r=26)
    return to_image(img)


# L: 1960s mainframe console -- warm grey, square lit pushbuttons, black rockers

def opt_l(tile):
    img = noise(vgrad([(0, "#e0dacb"), (1, "#cfc8b6")]), 0.006, seed=11)
    fill = glyph(tile, "sans_b", W * 0.78, 480, (W / 2, 296))
    img = over(img, hexc("#26262b"), arr(fill))

    on = bits(tile)
    lit = ["#fff7dc", "#ffe066", "#7dff8a", "#ff6b5a"]
    dim = ["#8f8a7e", "#8f8862", "#6f8a6e", "#8f6a64"]
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    d.rectangle((0, 590, W, 597), fill="#26262b")
    d.rectangle((0, 776, W, H), fill="#2b2b30")  # dark switch strip, lines up tube to tube
    d.rectangle((0, 776, W, 781), fill="#45454c")
    glowm = Image.new("L", (W, H), 0)
    dgm = ImageDraw.Draw(glowm)
    wf = font("sans_b", 46)
    for i, b in enumerate(on):
        cx = col_x(i)
        box = (cx - 50, 640, cx + 50, 740)
        d.rectangle((box[0] - 7, box[1] - 7, box[2] + 7, box[3] + 7), fill="#3a3a40")
        d.rectangle(box, fill=lit[i] if b else dim[i])
        if b:
            dgm.rectangle(box, fill=255)
        # rocker: the pressed end is shaded, the raised end catches the light
        r0, r1 = (800, 936)
        d.rounded_rectangle((cx - 30, r0, cx + 30, r1), radius=8, fill="#0e0e10")
        mid = (r0 + r1) / 2
        up = (cx - 24, r0 + 6, cx + 24, mid) if b else (cx - 24, mid, cx + 24, r1 - 6)
        dn = (cx - 24, mid, cx + 24, r1 - 6) if b else (cx - 24, r0 + 6, cx + 24, mid)
        d.rectangle(dn, fill="#1c1c20")
        d.rectangle(up, fill="#4a4a52")
        d.rectangle((up[0], up[1] if b else up[3] - 6, up[2], (up[1] if b else up[3] - 6) + 5), fill="#7a7a84")
    img = to_array(pil)
    img = add(img, hexc("#fff2b0"), arr(blur(glowm, 26)) * 0.35)
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    for i, b in enumerate(on):
        d.text((col_x(i), 690), str(8 >> i), font=wf, fill="#26262b" if b else "#6e6a60", anchor="mm")
    return pil


# ---------- M-P: front panels with hand-built retro typefaces ----------
# No retro fonts are installed, so these three are drawn here:
#   MICR   blocky "cheque computer" digits (heavy lower strokes, like 1960s-70s bank/OCR faces)
#   SQUARE rounded-square 70s space-age face, from the VEC paths drawn thick and rounded
#   LEROY  monoline engineering lettering with real curves (panel engraving, Nixie wires)

_M = {
    "0": ".#####. .#...#. .#...#. .#...#. ##...## ##...## ##...## ##...## #######",
    "1": ".###... ...#... ...#... ...#... ..####. ..####. ..####. ..####. ..####.",
    "2": "#####.. ....#.. ....#.. ....#.. ####### ##..... ##..... ##..... #######",
    "3": "#####.. ....#.. ....#.. ..###.. ..##### ....### ....### ....### #######",
    "4": "##..#.. ##..#.. ##..#.. ##..#.. ####### ....### ....### ....### ....###",
    "5": "#####.. #...... #...... #...... ####### ....### ....### ....### #######",
    "6": ".#####. .#..... .#..... .#..... ####### ##...## ##...## ##...## #######",
    "7": "####### ......# ......# ......# ....### ....### ....### ....### ....###",
    "8": ".####.. .#..#.. .#..#.. .#..#.. ####### ##...## ##...## ##...## #######",
    "9": "#####.. #...#.. #...#.. #...#.. ####### ....### ....### ....### ....###",
    "A": ".###. .#.#. .#.#. ##### ##.## ##.## ##.##",
    "D": "###.. #..#. #...# #...# ##..# ##.#. ###..",
    "E": "##### #.... #.... ####. ##... ##... #####",
    "H": "#...# #...# #...# ##### ##.## ##.## ##.##",
    "M": "#...# ##.## #.#.# #...# ##.## ##.## ##.##",
    "N": "#...# ##..# #.#.# #..## ##.## ##.## ##.##",
    "O": "##### #...# #...# #...# ##.## ##.## #####",
    "T": "##### ..#.. ..#.. ..#.. .###. .###. .###.",
}
MICR = {k: np.array([[c == "#" for c in row] for row in v.split()]) for k, v in _M.items()}
MICR["→"], MICR["←"] = FONT5x7["→"], FONT5x7["←"]


def micr_raw(text, h):
    """Tight mask of MICR-style text, `h` px tall."""
    rows = max(MICR[c].shape[0] for c in text)
    parts = []
    for c in text:
        g = MICR[c]
        g = np.vstack([np.zeros((rows - g.shape[0], g.shape[1]), bool), g])
        parts += [g, np.zeros((rows, 1), bool)]
    bm = np.hstack(parts[:-1])
    cell = h / rows
    return Image.fromarray(np.uint8(bm) * 255).resize((max(1, round(bm.shape[1] * cell)), max(1, round(h))), Image.NEAREST)


def arc(cx, cy, rx, ry, a0, a1, n=48):
    """Points on an elliptical arc; angles in degrees, y down (270 = top, 360 = right)."""
    t = np.radians(np.linspace(a0, a1, n))
    return [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in t]


SQUARE = dict(VEC)
SQUARE.update({
    "0": [[(0, 0), (4, 0), (4, 6), (0, 6), (0, 0)]],
    "1": [[(1, 0), (2.5, 0), (2.5, 6)]],
    "4": [[(0, 0), (0, 4), (4, 4)], [(3, 2), (3, 6)]],
    "7": [[(0, 0), (4, 0), (4, 2), (2, 4), (2, 6)]],
})

LEROY = dict(VEC)
LEROY.update({
    "0": [arc(2, 3, 2, 3, 0, 360)],
    "1": [[(1, 1), (2, 0), (2, 6)], [(0.8, 6), (3.2, 6)]],
    "2": [arc(2, 1.6, 2, 1.6, 180, 360) + [(0, 6), (4, 6)]],
    "3": [[(0.2, 0), (3.8, 0), (1.67, 2.43)] + arc(2, 4.2, 1.9, 1.8, 260, 500)],
    "4": [[(3, 6), (3, 0), (0, 4.2), (4, 4.2)]],
    "5": [[(3.8, 0), (0.4, 0), (0.2, 2.7)] + arc(2, 4.2, 1.9, 1.8, 235, 500)],
    "6": [[(3.2, 0), (0.3, 3.45)], arc(2, 4.2, 1.9, 1.8, 0, 360)],
    "7": [[(0, 0), (4, 0), (1.4, 6)]],
    "8": [arc(2, 1.4, 1.6, 1.4, 0, 360), arc(2, 4.4, 1.9, 1.6, 0, 360)],
    "9": [arc(2, 1.8, 1.9, 1.8, 0, 360), [(3.72, 2.56), (1.0, 6)]],
    "O": [arc(2, 3, 2, 3, 0, 360)],
    "D": [[(2, 6), (0, 6), (0, 0), (2, 0)], arc(2, 3, 2, 3, 270, 450)],
})


def stroke_raw(text, paths, h, wfrac, square=False):
    """Tight mask of stroke-font text: ink height h, stroke = wfrac grid units.
    square=True draws square-capped bars and rounds every corner afterwards (SQUARE);
    otherwise a monoline pen with round ends (LEROY)."""
    s = h / (6 + wfrac)
    w = wfrac * s
    pad = round(w * 2)
    n = len(text)
    size = (round((4 * n + 2 * (n - 1)) * s + 2 * pad), round(6 * s + 2 * pad))
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    r = w / 2
    for i, ch in enumerate(text):
        ox = pad + i * 6 * s
        for st in paths[ch]:
            pts = [(ox + x * s, pad + y * s) for x, y in st]
            if square:
                for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                    L = math.hypot(x1 - x0, y1 - y0) or 1
                    ux, uy = (x1 - x0) / L * r, (y1 - y0) / L * r
                    d.polygon([(x0 - ux - uy, y0 - uy + ux), (x1 + ux - uy, y1 + uy + ux),
                               (x1 + ux + uy, y1 + uy - ux), (x0 - ux + uy, y0 - uy - ux)], fill=255)
            else:
                d.line(pts, fill=255, width=max(1, round(w)), joint="curve")
                for px, py in (pts[0], pts[-1]) if len(pts) > 8 else pts:
                    d.ellipse((px - r, py - r, px + r, py + r), fill=255)
    if square:
        a = np.asarray(blur(m, w * 0.32), np.float32) / 255
        m = Image.fromarray(np.uint8(np.clip((a - 0.5) * 6 + 0.5, 0, 1) * 255))
    return m.crop(m.getbbox())


def put(raw, center):
    """Place a tight mask on the canvas, centred on `center`."""
    out = Image.new("L", (W, H), 0)
    out.paste(raw, (round(center[0] - raw.width / 2), round(center[1] - raw.height / 2)))
    return out


def retro_glyph(tile, render, h, center, maxw):
    """Like glyph(), for the hand-built faces: render(text, h) -> tight mask."""
    if not is_label(tile):
        return put(render(tile, h), center)
    word, arrow = WORD[tile]
    hw = h * 0.28
    ww = max(render(wd, hw).width for wd, _ in WORD.values())
    hw = hw * min(1, maxw / ww)
    a = put(render(word, hw), (center[0], center[1] - h * 0.13))
    ar = render(arrow, h * 0.2)
    k = min(maxw * 0.4 / ar.width, h * 0.2 / ar.height)
    b = put(render(arrow, h * 0.2 * k), (center[0], center[1] + h * 0.22))
    return ImageChops.lighter(a, b)


def weights_mask(render, h, y):
    m = Image.new("L", (W, H), 0)
    for i in range(4):
        m = ImageChops.lighter(m, put(render(str(8 >> i), h), (col_x(i), y)))
    return m


def bat(d, cx, cy, up, nut=("#55555c", "#9a9aa3"), body=("#c9c9d2", "#7d7d86"), tip=("#e6e6ee", "#ffffff")):
    """Bat-handle toggle seen from the front, pointing up (1) or down (0)."""
    t = -70 if up else 70
    d.ellipse((cx - 34, cy - 34, cx + 34, cy + 34), fill=nut[0])
    d.ellipse((cx - 25, cy - 25, cx + 25, cy + 25), fill=nut[1])
    d.polygon([(cx - 9, cy), (cx + 9, cy), (cx + 14, cy + t), (cx - 14, cy + t)], fill=body[0])
    d.polygon([(cx + 3, cy), (cx + 9, cy), (cx + 14, cy + t), (cx + 6, cy + t)], fill=body[1])
    d.ellipse((cx - 17, cy + t - 17, cx + 17, cy + t + 17), fill=tip[0])
    d.ellipse((cx - 9, cy + t - 12, cx + 1, cy + t - 2), fill=tip[1])


def paddle_panel(tile, main, weights, bg, ink, bands, lamp, slot="#1a120d", paddle=("#b9ad90", "#f3ead2")):
    """E's layout: legend on top, rule, weights, lamps, paddle switches on coloured bands."""
    img = vgrad(bg) + np.random.default_rng(42).normal(0, 0.008, (H, 1, 1))
    img = over(img, hexc(ink), arr(main))
    img = over(img, hexc(ink), arr(weights))
    on = bits(tile)
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    d.rectangle((0, 592, W, 599), fill=ink)
    for i, b in enumerate(on):
        cx = col_x(i)
        d.rectangle((W / 4 * i + 6, 788, W / 4 * (i + 1) - 6, 944), fill=bands[i])
        d.rounded_rectangle((cx - 30, 846, cx + 30, 886), radius=10, fill=slot)
        y0, y1 = (796, 872) if b else (860, 936)
        d.rounded_rectangle((cx - 24, y0, cx + 24, y1), radius=10, fill=paddle[0])
        d.rounded_rectangle((cx - 24, y0, cx + 20, y1 - 6), radius=10, fill=paddle[1])
        d.ellipse((cx - 38, 682, cx + 38, 758), fill="#080605")
    return to_image(draw_lamps(to_array(pil), [(col_x(i), 720) for i in range(4)], on, 30, **lamp))


# M: E's panel with the MICR cheque-computer face

def opt_m(tile):
    main = retro_glyph(tile, micr_raw, 450, (W / 2, 310), 470)
    px = lambda t, h: Image.fromarray(np.uint8(bitmap(t)) * 255).resize((round(5 * h / 7), round(h)), Image.NEAREST)  # noqa: E731
    return paddle_panel(tile, main, weights_mask(px, 42, 640), [(0, "#1f1712"), (1, "#130e0b")],
                        "#efe2bf", PANEL_BANDS, {})


# N: rounded-square space-age face on a slate panel, mustard and teal switches

def opt_n(tile):
    sq = lambda t, h: stroke_raw(t, SQUARE, h, 1.15, square=True)  # noqa: E731
    main = retro_glyph(tile, sq, 470, (W / 2, 300), 470)
    return paddle_panel(tile, main, weights_mask(sq, 46, 640), [(0, "#1d262b"), (1, "#11171a")], "#f2efe6",
                        ["#d99a1e", "#d99a1e", "#2a7389", "#2a7389"],
                        {"lit": "#fff1c9", "halo": "#ffc860", "off": "#26302f", "glint": "#55625f"},
                        slot="#0c1012", paddle=("#b8b6ae", "#f7f5ee"))


# O: engraved engineering lettering on brushed aluminium, red jewel lamps, black bats

def opt_o(tile):
    img = vgrad([(0, "#d4d7da"), (1, "#b2b7bc")]) + np.random.default_rng(5).normal(0, 0.012, (H, 1, 1))
    ler = lambda w: (lambda t, h: stroke_raw(t, LEROY, h, w))  # noqa: E731
    main = retro_glyph(tile, ler(0.45), 470, (W / 2, 300), 470)
    wts = weights_mask(ler(1.0), 52, 640)
    for m in (main, wts):
        # engraved: the lower-right lip of the groove catches the light
        img = over(img, hexc("#ffffff"), np.roll(np.roll(arr(m), 4, 0), 4, 1) * 0.8)
        img = over(img, hexc("#15161a"), arr(m))
    on = bits(tile)
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    d.rectangle((0, 592, W, 597), fill="#15161a")
    d.rectangle((0, 598, W, 600), fill="#f4f6f8")
    for i, b in enumerate(on):
        cx = col_x(i)
        d.ellipse((cx - 42, 678, cx + 42, 762), fill="#eef0f2")
        d.ellipse((cx - 36, 684, cx + 36, 756), fill="#4c5056")
        bat(d, cx, 862, b, nut=("#7d8288", "#d5d9dd"), body=("#2a2a2f", "#0c0c0e"), tip=("#3a3a41", "#8a8a94"))
    img = draw_lamps(to_array(pil), [(col_x(i), 720) for i in range(4)], on, 30, lit="#ff4a3a", halo="#ff2a1a",
                     off="#5a1a1c", glint="#d08080", halo_r=28)
    return to_image(img)


# P: Nixie tube readout over neon indicator lamps and chrome toggles

def opt_p(tile):
    img = np.zeros((H, W, 3)) + hexc("#060504")
    tube = rrect((78, 22, 462, 592), 150)
    ta = arr(tube)
    # anode mesh: a fine diagonal lattice inside the glass
    yy, xx = np.mgrid[0:H, 0:W]
    mesh = (((xx + yy) % 20 < 2) | ((xx - yy) % 20 < 2))[..., None]
    img = over(img, hexc("#2e2924"), mesh * ta * 0.55)
    ler = lambda w: (lambda t, h: stroke_raw(t, LEROY, h, w))  # noqa: E731
    c = (W / 2, 306)
    if not is_label(tile):
        # the unlit cathodes stacked behind, dull metal
        ghost = Image.new("L", (W, H), 0)
        for t in "0123456789":
            if t != tile:
                ghost = ImageChops.lighter(ghost, put(ler(0.22)(t, 420), c))
        img = over(img, hexc("#3a302a"), arr(ghost) * 0.5)
    lit = retro_glyph(tile, ler(0.3), 420, c, 330)
    img = add(img, hexc("#ff4300"), arr(blur(lit, 40)) * 0.65)
    img = add(img, hexc("#ff6a10"), arr(blur(lit, 12)) * 0.9)
    img = over(img, hexc("#ff8a30"), arr(lit))
    img = add(img, hexc("#ffe0bc"), arr(blur(lit, 3)) * arr(lit) * 0.6)
    # glass: faint rim and two vertical reflections
    rim = np.clip(ta - arr(rrect((86, 30, 454, 584), 142)), 0, 1)
    img = add(img, hexc("#8fa3b5"), rim * 0.35)
    refl = Image.new("L", (W, H), 0)
    ImageDraw.Draw(refl).rounded_rectangle((104, 120, 118, 520), radius=7, fill=255)
    ImageDraw.Draw(refl).rounded_rectangle((414, 160, 422, 440), radius=4, fill=255)
    img = add(img, hexc("#c8d8e8"), arr(blur(refl, 4)) * 0.14)
    # tube base
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    d.rectangle((110, 592, 430, 606), fill="#2a2622")
    img = to_array(pil)

    img = over(img, hexc("#b0582a"), arr(weights_mask(ler(1.0), 48, 648)))
    on = bits(tile)
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    for i, b in enumerate(on):
        cx = col_x(i)
        d.ellipse((cx - 30, 690, cx + 30, 750), fill="#16120f")
        bat(d, cx, 862, b)
    img = draw_lamps(to_array(pil), [(col_x(i), 720) for i in range(4)], on, 22, lit="#ff9a50", halo="#ff5a10",
                     off="#3a2418", glint="#6a4a38", halo_r=30)
    return to_image(img)


# ---------- Q-T: O and P developed with real retro fonts (tools/fonts, OFL) ----------

FD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts")
JURA_M, JURA_B = os.path.join(FD, "Jura-w500.ttf"), os.path.join(FD, "Jura-w700.ttf")
ANT_T, ANT_XL, ANT_B = (os.path.join(FD, f"Antonio-w{w}.ttf") for w in (100, 200, 700))
THIN_ARROW = "/usr/share/fonts/truetype/dejavu/DejaVuSans-ExtraLight.ttf"


def weights_text(fontpath, size, y):
    m = Image.new("L", (W, H), 0)
    for i in range(4):
        m = ImageChops.lighter(m, text_mask(str(8 >> i), font(fontpath, size), (col_x(i), y)))
    return m


def engrave(img, m, fill, light="#ffffff", la=0.8):
    """Engraved, paint-filled lettering: the lower-right lip of the groove catches the light."""
    if la:
        img = over(img, hexc(light), np.roll(np.roll(arr(m), 4, 0), 4, 1) * la)
    return over(img, hexc(fill), arr(m))


def screws(d, pts, head=("#6b7076", "#c9ced3"), slot="#3a3d42"):
    for x, y in pts:
        d.ellipse((x - 15, y - 15, x + 15, y + 15), fill=head[0])
        d.ellipse((x - 12, y - 12, x + 12, y + 12), fill=head[1])
        d.line((x - 8, y + 8, x + 8, y - 8), fill=slot, width=5)


def metal_controls(img, on, rule, rule_hi, bezel, bat_kw, lamp_kw, lamp_r=30):
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    d.rectangle((0, 592, W, 597), fill=rule)
    if rule_hi:
        d.rectangle((0, 598, W, 600), fill=rule_hi)
    for i, b in enumerate(on):
        cx = col_x(i)
        d.ellipse((cx - 42, 678, cx + 42, 762), fill=bezel[0])
        d.ellipse((cx - 36, 684, cx + 36, 756), fill=bezel[1])
        bat(d, cx, 862, b, **bat_kw)
    return draw_lamps(to_array(pil), [(col_x(i), 720) for i in range(4)], on, lamp_r, **lamp_kw)


BLACK_BAT = {"nut": ("#7d8288", "#d5d9dd"), "body": ("#2a2a2f", "#0c0c0e"), "tip": ("#3a3a41", "#8a8a94")}
RED_JEWEL = {"lit": "#ff4a3a", "halo": "#ff2a1a", "off": "#5a1a1c", "glint": "#d08080", "halo_r": 28}


def aluminium():
    return vgrad([(0, "#d4d7da"), (1, "#b2b7bc")]) + np.random.default_rng(5).normal(0, 0.012, (H, 1, 1))


# Q: O with Jura (technical face, dotted zero), panel screws

def opt_q(tile):
    img = aluminium()
    img = engrave(img, glyph(tile, JURA_M, W * 0.80, 470, (W / 2, 318)), "#15161a")
    img = engrave(img, weights_text(JURA_B, 54, 640), "#15161a")
    pil = to_image(img)
    screws(ImageDraw.Draw(pil), [(28, 28), (W - 28, 28)])
    img = metal_controls(to_array(pil), bits(tile), "#15161a", "#f4f6f8", ("#eef0f2", "#4c5056"), BLACK_BAT, RED_JEWEL)
    return to_image(img)


# R: black anodised panel, white-filled condensed engraving (Antonio), amber jewels, chrome bats

def opt_r(tile):
    img = vgrad([(0, "#202124"), (1, "#121315")]) + np.random.default_rng(5).normal(0, 0.008, (H, 1, 1))
    img = engrave(img, glyph(tile, ANT_XL, W * 0.80, 500, (W / 2, 306)), "#efefea", light="#000000", la=0.6)
    img = engrave(img, weights_text(ANT_B, 58, 640), "#efefea", light="#000000", la=0.6)
    pil = to_image(img)
    screws(ImageDraw.Draw(pil), [(28, 28), (W - 28, 28)], head=("#0c0c0e", "#3a3b40"), slot="#0c0c0e")
    img = metal_controls(to_array(pil), bits(tile), "#efefea", None, ("#c9ced3", "#2c2e33"), {},
                         {"lit": "#ffb030", "halo": "#ff8000", "off": "#3e2c12", "glint": "#a08050", "halo_r": 30})
    return to_image(img)


def thin(b):
    """Zhang-Suen thinning of a bool array to a one-pixel skeleton."""
    b = b.astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            P = np.pad(b, 1)
            p2, p3, p4, p5 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:]
            p6, p7, p8, p9 = P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            B = sum(nb[:8])
            A = sum(((nb[i] == 0) & (nb[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                c = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                c = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            m = (b == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if m.any():
                b[m] = 0
                changed = True
        if not changed:
            return b.astype(bool)


@functools.lru_cache(maxsize=None)
def wire_digit(t, maxw, h, c, r=8.5):
    """A digit redrawn as an even wire of radius r along its centreline (Nixie cathode)."""
    from scipy.ndimage import distance_transform_edt
    skel = thin(np.asarray(glyph(t, ANT_T, maxw, h, c)) > 127)
    dist = distance_transform_edt(~skel)
    return np.clip(r + 0.5 - dist, 0, 1)[..., None]


def nixie(img, tile, c, h, maxw, tube_box, tube_r):
    """A Nixie tube: mesh, unlit cathodes stacked behind, the lit wire numeral, glass."""
    tube = rrect(tube_box, tube_r)
    ta = arr(tube)
    x0, y0, x1, y1 = tube_box
    img = over(img, hexc("#0a0807"), ta)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    p = 22
    mesh = ((yy % p < 2) | ((yy * 0.5 + xx * 0.866) % p < 2) | ((yy * 0.5 - xx * 0.866) % p < 2))[..., None]
    img = over(img, hexc("#2e2924"), mesh * ta * 0.5)
    def g(t):
        if is_label(t):  # label words are already thin at their size
            return glyph(t, ANT_T, maxw, h, c, arrow_font=THIN_ARROW)
        return mask_img(wire_digit(t, maxw, h, c))
    ghost = Image.new("L", (W, H), 0)
    if not is_label(tile):
        for t in "0123456789":
            if t != tile:
                ghost = ImageChops.lighter(ghost, g(t))
    # decimal-point cathode, lower right
    ImageDraw.Draw(ghost).ellipse((c[0] + maxw * 0.42 - 9, c[1] + h * 0.47 - 9, c[0] + maxw * 0.42 + 9, c[1] + h * 0.47 + 9), fill=255)
    img = over(img, hexc("#3d322b"), arr(ghost) * 0.55)
    lit = g(tile)
    img = add(img, hexc("#ff4300"), arr(blur(lit, 40)) * 0.7)
    img = add(img, hexc("#ff6a10"), arr(blur(lit, 12)) * 0.95)
    img = over(img, hexc("#ff8a30"), arr(lit))
    img = add(img, hexc("#ffe0bc"), arr(blur(lit, 3)) * arr(lit) * 0.6)
    rim = np.clip(ta - arr(rrect((x0 + 8, y0 + 8, x1 - 8, y1 - 8), tube_r - 8)), 0, 1)
    img = add(img, hexc("#8fa3b5"), rim * 0.35)
    refl = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(refl)
    dr.rounded_rectangle((x0 + 26, y0 + 100, x0 + 40, y1 - 70), radius=7, fill=255)
    dr.rounded_rectangle((x1 - 48, y0 + 140, x1 - 40, y1 - 150), radius=4, fill=255)
    return add(img, hexc("#c8d8e8"), arr(blur(refl, 4)) * 0.14)


# S: P with IN-14-style numerals (Antonio Thin), hex mesh and a decimal-point cathode

def opt_s(tile):
    img = np.zeros((H, W, 3)) + hexc("#060504")
    img = nixie(img, tile, (W / 2, 306), 470, 300, (78, 22, 462, 592), 150)
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    d.rectangle((110, 592, 430, 606), fill="#2a2622")
    img = over(to_array(pil), hexc("#b0582a"), arr(weights_text(ANT_B, 52, 648)))
    on = bits(tile)
    pil = to_image(img)
    d = ImageDraw.Draw(pil)
    for i, b in enumerate(on):
        d.ellipse((col_x(i) - 30, 690, col_x(i) + 30, 750), fill="#16120f")
        bat(d, col_x(i), 862, b)
    img = draw_lamps(to_array(pil), [(col_x(i), 720) for i in range(4)], on, 22, lit="#ff9a50", halo="#ff5a10",
                     off="#3a2418", glint="#6a4a38", halo_r=30)
    return to_image(img)


# T: O and P together -- a Nixie tube behind a window in the engraved aluminium panel

def opt_t(tile):
    img = aluminium()
    win = rrect((50, 46, 490, 572), 26)
    # recessed window: shadow along the top-left inner edge, light along the bottom-right
    img = over(img, hexc("#050404"), arr(win))
    img = over(img, hexc("#ffffff"), np.clip(arr(rrect((56, 52, 496, 578), 26)) - arr(win), 0, 1) * 0.8)
    img = over(img, hexc("#6d7277"), np.clip(arr(rrect((44, 40, 484, 566), 26)) - arr(win), 0, 1))
    img = nixie(img, tile, (W / 2, 309), 440, 290, (100, 58, 440, 562), 140)
    img = engrave(img, weights_text(JURA_B, 54, 640), "#15161a")
    pil = to_image(img)
    screws(ImageDraw.Draw(pil), [(24, 22), (W - 24, 22)])
    img = metal_controls(to_array(pil), bits(tile), "#15161a", "#f4f6f8", ("#eef0f2", "#4c5056"), BLACK_BAT,
                         {"lit": "#ff9a50", "halo": "#ff5a10", "off": "#4a2a1a", "glint": "#a07050", "halo_r": 30}, lamp_r=26)
    return to_image(img)


OPTIONS = {
    "A-phosphor-terminal": opt_a,
    "B-arcade-blocks": opt_b,
    "C-home-computer": opt_c,
    "D-vector-arcade": opt_d,
    "E-front-panel": opt_e,
    "F-text-mode": opt_f,
    "G-beige-monitor": opt_g,
    "H-dot-matrix-paper": opt_h,
    "I-amber-toggles": opt_i,
    "J-binary-tower": opt_j,
    "K-magenta-console": opt_k,
    "L-mainframe-console": opt_l,
    "M-micr-panel": opt_m,
    "N-square-console": opt_n,
    "O-engraved-aluminium": opt_o,
    "P-nixie-panel": opt_p,
    "Q-engraved-jura": opt_q,
    "R-black-anodised": opt_r,
    "S-nixie-in14": opt_s,
    "T-nixie-aluminium": opt_t,
}
