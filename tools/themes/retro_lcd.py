"""Retro LCD theme: four options, inspired by dafont's Techno > LCD category
(seven-segment, 14-segment and dot-matrix display fonts).

Render: python3 tools/clockkit.py render tools/themes/retro_lcd.py [OPTION ...]
Saved sets: B -> sets/lcd-blue-backlit/, G -> sets/lcd-dot-matrix-green/

No LCD fonts are installed, so everything is drawn procedurally:
- a segment engine (7-segment digits, 14-segment letters for DATE/MONTH, and a
  segmented arrow), with slant, thickness and gap per option, plus "ghost" off-segments;
- a 5x7 dot-matrix font in 5x8 character cells, like an HD44780 character LCD.
"""
import numpy as np
from PIL import Image, ImageDraw

from clockkit import H, W, add, arr, blur, hexc, is_label, mask_img, noise, over, ramp, to_image, vgrad

# ---------- segment engine ----------

DIG7 = {
    "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
    "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg",
}
# 14-segment letters: g1/g2 = left/right middle, h/j = upper diagonals,
# i/l = upper/lower centre verticals, k/m = lower diagonals.
SEG14 = {
    "D": "abcdil", "A": "abcefXY", "T": "ail", "E": "adefX",
    "M": "bcefhj", "O": "abcdef", "N": "bcefhm", "H": "bcefXY",
}
ALL7 = "abcdefg"
ALL14 = "abcdefXYhijklm"   # X = g1, Y = g2
WORD = {"date": ("DATE", "right"), "month": ("MONTH", "left")}


def seg_poly(p0, p1, t, gap):
    """Hexagonal segment from p0 to p1 (stroke midline), pointed ends, shortened by gap."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-u[1], u[0]])
    h = t / 2
    a, b = p0 + u * gap, p1 - u * gap
    return [a, a + u * h + n * h, b - u * h + n * h, b, b - u * h - n * h, a + u * h - n * h]


def char_segments(segs, x0, y0, w, h, t, gap):
    """Polygons for the named segments of one character cell (top-left x0, y0)."""
    L, R, C = x0 + t / 2, x0 + w - t / 2, x0 + w / 2
    T, B, M = y0 + t / 2, y0 + h - t / 2, y0 + h / 2
    lines = {
        "a": ((L, T), (R, T)), "b": ((R, T), (R, M)), "c": ((R, M), (R, B)),
        "d": ((L, B), (R, B)), "e": ((L, M), (L, B)), "f": ((L, T), (L, M)),
        "g": ((L, M), (R, M)), "X": ((L, M), (C, M)), "Y": ((C, M), (R, M)),
        "i": ((C, T), (C, M)), "l": ((C, M), (C, B)),
    }
    diag = {"h": ((L, T), (C, M)), "j": ((R, T), (C, M)), "k": ((L, B), (C, M)), "m": ((R, B), (C, M))}
    polys = []
    for s in segs:
        if s in lines:
            polys.append(seg_poly(*lines[s], t, gap))
        else:
            polys.append(seg_poly(*diag[s], t * 0.8, gap + t * 0.9))
    return polys


def arrow_segments(cx, cy, length, t, gap, direction):
    """A segmented arrow: shaft plus two head strokes meeting at the tip."""
    sgn = 1 if direction == "right" else -1
    tip = (cx + sgn * length / 2, cy)
    tail = (cx - sgn * length / 2, cy)
    hh = length * 0.28
    return [
        seg_poly(tail, (tip[0] - sgn * t * 0.3, cy), t, gap),
        seg_poly((tip[0] - sgn * hh, cy - hh), tip, t, 0),
        seg_poly((tip[0] - sgn * hh, cy + hh), tip, t, 0),
    ]


def shear(polys, cy, slant):
    """Italicise: top leans right by `slant` x height."""
    return [[(x - (y - cy) * slant, y) for x, y in p] for p in polys]


def polys_mask(polys):
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for p in polys:
        d.polygon([tuple(map(float, q)) for q in p], fill=255)
    return m


def lcd(tile, center=(W / 2, H / 2), dw=380, dh=600, t=62, gap=6, slant=0.08,
        cw=68, csp=15, ct=15, cgap=3):
    """(on_mask, ghost_mask) for a tile: a 7-segment digit, or a 14-segment word
    plus a segmented arrow. Ghost = every segment of the cell, for 'off' segments."""
    cx, cy = center
    if not is_label(tile):
        x0, y0 = cx - dw / 2, cy - dh / 2
        on = char_segments(DIG7[tile], x0, y0, dw, dh, t, gap)
        ghost = char_segments(ALL7, x0, y0, dw, dh, t, gap)
        return polys_mask(shear(on, cy, slant)), polys_mask(shear(ghost, cy, slant))
    word, direction = WORD[tile]
    ch = cw * 1.75
    wy = cy - 80
    x = cx - (len(word) * cw + (len(word) - 1) * csp) / 2
    on, ghost = [], []
    for c in word:
        on += char_segments(SEG14[c], x, wy - ch / 2, cw, ch, ct, cgap)
        ghost += char_segments(ALL14, x, wy - ch / 2, cw, ch, ct, cgap)
        x += cw + csp
    arrow = arrow_segments(cx, cy + 110, 230, ct * 1.2, cgap, direction)
    on += arrow
    ghost += arrow
    on, ghost = shear(on, cy, slant), shear(ghost, cy, slant)
    return polys_mask(on), polys_mask(ghost)


def rounded_rect_mask(box, r):
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).rounded_rectangle(box, radius=r, fill=255)
    return m


def shifted(mask, dx, dy):
    return arr(mask) if not (dx or dy) else np.roll(np.roll(arr(mask), dy, axis=0), dx, axis=1)


# ---------- A: digital watch (reflective grey-green LCD, dark segments, bezel) ----------

def opt_a(tile):
    win = (26, 60, W - 26, H - 60)
    img = vgrad([(0, "#2b2c30"), (0.5, "#16171a"), (1, "#0b0b0d")])
    # LCD window
    wm = rounded_rect_mask(win, 46)
    lcdcol = vgrad([(0, "#c9cfba"), (1, "#a9b19b")])
    img = over(img, lcdcol, arr(wm))
    # inner shadow at the top edge of the window (the glass sits under the bezel)
    lit = rounded_rect_mask((win[0], win[1] + 18, win[2], win[3] + 40), 46)
    inner = arr(wm) * (1 - arr(blur(lit, 14)))
    img = over(img, hexc("#3a3f33"), inner * 0.55)

    on, ghost = lcd(tile, center=(W / 2, H / 2), t=64, slant=0.09)
    img = over(img, hexc("#29301f"), arr(ghost) * 0.07 * arr(wm))
    # LCD segments cast a soft shadow onto the reflector behind them
    img = over(img, hexc("#55604a"), shifted(blur(on, 5), 9, 11) * 0.35 * arr(wm))
    img = over(img, hexc("#1b2116"), arr(on) * 0.94)
    # glare across the glass
    yy, xx = np.mgrid[0:H, 0:W]
    band = np.clip(1 - np.abs((xx * 0.55 + yy) - 380) / 260, 0, 1)
    img = add(img, hexc("#ffffff"), (band * 0.07)[..., None] * arr(wm))
    # bezel highlight rim
    rim = np.clip(arr(rounded_rect_mask((win[0] - 6, win[1] - 6, win[2] + 6, win[3] + 6), 52)) - arr(wm), 0, 1)
    img = add(img, hexc("#5a5d66"), rim * 0.6)
    return to_image(noise(img, 0.012, seed=1))


# ---------- B: blue-negative backlit LCD (90s car stereo / hi-fi) ----------

def opt_b(tile):
    img = vgrad([(0, "#000206"), (0.5, "#020a16"), (1, "#000206")])
    on, ghost = lcd(tile, t=54, gap=9, slant=0.0, ct=14)
    img = over(img, hexc("#0c2a44"), arr(ghost) * 0.55)
    img = add(img, hexc("#1aa8ff"), arr(blur(on, 40)) * 0.75)
    img = add(img, hexc("#5fd8ff"), arr(blur(on, 12)) * 0.7)
    fill = ramp(np.linspace(0, 1, H)[:, None].repeat(W, 1), [(0, "#f2fdff"), (0.5, "#a6ecff"), (1, "#e4faff")])
    img = over(img, fill, arr(on))
    # faint LCD pixel lattice in the lit segments
    yy = np.arange(H)[:, None]
    lat = ((yy % 8) < 2).astype(float)[..., None]
    img = img * (1 - 0.08 * lat * arr(on))
    return to_image(img)


# ---------- C: dot-matrix character LCD (yellow-green backlight) ----------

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
    "D": "###.. #..#. #...# #...# #...# #..#. ###..",
    "E": "##### #.... #.... ####. #.... #.... #####",
    "H": "#...# #...# #...# ##### #...# #...# #...#",
    "M": "#...# ##.## #.#.# #.#.# #...# #...# #...#",
    "N": "#...# #...# ##..# #.#.# #..## #...# #...#",
    "O": ".###. #...# #...# #...# #...# #...# .###.",
    "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "right": "......#... ......##.. #########. ########## #########. ......##.. ......#...",
    "left": "...#...... ..##...... .######### ########## .######### ..##...... ...#......",
}
FONT = {k: np.array([[c == "#" for c in row] for row in v.split()]) for k, v in _F.items()}


def dots(bm, x0, y0, pitch, dot, rows=None):
    """(on, ghost) cell lists for a bitmap at x0, y0. ghost covers `rows` rows (5x8 cell)."""
    r_on, c_on = np.nonzero(bm)
    on = [(x0 + c * pitch, y0 + r * pitch) for r, c in zip(r_on, c_on)]
    rr = rows or bm.shape[0]
    ghost = [(x0 + c * pitch, y0 + r * pitch) for r in range(rr) for c in range(bm.shape[1])]
    return on, ghost


def cells(lst, dot, radius=0):
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for x, y in lst:
        d.rounded_rectangle((x, y, x + dot - 1, y + dot - 1), radius=radius, fill=255)
    return m


# Colour schemes for the dot-matrix options: backlight (centre, mid, edge), unlit dots
# (colour, opacity), the dots' shadow on the reflector, and the lit dots. With "glow",
# the backlight is dark and the lit dots shine instead of casting a shadow.
DOT_PALETTES = {
    "yellow-green": dict(bg=("#c8e04e", "#a6c234", "#6f8a1c"), ghost=("#2a3a08", 0.10),
                         shadow="#4d6312", dot="#16200a"),
    "mint": dict(bg=("#d6f5dc", "#b6e3c0", "#86b894"), ghost=("#23402a", 0.10),
                 shadow="#7da588", dot="#1c2a21"),
    "olive": dict(bg=("#97ad4c", "#7a9238", "#4d6020"), ghost=("#1c2608", 0.12),
                  shadow="#3f501a", dot="#141c08"),
    "green-glow": dict(bg=("#04120a", "#020a05", "#000201"), ghost=("#0f3a1e", 0.85),
                       dot="#9dffb8", glow="#26ff6a"),
}


def opt_c(tile, pal=DOT_PALETTES["yellow-green"]):
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2)
    img = ramp(np.clip(r / 0.75, 0, 1), list(zip((0, 0.6, 1), pal["bg"])))
    if not is_label(tile):
        p, dot = 80, 72
        on, ghost = dots(FONT[tile], W / 2 - 2.5 * p + 4, H / 2 - 3.5 * p + 4, p, dot)
        rad = 4
    else:
        word, direction = WORD[tile]
        p, dot = 16, 14
        cw = 5 * p + p          # 5 dots plus a 1-dot gap between character cells
        x = W / 2 - (len(word) * cw - p) / 2
        on, ghost = [], []
        for ch in word:
            o, g = dots(FONT[ch], x, 288, p, dot)
            on, ghost, x = on + o, ghost + g, x + cw
        ap, adot = 22, 19
        o, g = dots(FONT[direction], W / 2 - 5 * ap, 518, ap, adot)
        on, ghost = on + o, ghost + g
        dot, rad = None, 1
    if dot is None:   # labels mix two dot sizes: draw each list with its own size
        onm = Image.fromarray(np.maximum(np.asarray(cells([c for c in on if c[1] < 500], 14, rad)),
                                         np.asarray(cells([c for c in on if c[1] >= 500], 19, rad))))
        gm = Image.fromarray(np.maximum(np.asarray(cells([c for c in ghost if c[1] < 500], 14, rad)),
                                        np.asarray(cells([c for c in ghost if c[1] >= 500], 19, rad))))
    else:
        onm, gm = cells(on, dot, rad), cells(ghost, dot, rad)
    img = over(img, hexc(pal["ghost"][0]), arr(gm) * pal["ghost"][1])
    if "glow" in pal:
        img = add(img, hexc(pal["glow"]), arr(blur(onm, 30)) * 0.6)
        img = add(img, hexc(pal["glow"]), arr(blur(onm, 8)) * 0.5)
        img = over(img, hexc(pal["dot"]), arr(onm))
        return to_image(img)
    img = over(img, hexc(pal["shadow"]), shifted(blur(onm, 4), 8, 10) * 0.45)
    img = over(img, hexc(pal["dot"]), arr(onm) * 0.92)
    return to_image(noise(img, 0.01, seed=3))


# ---------- D: vacuum fluorescent display (teal glow, mesh grid, filaments) ----------

def opt_d(tile):
    img = vgrad([(0, "#010403"), (0.5, "#03110d"), (1, "#010403")])
    on, ghost = lcd(tile, dw=360, dh=590, t=46, gap=10, slant=0.06, ct=13, cgap=4)
    img = over(img, hexc("#0e2a23"), arr(ghost) * 0.7)
    img = add(img, hexc("#14d6a0"), arr(blur(on, 46)) * 0.55)
    img = add(img, hexc("#3dffd0"), arr(blur(on, 14)) * 0.6)
    img = over(img, hexc("#a8ffe8"), arr(on))
    # the control-grid mesh in front of the anodes darkens the lit segments
    yy, xx = np.mgrid[0:H, 0:W]
    mesh = (((xx + yy) % 20) < 4) | (((xx - yy) % 20) < 4)
    img = img * (1 - 0.30 * mesh[..., None] * arr(on))
    # filament wires across the tube
    fil = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(fil)
    for y in (H * 0.28, H * 0.5, H * 0.72):
        d.line([(0, y), (W, y + 6)], fill=255, width=4)
    img = add(img, hexc("#3c5650"), arr(fil) * 0.55)
    return to_image(img)


OPTIONS = {
    "A-digital-watch": opt_a,
    "B-blue-backlit": opt_b,
    "C-dot-matrix": opt_c,
    "D-vfd-teal": opt_d,
    "E-dot-mint": lambda tile: opt_c(tile, DOT_PALETTES["mint"]),
    "F-dot-olive": lambda tile: opt_c(tile, DOT_PALETTES["olive"]),
    "G-dot-green-glow": lambda tile: opt_c(tile, DOT_PALETTES["green-glow"]),
}
