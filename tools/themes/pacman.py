"""Pac-Man-inspired arcade maze theme: four options.

A: the digit is a maze corridor (blue double walls, pellets down the middle, a chomper eating along it)
B: chunky pixel score digits with a pellet row and a sprite (chomper or ghost) per tile
C: the digit drawn in pellets, with a big chomper eating into it, inside a maze-wall frame
D: glossy ghost-coloured digits with eyes and a wavy skirt, on a bright cabinet-yellow halftone

Render: python3 tools/clockkit.py render tools/themes/pacman.py [OPTION ...]
Saved sets: B -> sets/arcade-pixel-score/
"""
import math
import random

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt as edt
from scipy.ndimage import maximum_filter

from clockkit import (H, W, add, arr, blur, box_ramp, fx, glyph, hexc, is_label, mask_img, noise, over, ramp,
                      scanlines, tile_seed, to_image, vgrad)

WALL = "#2a2cff"
WALL_GLOW = "#1f3cff"
PELLET = "#ffb8a0"
YELLOW = "#ffe100"
GHOSTS = ["#ff2a2a", "#ffa8ff", "#00e8ff", "#ffb245"]  # red, pink, cyan, orange


# ---------- shared helpers ----------

def ring(d, r0, r1):
    """Anti-aliased band where r0 <= d <= r1 (d a distance map)."""
    return np.clip(np.minimum(d - r0, r1 - d) + 0.5, 0, 1)


def disc(d, r):
    return np.clip(r + 0.5 - d, 0, 1)


def chomper_mask(cx, cy, r, angle=0.0, mouth=70):
    """Yellow-dot-with-a-wedge mask, mouth facing `angle` degrees (0 = right, 90 = down)."""
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).pieslice((cx - r, cy - r, cx + r, cy + r), angle + mouth / 2, angle + 360 - mouth / 2, fill=255)
    return arr(m)


def draw_chomper(img, cx, cy, r, angle=0.0, mouth=70, glow_a=0.6):
    m = chomper_mask(cx, cy, r, angle, mouth)
    img = add(img, hexc("#ffb300"), arr(blur(mask_img(m), r * 0.45)) * glow_a)
    shade = ramp(np.clip((np.arange(H)[:, None, None] - (cy - r)) / (2 * r), 0, 1)[..., 0].repeat(W, 1),
                 [(0, "#fff36a"), (0.5, YELLOW), (1, "#ffb400")])
    return over(img, shade, m)


def maze_walls(img, d, offsets, t, glow=0.55):
    """Blue double walls at distances `offsets` from a shape (d = distance map outside it)."""
    w = sum(ring(d, o, o + t) for o in offsets)
    w = np.clip(w, 0, 1)[..., None]
    img = add(img, hexc(WALL_GLOW), arr(blur(mask_img(w), 10)) * glow)
    return over(img, hexc(WALL), w)


def hwall(y0, y1, t):
    """Two horizontal wall lines spanning the full width (they join up from tube to tube)."""
    a = np.zeros((H, W, 1))
    a[y0:y0 + t] = 1
    a[y1 - t:y1] = 1
    return a


def pellet_row(y, spacing=45, size=16):
    a = np.zeros((H, W, 1))
    for x in np.arange(spacing / 2, W, spacing):
        a[int(y - size / 2):int(y + size / 2), int(x - size / 2):int(x + size / 2)] = 1
    return a


# ---------- A: the digit is a maze corridor ----------

def ridge_points(g, spacing):
    """Evenly spaced points along the middle of a filled shape (its medial ridge)."""
    din = edt(g)
    ridge = (din >= maximum_filter(din, size=7) - 1e-3) & (din > 0.4 * din.max())
    acc = []
    for y, x in np.argwhere(ridge):
        if not acc or np.min(np.hypot(np.array([a[0] for a in acc]) - y, np.array([a[1] for a in acc]) - x)) >= spacing:
            acc.append((y, x))
    return acc


def opt_a(tile):
    img = np.zeros((H, W, 3)) + hexc("#000006")
    k = fx(tile)
    lab = is_label(tile)
    c = (W / 2, H * 0.48)
    g = arr(glyph(tile, "fira_b", W * 0.62, H * 0.48, c))[..., 0] > 0.5
    d = edt(~g)

    # top and bottom maze corridors with pellets, continuous across tubes
    for y0, y1, py in [(40, 130, 85), (H - 130, H - 40, H - 85)]:
        img = add(img, hexc(WALL_GLOW), arr(blur(mask_img(hwall(y0, y1, 8)), 10)) * 0.55)
        img = over(img, hexc(WALL), hwall(y0, y1, 8))
        img = over(img, hexc(PELLET), pellet_row(py, 45, 14))

    if lab:
        img = maze_walls(img, d, [10], 7)
        img = over(img, box_ramp(mask_img(g), [(0, "#fff36a"), (1, "#ffb400")]), arr(mask_img(g)))
        return to_image(img)

    # corridor walls: inner edge just outside the digit, outer edge parallel to it
    img = maze_walls(img, d, [16, 42], 8)

    # pellets along the corridor, a chomper partway along, the pellets behind it eaten
    sp = 46
    pts = ridge_points(g, sp)
    rng = random.Random(500 + tile_seed(tile))
    ci = rng.randrange(len(pts))
    cy, cx = pts[ci]
    others = [p for i, p in enumerate(pts) if i != ci]
    ny, nx = min(others, key=lambda p: math.hypot(p[0] - cy, p[1] - cx))
    dx, dy = nx - cx, ny - cy
    ang = math.degrees(math.atan2(dy, dx))
    keep = [p for p in others
            if not ((p[1] - cx) * dx + (p[0] - cy) * dy < 0 and math.hypot(p[0] - cy, p[1] - cx) < 2.6 * sp)]
    # power pellets at the highest and lowest points of the digit
    hi = min(keep, key=lambda p: p[0])
    lo = max(keep, key=lambda p: p[0])
    yy, xx = np.mgrid[0:H, 0:W]
    pel = np.zeros((H, W))
    for p in keep:
        if p in (hi, lo):
            pel = np.maximum(pel, disc(np.hypot(yy - p[0], xx - p[1]), 22))
        else:
            pel[p[0] - 8:p[0] + 8, p[1] - 8:p[1] + 8] = 1
    img = add(img, hexc("#ff8a6a"), arr(blur(mask_img(pel[..., None]), 8)) * 0.5)
    img = over(img, hexc(PELLET), pel[..., None])
    img = draw_chomper(img, cx, cy, 40, ang, 76)
    return to_image(img)


# ---------- B: pixel score digits + sprite ----------

_D = {  # 7 x 9 chunky arcade digits
    "0": ".#####. ##...## ##...## ##...## ##...## ##...## ##...## ##...## .#####.",
    "1": "...##.. ..###.. .####.. ...##.. ...##.. ...##.. ...##.. ...##.. .######",
    "2": ".#####. ##...## .....## ....##. ..###.. .##.... ##..... ##..... #######",
    "3": "####### ....##. ...##.. ..####. .....## .....## .....## ##...## .#####.",
    "4": "...###. ..####. .##.##. ##..##. ##..##. ####### ....##. ....##. ....##.",
    "5": "######. ##..... ##..... ######. .....## .....## .....## ##...## .#####.",
    "6": "..####. .##.... ##..... ######. ##...## ##...## ##...## ##...## .#####.",
    "7": "####### ##...## ....##. ...##.. ..##... ..##... ..##... ..##... ..##...",
    "8": ".#####. ##...## ##...## ##...## .#####. ##...## ##...## ##...## .#####.",
    "9": ".#####. ##...## ##...## ##...## .###### .....## .....## ....##. .####..",
}
_S = {  # 5 x 7 letters and arrows for the label tiles
    "A": ".###. #...# #...# ##### #...# #...# #...#",
    "D": "###.. #..#. #...# #...# #...# #..#. ###..",
    "E": "##### #.... #.... ####. #.... #.... #####",
    "H": "#...# #...# #...# ##### #...# #...# #...#",
    "M": "#...# ##.## #.#.# #.#.# #...# #...# #...#",
    "N": "#...# #...# ##..# #.#.# #..## #...# #...#",
    "O": ".###. #...# #...# #...# #...# #...# .###.",
    "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "→": "......#... ......##.. #########. ########## #########. ......##.. ......#...",
    "←": "...#...... ..##...... .######### ########## .######### ..##...... ...#......",
}
BIG = {k: np.array([[c == "#" for c in row] for row in v.split()]) for k, v in _D.items()}
SMALL = {k: np.array([[c == "#" for c in row] for row in v.split()]) for k, v in _S.items()}

GHOST_SPRITE = [  # my own 14 x 14 ghost: # body, w eye white, b pupil
    ".....####.....",
    "...########...",
    "..##########..",
    ".##ww####ww##.",
    ".#wwww##wwww#.",
    ".#wwbb##wwbb#.",
    "##wwbb##wwbb##",
    "###ww####ww###",
    "##############",
    "##############",
    "##############",
    "##############",
    "##.###..###.##",
    "#...##..##...#",
]


def chomper_sprite(n=13, angle=0.0):
    c = (n - 1) / 2
    rows = []
    for j in range(n):
        row = ""
        for i in range(n):
            dx, dy = i - c, j - c
            inside = dx * dx + dy * dy <= (c + 0.45) ** 2
            a = math.degrees(math.atan2(dy, dx)) - angle
            a = (a + 180) % 360 - 180
            mouth = abs(a) < 40 and (dx * dx + dy * dy) > 0.6
            row += "#" if inside and not mouth else "."
        rows.append(row)
    return rows


def word_bitmap(text, font):
    parts = []
    for ch in text:
        parts += [font[ch], np.zeros((font[ch].shape[0], 1), bool)]
    return np.hstack(parts[:-1])


def cells(bm, cell, center):
    rows, cols = bm.shape
    x0 = int(round((center[0] - cols * cell / 2) / 4) * 4)
    y0 = int(round((center[1] - rows * cell / 2) / 4) * 4)
    return [(x0 + c * cell, y0 + r * cell, r / max(rows - 1, 1)) for r, c in zip(*np.nonzero(bm))], (x0, y0)


def paint_cells(img, cl, cell, stops, inset=0):
    m = np.zeros((H, W, 1))
    col = np.zeros((H, W, 3))
    for x, y, f in cl:
        m[y + inset:y + cell - inset, x + inset:x + cell - inset] = 1
        col[y:y + cell, x:x + cell] = ramp(np.array(f), stops)
    return over(img, col, m), m


def draw_sprite(img, rows, cell, center, palette):
    n = len(rows)
    x0 = int(round((center[0] - len(rows[0]) * cell / 2) / 4) * 4)
    y0 = int(round((center[1] - n * cell / 2) / 4) * 4)
    for ch, colr in palette.items():
        m = np.zeros((H, W, 1))
        for j, row in enumerate(rows):
            for i, c in enumerate(row):
                if c == ch:
                    m[y0 + j * cell:y0 + (j + 1) * cell, x0 + i * cell:x0 + (i + 1) * cell] = 1
        if ch == "#":
            img = add(img, hexc(colr), arr(blur(mask_img(m), 14)) * 0.45)
        img = over(img, hexc(colr), m)
    return img, (x0, x0 + len(rows[0]) * cell)


DIGIT_STOPS = [(0, "#fff58a"), (0.55, "#ffd400"), (1, "#ff9d00")]


def opt_b(tile):
    img = np.zeros((H, W, 3)) + hexc("#00000a")
    # the score digit: 7 x 9 cells of 60 px, which sits exactly on the tube grid
    if is_label(tile):
        word = "DATE" if tile == "date" else "MONTH"
        arrow = "→" if tile == "date" else "←"
        cl, _ = cells(word_bitmap(word, SMALL), 16, (W / 2, 300))
        img, m = paint_cells(img, cl, 16, DIGIT_STOPS)
        cl2, _ = cells(SMALL[arrow], 24, (W / 2, 500))
        img, m2 = paint_cells(img, cl2, 24, DIGIT_STOPS)
        m = np.maximum(m, m2)
    else:
        cl, _ = cells(BIG[tile], 60, (W / 2, 390))
        img, m = paint_cells(img, cl, 60, DIGIT_STOPS)
    img = add(img, hexc("#ff9d00"), arr(blur(mask_img(m), 30)) * 0.35)

    # sprite strip: pellet row across the tube, with a chomper or a ghost on it
    sy = 828
    if is_label(tile):
        sprite = ("chomp", 0 if tile == "date" else 180)
    else:
        i = int(tile) % 5
        sprite = ("chomp", 0) if i == 0 else ("ghost", GHOSTS[i - 1])
    if sprite[0] == "chomp":
        rows, pal = chomper_sprite(13, sprite[1]), {"#": YELLOW}
    else:
        rows, pal = GHOST_SPRITE, {"#": sprite[1], "w": "#ffffff", "b": "#2121de"}
    # pellets: 12 px squares on a 60 px pitch, skipping the sprite (and behind a chomper)
    pel = np.zeros((H, W, 1))
    x_lo, x_hi = W / 2 - 100, W / 2 + 100
    for x in range(24, W, 60):
        if x_lo < x + 6 and x < x_hi:
            continue
        if sprite[0] == "chomp" and ((sprite[1] == 0 and x < W / 2) or (sprite[1] == 180 and x > W / 2)):
            continue
        pel[sy - 4:sy + 8, x:x + 12] = 1
    img = over(img, hexc(PELLET), pel)
    img, _ = draw_sprite(img, rows, 12, (W / 2, sy + 2), pal)
    return to_image(scanlines(img, 0.12))


# ---------- C: digit made of pellets, chomper eating into it ----------

def frame_walls():
    """Rounded double maze wall just inside the tube edge."""
    yy, xx = np.mgrid[0:H, 0:W]

    def rr_dist(inset, r):
        # distance outside a rounded rectangle (negative inside)
        qx = np.abs(xx - W / 2 + 0.5) - (W / 2 - inset - r)
        qy = np.abs(yy - H / 2 + 0.5) - (H / 2 - inset - r)
        return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r

    w = np.maximum(ring(-rr_dist(14, 44), 0, 8), ring(-rr_dist(40, 22), 0, 8))
    return w[..., None]


def opt_c(tile):
    img = np.zeros((H, W, 3)) + hexc("#000008")
    k = fx(tile)
    lab = is_label(tile)
    w = frame_walls()
    img = add(img, hexc(WALL_GLOW), arr(blur(mask_img(w), 10)) * 0.55)
    img = over(img, hexc(WALL), w)
    # power pellets in the frame's corners
    yy, xx = np.mgrid[0:H, 0:W]
    pp = np.zeros((H, W))
    for px, py in [(92, 92), (W - 92, 92), (92, H - 92), (W - 92, H - 92)]:
        pp = np.maximum(pp, disc(np.hypot(yy - py, xx - px), 22))
    img = add(img, hexc("#ff8a6a"), arr(blur(mask_img(pp[..., None]), 14)) * 0.6)
    img = over(img, hexc(PELLET), pp[..., None])

    c = (W / 2, H * 0.49)
    g = arr(glyph(tile, "fira_b", W * 0.64, H * 0.56, c))[..., 0]
    if lab:
        # label words are too small to draw in dots: solid pellet colour instead
        img = add(img, hexc("#ff7a5a"), arr(blur(mask_img(g[..., None]), 10)) * 0.45)
        return to_image(over(img, hexc(PELLET), g[..., None]))

    # sample the glyph on a pellet grid (20 px pitch = 5 panel px)
    pitch, dot = 20, 12
    ny, nx = H // pitch, W // pitch
    cov = g[:ny * pitch, :nx * pitch].reshape(ny, pitch, nx, pitch).mean(axis=(1, 3))
    on = cov > 0.45

    # chomper at the same spot on every tube, nibbling the digit's left edge along its middle
    ys, xs = np.nonzero(on)
    cy_cell = int(round((ys.min() + ys.max()) / 2))
    cy, cx, cr = cy_cell * pitch + pitch / 2, 132, 64
    for y, x in zip(ys, xs):
        if abs(y - cy_cell) <= 2 and x * pitch + pitch / 2 < cx + cr * 0.7:
            on[y, x] = False

    pel = np.zeros((H, W, 1))
    off = (pitch - dot) // 2
    for y, x in zip(*np.nonzero(on)):
        pel[y * pitch + off:y * pitch + off + dot, x * pitch + off:x * pitch + off + dot] = 1
    img = add(img, hexc("#ff7a5a"), arr(blur(mask_img(pel), 10)) * 0.45)
    img = over(img, hexc(PELLET), pel)
    img = draw_chomper(img, cx, cy, cr, 0, 80, glow_a=0.7)
    return to_image(img)


# ---------- D: ghost digits on a bright cabinet background ----------

def halftone_bg():
    img = vgrad([(0, "#ffe94d"), (0.6, "#ffd23a"), (0.86, "#ffb52e"), (0.861, "#000008"), (1, "#000008")])
    yy, xx = np.mgrid[0:H, 0:W]
    p = 20
    t = np.clip((yy - H * 0.05) / (H * 0.8), 0, 1)
    r = 2 + 7 * t ** 1.3
    d = np.hypot((xx % p) - p / 2 + 0.5, (yy % p) - p / 2 + 0.5)
    dots = disc(d, r) * (yy < H * 0.86)
    img = over(img, hexc("#ff9a1a"), dots[..., None] * 0.55)
    # maze strip along the bottom: double wall + pellets, continuous across tubes
    y0 = int(H * 0.86)
    img = over(img, hexc(WALL), hwall(y0 + 10, H - 10, 8))
    img = over(img, hexc(PELLET), pellet_row((y0 + H) / 2, 45, 14))
    return img


def opt_d(tile):
    img = halftone_bg()
    k = fx(tile)
    lab = is_label(tile)
    c = (W / 2, H * 0.44)
    col = GHOSTS[0] if lab else GHOSTS[int(tile) % 4]
    fill = arr(glyph(tile, "fira_b", W * 0.66, H * 0.56, c, stroke=round(14 * k)))[..., 0]
    g = fill > 0.5
    ys, xs = np.nonzero(g)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    yy, xx = np.mgrid[0:H, 0:W]
    if not lab:
        # wavy ghost skirt: scallops cut out of the bottom edge
        per = 64
        for sx in np.arange(x0 + per / 2, x1 + per, per):
            g &= np.hypot(yy - (y1 + 6), xx - sx) > 22
    d = edt(~g)
    body = g.astype(float)
    outline = disc(d, round(16 * k))
    # drop shadow, black outline, glossy body
    sh = np.roll(np.roll(outline, round(14 * k), 0), round(14 * k), 1)
    img = over(img, hexc("#8a3a00"), sh[..., None] * 0.45)
    img = over(img, hexc("#000000"), outline[..., None])
    bm = mask_img(body[..., None])
    shade = 0.8 * hexc(col) + 0.2 * box_ramp(bm, [(0, "#ffffff"), (0.15, col), (0.7, col), (1, "#000000")])
    img = over(img, shade, body[..., None])
    # gloss highlight along the upper-left edges
    din = edt(g)
    hi = (ring(din, 7 * k, 13 * k) * (np.roll(g, round(16 * k), 0) == 0) * (np.roll(g, round(16 * k), 1) == 0))
    img = add(img, np.ones(3), hi[..., None] * 0.55)

    if not lab:
        # eyes near the top of the digit, pupils looking a different way per digit
        rng = random.Random(900 + tile_seed(tile))
        ex, ey = (x0 + x1) / 2, y0 + (y1 - y0) * 0.2
        lx, ly = rng.choice([(1, 0), (-1, 0), (0, 1), (1, -0.6), (-1, -0.6), (0.7, 0.7)])
        for side in (-1, 1):
            cx = ex + side * 40
            de = np.hypot((xx - cx) / 33, (yy - ey) / 42)
            img = over(img, hexc("#000000"), np.clip((1.18 - de) * 30, 0, 1)[..., None])
            img = over(img, hexc("#ffffff"), np.clip((1.0 - de) * 30, 0, 1)[..., None])
            dp = np.hypot(xx - (cx + lx * 14), yy - (ey + ly * 18))
            img = over(img, hexc("#2121de"), disc(dp, 17)[..., None])
    return to_image(img)


OPTIONS = {
    "A-maze-corridor": opt_a,
    "B-pixel-score": opt_b,
    "C-pellet-digits": opt_c,
    "D-ghost-digits": opt_d,
}
