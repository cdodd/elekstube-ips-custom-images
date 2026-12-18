"""Cosmos theme (deep space): four options.

Render: python3 tools/clockkit.py render tools/themes/cosmos.py [OPTION ...]

A  nebula      glowing star-hot digits over a coloured nebula and starfield (dark)
B  constellation  digits drawn as star-chart constellations: stars joined by faint lines (dark)
C  space-age   1960s travel-poster: ringed planet, alien hills, cream digits (bright, full-bleed)
D  eclipse     black silhouette digits with a solar-eclipse corona and diamond-ring flare (dark)
"""
import math
import random

import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw

from clockkit import (H, W, add, arr, blur, box_ramp, fx, glyph, hexc, is_label, mask_img,
                      noise, over, ramp, tile_seed, to_image, vgrad)

GOTHIC = "/usr/share/fonts/opentype/urw-base35/URWGothic-Demi.otf"


# ---------- shared helpers ----------

def fbm(seed, octaves=((6, 1.0), (12, 0.5), (24, 0.25), (48, 0.12))):
    """Smooth fractal noise in 0..1, shape (H, W)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((H, W), np.float32)
    for cells, amp in octaves:
        small = rng.random((int(cells * H / W) + 2, cells + 2)).astype(np.float32)
        im = Image.fromarray(np.uint8(small * 255)).resize((W + 2 * W // cells, H + 2 * W // cells), Image.BICUBIC)
        a = np.asarray(im, np.float32)[W // cells: W // cells + H, W // cells: W // cells + W] / 255
        acc += a * amp
    acc -= acc.min()
    return acc / acc.max()


def starfield(seed, n=140, rmax=5, avoid=None):
    """Alpha (H, W, 1) of scattered stars; brighter ones get a soft halo."""
    rng = random.Random(seed)
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for _ in range(n):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        r = rng.choice([2, 2, 3, 3, 4, rmax])
        v = rng.randint(90, 255)
        d.ellipse((x - r, y - r, x + r, y + r), fill=v)
    a = arr(m) + arr(blur(m, 6)) * 0.6
    if avoid is not None:
        a = a * (1 - avoid)
    return np.clip(a, 0, 1)


def ring(tile, font, maxw, maxh, c, width):
    fill = glyph(tile, font, maxw, maxh, c)
    outer = glyph(tile, font, maxw, maxh, c, stroke=width)
    return fill, outer


# ---------- A: nebula ----------

def opt_a(tile):
    s = tile_seed(tile)
    n1 = fbm(100 + s)
    n2 = fbm(200 + s)
    yy, xx = np.mgrid[0:H, 0:W]
    # fade nebula toward the panel edges so tubes float on black
    edge = np.clip(np.minimum.reduce([xx, W - xx, yy, H - yy]) / 160, 0, 1)
    cloud1 = np.clip((n1 - 0.45) * 2.2, 0, 1) ** 1.6 * edge
    cloud2 = np.clip((n2 - 0.5) * 2.2, 0, 1) ** 1.6 * edge
    img = np.zeros((H, W, 3), np.float32)
    img = add(img, hexc("#7a1fa2"), cloud1[..., None] * 0.75)
    img = add(img, hexc("#0f7c9e"), cloud2[..., None] * 0.65)
    img = add(img, hexc("#ff5fa0"), (np.clip((n1 - 0.72) * 4, 0, 1) * edge)[..., None] * 0.5)
    img = add(img, np.ones(3), starfield(300 + s, n=160))

    c = (W / 2, H * 0.5)
    k = fx(tile)
    fill = glyph(tile, "fira_b", W * 0.78, H * 0.56, c)
    fa = arr(fill)
    # dark lane behind the glyph so the glow reads against the clouds
    img = over(img, hexc("#000000"), arr(blur(glyph(tile, "fira_b", W * 0.78, H * 0.56, c, stroke=round(22 * k)), 18)) * 0.7)
    img = add(img, hexc("#6a3cff"), arr(blur(fill, 60)) * 0.9)
    img = add(img, hexc("#ff3ea5"), arr(blur(fill, 22)) * 0.9)
    # body: hot core fading to violet at the edges, with star-dust sparkle
    dist = arr(blur(fill, 14 * k + 2))
    body = ramp(np.clip(dist[..., 0], 0, 1), [(0, "#8a2be2"), (0.5, "#ff7ad9"), (0.85, "#ffe6fb"), (1, "#ffffff")])
    img = over(img, body, fa)
    dust = starfield(400 + s, n=220, rmax=3) * fa
    img = add(img, hexc("#ffffff"), dust * 0.8)
    return to_image(noise(img, 0.015, seed=s))


# ---------- B: constellation ----------

# Single-stroke paths in a unit box (x right, y down). Stars sit on every vertex.
DIGIT_PATHS = {
    "0": [[(0.5, 0), (0.88, 0.14), (1, 0.5), (0.88, 0.86), (0.5, 1), (0.12, 0.86), (0, 0.5), (0.12, 0.14), (0.5, 0)]],
    "1": [[(0.2, 0.2), (0.55, 0), (0.55, 1)], [(0.2, 1), (0.9, 1)]],
    "2": [[(0.04, 0.2), (0.3, 0.02), (0.72, 0.02), (0.96, 0.24), (0.84, 0.48), (0.04, 1), (0.96, 1)]],
    "3": [[(0.04, 0.1), (0.42, 0), (0.86, 0.08), (0.92, 0.3), (0.42, 0.47), (0.96, 0.64), (0.9, 0.9),
           (0.5, 1), (0.04, 0.9)]],
    "4": [[(0.72, 1), (0.72, 0), (0.02, 0.7), (1, 0.7)]],
    "5": [[(0.92, 0), (0.16, 0), (0.08, 0.46), (0.55, 0.38), (0.96, 0.56), (0.9, 0.88), (0.5, 1), (0.04, 0.9)]],
    "6": [[(0.86, 0.06), (0.5, 0), (0.14, 0.2), (0.02, 0.62), (0.14, 0.92), (0.5, 1), (0.88, 0.9), (0.96, 0.66),
           (0.7, 0.45), (0.3, 0.45), (0.04, 0.6)]],
    "7": [[(0.02, 0), (0.98, 0), (0.38, 1)]],
    "8": [[(0.5, 0.46), (0.14, 0.3), (0.16, 0.08), (0.5, 0), (0.84, 0.08), (0.86, 0.3), (0.5, 0.46),
           (0.94, 0.66), (0.88, 0.92), (0.5, 1), (0.12, 0.92), (0.06, 0.66), (0.5, 0.46)]],
}
DIGIT_PATHS["9"] = [[(1 - x, 1 - y) for x, y in p] for p in DIGIT_PATHS["6"]]

LETTER_PATHS = {
    "D": [[(0, 0), (0, 1), (0.55, 1), (0.95, 0.72), (0.95, 0.28), (0.55, 0), (0, 0)]],
    "A": [[(0, 1), (0.5, 0), (1, 1)], [(0.25, 0.55), (0.75, 0.55)]],
    "T": [[(0, 0), (1, 0)], [(0.5, 0), (0.5, 1)]],
    "E": [[(1, 0), (0, 0), (0, 1), (1, 1)], [(0, 0.5), (0.75, 0.5)]],
    "M": [[(0, 1), (0, 0), (0.5, 0.6), (1, 0), (1, 1)]],
    "N": [[(0, 1), (0, 0), (1, 1), (1, 0)]],
    "H": [[(0, 0), (0, 1)], [(1, 0), (1, 1)], [(0, 0.5), (1, 0.5)]],
    "O": [[(0.5, 0), (1, 0.3), (1, 0.7), (0.5, 1), (0, 0.7), (0, 0.3), (0.5, 0)]],
    "→": [[(0, 0.5), (1, 0.5)], [(0.62, 0.12), (1, 0.5), (0.62, 0.88)]],
    "←": [[(1, 0.5), (0, 0.5)], [(0.38, 0.12), (0, 0.5), (0.38, 0.88)]],
}
LABEL_TEXT = {"date": ("DATE", "→"), "month": ("MONTH", "←")}


def place(paths, x0, y0, w, h):
    return [[(x0 + x * w, y0 + y * h) for x, y in p] for p in paths]


def constellation_paths(tile):
    if not is_label(tile):
        w, h = W * 0.56, H * 0.52
        return place(DIGIT_PATHS[tile], (W - w) / 2, H * 0.5 - h / 2, w, h)
    word, arrow = LABEL_TEXT[tile]
    lw, lh, gap = 66, 110, 30          # every letter cell the same, so DATE and MONTH match in scale
    total = len("MONTH") * lw + (len("MONTH") - 1) * gap
    x = (W - (len(word) * lw + (len(word) - 1) * gap)) / 2
    out = []
    for ch in word:
        out += place(LETTER_PATHS[ch], x, H * 0.40 - lh / 2, lw, lh)
        x += lw + gap
    aw = total * 0.5
    out += place(LETTER_PATHS[arrow], (W - aw) / 2, H * 0.62 - 50, aw, 100)
    return out


def opt_b(tile):
    s = tile_seed(tile)
    rng = random.Random(500 + s)
    k = fx(tile)
    img = vgrad([(0, "#02030a"), (0.5, "#050a1c"), (1, "#02030a")])
    # faint star-chart graticule: declination arcs + right-ascension spokes, same on every tile
    g = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(g)
    cx, cy = W / 2, -900
    for r in range(1000, 2100, 150):
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=255, width=3)
    for ang in range(-30, 31, 10):
        a = math.radians(90 + ang)
        d.line([(cx + 950 * math.cos(a), cy + 950 * math.sin(a)), (cx + 2200 * math.cos(a), cy + 2200 * math.sin(a))],
               fill=255, width=3)
    img = add(img, hexc("#1d3a6e"), arr(g) * 0.55)
    img = add(img, hexc("#cfe0ff"), starfield(600 + s, n=110, rmax=4) * 0.7)

    paths = constellation_paths(tile)
    lines = Image.new("L", (W, H), 0)
    ld = ImageDraw.Draw(lines)
    lw = round(9 * k) if not is_label(tile) else 6
    for p in paths:
        ld.line(p, fill=255, width=lw, joint="curve")
    img = add(img, hexc("#3f7bff"), arr(blur(lines, 16)) * 0.7)
    img = over(img, hexc("#8fb4ff"), arr(lines) * 0.8)

    # stars on the vertices (deduplicated), mixed sizes, the big ones with cross flares
    pts = []
    for p in paths:
        for q in p:
            if all((q[0] - a) ** 2 + (q[1] - b) ** 2 > 100 for a, b in pts):
                pts.append(q)
    core = Image.new("L", (W, H), 0)
    flare = Image.new("L", (W, H), 0)
    cd, fd = ImageDraw.Draw(core), ImageDraw.Draw(flare)
    big = set(rng.sample(range(len(pts)), max(1, len(pts) // 4)))
    for i, (x, y) in enumerate(pts):
        r = (26 if i in big else 17) * (0.45 if is_label(tile) else 1)
        cd.ellipse((x - r, y - r, x + r, y + r), fill=255)
        if i in big:
            L = r * 3.2
            fd.line([(x - L, y), (x + L, y)], fill=255, width=6)
            fd.line([(x, y - L), (x, y + L)], fill=255, width=6)
    img = add(img, hexc("#6fa0ff"), arr(blur(core, 30)) * 1.0)
    img = add(img, hexc("#bcd3ff"), arr(blur(flare, 3)) * 0.9)
    img = add(img, hexc("#cfe0ff"), arr(blur(core, 8)) * 0.9)
    img = over(img, hexc("#ffffff"), arr(core))
    return to_image(noise(img, 0.01, seed=s))


# ---------- C: space-age travel poster ----------

def opt_c(tile):
    s = tile_seed(tile)
    img = vgrad([(0, "#0e1b33"), (0.38, "#1f5f6b"), (0.66, "#e9a56b"), (0.7, "#f4c27a")])
    yy, xx = np.mgrid[0:H, 0:W]

    # stars in the dark upper sky (same pattern on every tube)
    st = starfield(7, n=60, rmax=4)[..., 0] * np.clip(1 - yy / (H * 0.4), 0, 1)
    img = over(img, hexc("#f6ecd2"), st[..., None])

    # ringed planet, top right, identical on every tube
    px, py, pr = W * 0.80, H * 0.17, 120
    tilt = math.radians(-18)
    u = (xx - px) * math.cos(tilt) - (yy - py) * math.sin(tilt)
    v = (xx - px) * math.sin(tilt) + (yy - py) * math.cos(tilt)
    ellipse = (u / 250) ** 2 + (v / 58) ** 2
    ring_m = (ellipse < 1) & (ellipse > 0.55)
    disc = (xx - px) ** 2 + (yy - py) ** 2 < pr * pr
    back_ring = ring_m & (v < 0)
    front_ring = ring_m & (v >= 0)
    img = over(img, hexc("#d9603b"), (back_ring & ~disc)[..., None] * 1.0)
    band = ((yy - py + 0.3 * (xx - px)) // 34) % 2 == 0
    img = over(img, hexc("#f2b33d"), (disc & band)[..., None] * 1.0)
    img = over(img, hexc("#e39a2c"), (disc & ~band)[..., None] * 1.0)
    shade = disc & ((xx - px + 40) ** 2 + (yy - py + 40) ** 2 > (pr + 15) ** 2)
    img = over(img, hexc("#b8561f"), shade[..., None] * 0.6)
    img = over(img, hexc("#d9603b"), front_ring[..., None] * 1.0)
    img = over(img, hexc("#f6ecd2"), (ring_m & (ellipse > 0.86) & (ellipse < 0.92))[..., None] * 0.9)

    # small moon, left
    moon = (xx - W * 0.14) ** 2 + (yy - H * 0.08) ** 2 < 28 ** 2
    img = over(img, hexc("#f6ecd2"), moon[..., None] * 1.0)

    # layered alien hills (same on every tube so the skyline flows across)
    def hill(base, amp, f1, f2, ph):
        return base + amp * (np.sin(xx / W * math.pi * f1 + ph) * 0.6 + np.sin(xx / W * math.pi * f2 + ph * 2) * 0.4)
    img = over(img, hexc("#c4553a"), (yy > hill(H * 0.74, 22, 2, 6, 0.4))[..., None] * 1.0)
    img = over(img, hexc("#8e2f3c"), (yy > hill(H * 0.81, 26, 4, 2, 1.7))[..., None] * 1.0)
    img = over(img, hexc("#4a1a33"), (yy > hill(H * 0.89, 18, 2, 8, 2.9))[..., None] * 1.0)
    # crater rims on the front hill
    for cxr, cyr in [(0.22, 0.95), (0.72, 0.965)]:
        cr = ((xx - W * cxr) / 70) ** 2 + ((yy - H * cyr) / 16) ** 2
        img = over(img, hexc("#2c0f22"), ((cr < 1) & (yy > H * cyr))[..., None] * 1.0)
        img = over(img, hexc("#6b2640"), ((cr < 1) & (yy <= H * cyr))[..., None] * 1.0)

    # digit: cream with a long navy drop shadow and a thin coral inline
    k = fx(tile)
    c = (W / 2, H * 0.47)
    mw, mh = W * 0.80, H * 0.56
    fill = glyph(tile, GOTHIC, mw, mh, c)
    fa = arr(fill)
    shadow = np.zeros_like(fa)
    for i in range(1, round(22 * k) + 1, 2):
        shadow = np.maximum(shadow, np.roll(np.roll(fa, i, axis=0), i, axis=1))
    img = over(img, hexc("#0e1b33"), shadow)
    img = over(img, hexc("#f6ecd2"), fa)
    inner = arr(glyph(tile, GOTHIC, mw, mh, c))  # inline = slightly shifted copy edge
    edge = np.clip(inner - np.roll(np.roll(inner, -round(6 * k), axis=0), -round(6 * k), axis=1), 0, 1)
    img = over(img, hexc("#e9a56b"), edge * 0.8)

    # printed-poster grain
    return to_image(noise(img, 0.03, seed=s))


# ---------- D: eclipse ----------

def opt_d(tile):
    s = tile_seed(tile)
    k = fx(tile)
    img = np.zeros((H, W, 3), np.float32)
    img = add(img, hexc("#c9d6ff"), starfield(800 + s, n=70, rmax=3) * 0.5)

    c = (W / 2, H * 0.5)
    mw, mh = W * 0.74, H * 0.54
    fill = glyph(tile, "serif_b", mw, mh, c)
    fa = arr(fill)

    # corona: wide glow broken into rays around the glyph centre
    yy, xx = np.mgrid[0:H, 0:W]
    th = np.arctan2(yy - c[1], xx - c[0])
    rng = np.random.default_rng(900 + s)
    rays = np.zeros((H, W), np.float32)
    for f in (7, 11, 17, 29, 41):
        rays += np.sin(th * f + rng.uniform(0, 6.28)) * rng.uniform(0.5, 1.0)
    rays = 0.55 + 0.45 * np.tanh(rays * 0.6)
    # inside counters (holes of 0, 6, 8, 9, A...) keep only a soft, ray-free glow
    solid = ndimage.binary_fill_holes(fa[..., 0] > 0.5)
    hole = arr(blur(mask_img(solid & (fa[..., 0] <= 0.5)), 6))[..., 0]
    gain = 2.2 if not is_label(tile) else 3.2
    wide = arr(blur(fill, 70 * k))[..., 0] * (rays * (1 - hole) + 0.45 * hole)
    mid = arr(blur(fill, 28 * k))[..., 0] * (0.7 + 0.3 * rays)
    img = add(img, hexc("#ff7a1a"), (wide * gain)[..., None])
    img = add(img, hexc("#ffc861"), (mid * gain * 0.73)[..., None])

    # thin white-gold rim of light (chromosphere)
    outer = arr(glyph(tile, "serif_b", mw, mh, c, stroke=round(7 * k)))
    rim = np.clip(outer - fa, 0, 1)
    img = add(img, hexc("#fff1c9"), arr(blur(mask_img(rim), 4)) * 1.2)
    img = add(img, hexc("#ffffff"), rim * 0.9)

    # moon-dark body with a faint earthshine gradient
    body = box_ramp(fill, [(0, "#14110f"), (1, "#030303")])
    img = over(img, body, fa)

    # diamond-ring flare on the upper-right of the rim
    rr = rim[..., 0]
    ys, xs = np.nonzero(rr > 0.5)
    if len(xs):
        score = xs - ys * 0.9
        i = int(np.argmax(score))
        fx_, fy_ = xs[i], ys[i]
        fl = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(fl)
        R = 16 * k + 4
        d.ellipse((fx_ - R, fy_ - R, fx_ + R, fy_ + R), fill=255)
        img = add(img, hexc("#ffffff"), arr(blur(fl, 30)) * 1.5)
        img = add(img, hexc("#ffffff"), arr(blur(fl, 6)) * 1.2)
        st = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(st)
        L = 120 * k + 30
        d.line([(fx_ - L, fy_), (fx_ + L, fy_)], fill=255, width=5)
        d.line([(fx_, fy_ - L * 0.6), (fx_, fy_ + L * 0.6)], fill=255, width=4)
        img = add(img, hexc("#fff6e0"), arr(blur(st, 3)) * 0.9)
    return to_image(img)


OPTIONS = {
    "A-nebula": opt_a,
    "B-constellation": opt_b,
    "C-space-age-poster": opt_c,
    "D-eclipse": opt_d,
}
