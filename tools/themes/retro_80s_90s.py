"""80s and 90s theme: five options, from Memphis-design confetti to 90s web WordArt.

Render: python3 tools/clockkit.py render tools/themes/retro_80s_90s.py [OPTION ...]

A and B are 80s (Memphis shapes, retro sunset stripes); C, D and E are 90s
(paper-cup brush stroke, slime, WordArt with a tiled star background).
Saved sets: A -> sets/80s-memphis/, B -> sets/80s-sunset-stripes/, C -> sets/90s-paper-cup/,
D -> sets/90s-slime/, E -> sets/90s-wordart/
"""
import math
import random

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from clockkit import (H, W, add, arr, blur, box_ramp, fx, glyph, hexc, is_label, mask_img, noise,
                      over, ramp, tile_seed, to_image, vgrad)

URW = "/usr/share/fonts/opentype/urw-base35/"
GOTHIC = URW + "URWGothic-Demi.otf"
GOTHIC_O = URW + "URWGothic-DemiOblique.otf"
BOOKMAN_I = URW + "URWBookman-DemiItalic.otf"


def smooth_noise(n, knots, rng, lo=-1.0, hi=1.0):
    """1-D smooth random curve of length n through `knots` random points."""
    xs = np.linspace(0, n - 1, knots)
    ys = [rng.uniform(lo, hi) for _ in range(knots)]
    out = np.interp(np.arange(n), xs, ys)
    return ndimage.gaussian_filter1d(out, n / knots * 0.35)


def bbox_t(mask_a):
    """0..1 vertical position within the mask's bounding box, per row (H, W)."""
    rows = np.where(mask_a.max(axis=1) > 0.5)[0]
    y0, y1 = rows.min(), rows.max()
    yy = np.arange(H)[:, None].repeat(W, 1)
    return np.clip((yy - y0) / max(1, y1 - y0), 0, 1)


# ---------- A: Memphis confetti (80s) ----------

MEMPHIS = ["#ff5fa2", "#2ec4b6", "#ffd23f", "#9b7bff", "#ffffff"]


def memphis_shape(dr, kind, cx, cy, s, col, rng):
    w = max(6, round(s * 0.16))
    if kind == "squiggle":
        pts = [(cx - s + i * 2 * s / 40, cy + math.sin(i / 40 * 3 * math.pi) * s * 0.28) for i in range(41)]
        dr.line(pts, fill=col, width=w, joint="curve")
    elif kind == "zigzag":
        pts = [(cx - s + i * s / 3, cy + (s * 0.25 if i % 2 else -s * 0.25)) for i in range(7)]
        dr.line(pts, fill=col, width=w, joint="curve")
    elif kind == "triangle":
        a = rng.uniform(0, 2 * math.pi)
        pts = [(cx + s * 0.7 * math.cos(a + k * 2 * math.pi / 3), cy + s * 0.7 * math.sin(a + k * 2 * math.pi / 3)) for k in range(3)]
        dr.polygon(pts, fill=col)
    elif kind == "ring":
        r = s * 0.45
        dr.ellipse((cx - r, cy - r, cx + r, cy + r), outline=col, width=w)
    elif kind == "half":
        r = s * 0.5
        start = rng.choice([0, 90, 180, 270])
        dr.pieslice((cx - r, cy - r, cx + r, cy + r), start, start + 180, fill=col)
    elif kind == "dots":
        r = max(5, s * 0.09)
        for i in range(3):
            for j in range(3):
                x, y = cx + (i - 1) * s * 0.38, cy + (j - 1) * s * 0.38
                dr.ellipse((x - r, y - r, x + r, y + r), fill=col)
    elif kind == "plus":
        dr.line((cx - s * 0.4, cy, cx + s * 0.4, cy), fill=col, width=w)
        dr.line((cx, cy - s * 0.4, cx, cy + s * 0.4), fill=col, width=w)


def opt_a(tile):
    rng = random.Random(800 + tile_seed(tile))
    bg = "#0b0a10"
    img = np.zeros((H, W, 3)) + hexc(bg)
    # faint dot grid (period 30 divides 540, so it continues from tube to tube)
    yy, xx = np.mgrid[0:H, 0:W]
    dots = (((xx + 15) % 30 - 15) ** 2 + ((yy + 15) % 30 - 15) ** 2) < 9
    img = over(img, hexc("#3a3550"), dots[..., None] * 1.0)

    pil = to_image(img)
    dr = ImageDraw.Draw(pil)
    kinds = ["squiggle", "zigzag", "triangle", "ring", "half", "dots", "plus"]
    rng.shuffle(kinds)
    cells = [(100, 115), (285, 85), (450, 135), (95, 855), (280, 890), (455, 840)]
    cols = MEMPHIS[:]
    for i, (cx, cy) in enumerate(cells):
        kind = kinds[i % len(kinds)]
        col = cols[(i + tile_seed(tile)) % len(cols)]
        memphis_shape(dr, kind, cx + rng.uniform(-20, 20), cy + rng.uniform(-20, 20), rng.uniform(70, 95), col, rng)
    img = np.asarray(pil, np.float32) / 255

    k = fx(tile)
    c = (W / 2 - 8 * k, H * 0.49)
    o = 24 * k
    gm = lambda center, stroke=0: glyph(tile, GOTHIC, W * 0.76, H * 0.52, center, stroke)  # noqa: E731
    s = round(12 * k)
    # hatched teal drop shadow
    sc = (c[0] + o, c[1] + o)
    img = over(img, hexc(bg), arr(gm(sc, s)))
    hatch = (((xx - yy) % round(28 * max(k, 0.6))) < round(14 * max(k, 0.6)))[..., None]
    img = over(img, hexc("#2ec4b6"), arr(gm(sc)) * hatch)
    # main digit: yellow with a black cut-out outline
    img = over(img, hexc(bg), arr(gm(c, s)))
    fill = gm(c)
    img = over(img, hexc("#ffd23f"), arr(fill))
    # pink inline stripe just inside the top-left edge
    inner = np.clip(arr(fill) - arr(gm((c[0] + 9 * k, c[1] + 9 * k))), 0, 1) * arr(fill)
    img = over(img, hexc("#ff5fa2"), inner)
    return to_image(img)


# ---------- B: sunset stripes (80s retro tee) ----------

STRIPES = ["#ffd23f", "#ffa62b", "#ff6a3d", "#e0306e", "#8a2be2"]


def opt_b(tile):
    img = vgrad([(0, "#1c0f2e"), (0.55, "#120a1f"), (1, "#07040c")])
    # rainbow band across the tile, lined up from tube to tube
    y0, band, gap = 560, 30, 10
    for i, col in enumerate(STRIPES):
        a = np.zeros((H, W, 1))
        a[y0 + i * (band + gap): y0 + i * (band + gap) + band] = 1
        img = over(img, hexc(col), a)

    k = fx(tile)
    c = (W / 2, H * 0.47)
    gm = lambda stroke=0: glyph(tile, BOOKMAN_I, W * 0.84, H * 0.50, c, stroke)  # noqa: E731
    img = add(img, hexc("#ff6a3d"), arr(blur(gm(round(10 * k)), 40)) * 0.45)
    img = over(img, hexc("#0d0716"), arr(gm(round(26 * k))))
    img = over(img, hexc("#fff1d6"), arr(gm(round(14 * k))))
    img = over(img, hexc("#0d0716"), arr(gm(round(7 * k))))
    fill = gm()
    t = bbox_t(arr(fill)[..., 0])
    idx = np.minimum((t * len(STRIPES)).astype(int), len(STRIPES) - 1)
    pal = np.array([hexc(col) for col in STRIPES])
    img = over(img, pal[idx], arr(fill))
    return to_image(noise(img, 0.02, seed=tile_seed(tile)))


# ---------- C: paper-cup brush stroke (90s, bright) ----------

def opt_c(tile):
    rng = random.Random(90)  # same stroke on every tube, like a repeating print
    img = np.ones((H, W, 3)) * hexc("#fbfaf6")
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    th = math.radians(-16)
    cx, cy = W / 2, H * 0.56
    u = (xx - cx) * math.cos(th) + (yy - cy) * math.sin(th)
    v = -(xx - cx) * math.sin(th) + (yy - cy) * math.cos(th)
    vi = np.clip((v + 400).astype(int), 0, 799)
    hw = 125
    ui = np.clip((u + 1000).astype(int), 0, 1999)
    top = hw + smooth_noise(2000, 40, rng, -1, 1)[ui] * 14
    bot = hw + smooth_noise(2000, 40, rng, -1, 1)[ui] * 14
    # bristle ends: each v row ends at its own u, giving a dry, streaky tail
    end_l = -250 - smooth_noise(800, 220, rng, -70, 70)
    streak = smooth_noise(800, 400, rng, 0, 1)
    inside = (v > -top) & (v < bot) & (u > end_l[vi])
    # thin bristle gaps along the stroke, mostly towards the tail and the edges
    edginess = np.clip((np.abs(v) - 50) / 75, 0, 1) + np.clip((-u - 60) / 200, 0, 1)
    dry = streak[vi] < 0.22 * edginess
    paint = (inside & ~dry).astype(np.float32)
    shade = 0.88 + 0.12 * streak[vi]
    teal = hexc("#22b5c4")[None, None, :] * shade[..., None]
    img = over(img, teal, arr(blur(mask_img(paint), 1.2)))

    # purple squiggle crossing the stroke
    sq = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(sq)
    pts = []
    for i in range(121):
        t = i / 120
        x = -40 + t * (W + 80)
        y = H * 0.30 + t * H * 0.42 + math.sin(t * 5.2 * math.pi) * 70
        pts.append((x, y))
    d.line(pts, fill=255, width=22, joint="curve")
    img = over(img, hexc("#6b2fbf"), arr(blur(sq, 1)))

    k = fx(tile)
    c = (W / 2, H * 0.49)
    gm = lambda stroke=0: glyph(tile, GOTHIC_O, W * 0.80, H * 0.52, c, stroke)  # noqa: E731
    img = over(img, hexc("#fbfaf6"), arr(gm(round(16 * k))))
    img = over(img, hexc("#1d0f3a"), arr(gm()))
    return to_image(noise(img, 0.012, seed=tile_seed(tile)))


# ---------- D: slime (90s kids' TV) ----------

def slime_shade(binary, k, img):
    a = arr(blur(mask_img(binary), 1.5 * max(k, 0.6)))
    dist = ndimage.distance_transform_edt(binary)
    t = np.clip(dist / (34 * k), 0, 1)
    col = ramp(t, [(0, "#1d7a08"), (0.35, "#4fd81a"), (1, "#a8ff4a")])
    img = add(img, hexc("#5cff1f"), arr(blur(mask_img(binary), 36 * k)) * 0.35)
    img = over(img, col, a)
    sh = round(12 * k)
    shifted = np.zeros_like(binary)
    shifted[sh:, sh:] = binary[:-sh, :-sh]
    spec = binary & ~shifted
    spec = ndimage.binary_erosion(spec, iterations=max(1, round(2 * k)))
    img = add(img, np.ones(3), arr(blur(mask_img(spec), 3 * k)) * 0.65)
    return img


def opt_d(tile):
    rng = random.Random(1990 + tile_seed(tile))
    img = vgrad([(0, "#2a0b4a"), (0.6, "#16052b"), (1, "#0a0214")])
    k = fx(tile)
    c = (W / 2, H * 0.43)
    g = arr(glyph(tile, "fira_b", W * 0.78, H * 0.50, c))[..., 0] > 0.5
    m = Image.fromarray(np.uint8(g * 255))
    d = ImageDraw.Draw(m)
    # drips from the lower edges of strokes
    cols = np.where(g.any(axis=0))[0]
    n = 2 if is_label(tile) else 6
    tries = 0
    placed = []
    while len(placed) < n and tries < 200:
        tries += 1
        x = int(rng.choice(cols))
        if any(abs(x - p) < 60 * k for p in placed):
            continue
        col = g[:, x]
        ends = [e for e in np.where(col[:-1] & ~col[1:])[0]
                if (not is_label(tile) or e < c[1])
                and not g[e + 1:e + int(230 * k), max(0, x - int(30 * k)):x + int(30 * k)].any()]
        if len(ends) == 0:
            continue
        y = int(rng.choice(ends))
        w = rng.uniform(26, 40) * k
        L = rng.uniform(50, 190) * k
        if y + L > 880:
            L = max(30 * k, 880 - y)
        d.rounded_rectangle((x - w / 2, y - w, x + w / 2, y + L), radius=w / 2, fill=255)
        r = w * 0.72
        d.ellipse((x - r, y + L - r, x + r, y + L + r), fill=255)
        placed.append(x)
    # slime puddle along the bottom (wave period 270 divides 540)
    xs = np.arange(W)
    surf = 905 + 14 * np.sin(2 * math.pi * xs / 270)
    pool = np.arange(H)[:, None] > surf[None, :]
    a = np.maximum(np.asarray(m, np.float32) / 255, pool)
    goo = np.asarray(blur(mask_img(a), 9 * max(k, 0.6)), np.float32) / 255 > 0.45
    img = slime_shade(goo, k, img)
    # a few bubbles in the puddle
    pil = to_image(img)
    dr = ImageDraw.Draw(pil)
    for _ in range(3):
        bx, by, br = rng.uniform(40, 500), rng.uniform(930, 950), rng.uniform(6, 11)
        dr.ellipse((bx - br, by - br, bx + br, by + br), outline="#d8ff9a", width=3)
    return pil


# ---------- E: 90s web page WordArt ----------

def star_tile():
    rng = random.Random(1997)
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for _ in range(70):
        x, y, r = rng.uniform(0, W), rng.uniform(0, H), rng.choice([3, 3, 4, 5])
        d.ellipse((x - r, y - r, x + r, y + r), fill=rng.randint(110, 255))
    for _ in range(9):
        x, y, s = rng.uniform(20, W - 20), rng.uniform(20, H - 20), rng.uniform(16, 26)
        d.polygon([(x, y - s), (x + s * 0.18, y - s * 0.18), (x + s, y), (x + s * 0.18, y + s * 0.18),
                   (x, y + s), (x - s * 0.18, y + s * 0.18), (x - s, y), (x - s * 0.18, y - s * 0.18)], fill=255)
    return m


def opt_e(tile):
    img = vgrad([(0, "#000016"), (1, "#05002a")])
    stars = star_tile()
    img = add(img, hexc("#bcd2ff"), arr(stars))
    img = add(img, hexc("#6f8cff"), arr(blur(stars, 6)) * 0.6)

    # "under construction" hazard band (stripe period 60 divides 540)
    yy, xx = np.mgrid[0:H, 0:W]
    y0, y1 = 868, 932
    band = ((yy >= y0) & (yy < y1))[..., None]
    stripe = (((xx + yy) % 60) < 30)[..., None]
    img = over(img, hexc("#111111"), band * 1.0)
    img = over(img, hexc("#ffd400"), band * stripe)
    for y in (y0 - 6, y1):
        a = np.zeros((H, W, 1))
        a[y:y + 6] = 1
        img = over(img, hexc("#111111"), a)

    k = fx(tile)
    c = (W / 2 - 14 * k, H * 0.44)
    gm = lambda center=c, stroke=0: glyph(tile, "sans_bi", W * 0.78, H * 0.52, center, stroke)  # noqa: E731
    front = arr(gm())[..., 0]
    depth = round(30 * k)
    ext = np.zeros((H, W))
    for i in range(depth, 0, -1):
        layer = np.roll(np.roll(front, i, axis=0), i, axis=1)
        col = ramp(np.array(i / depth), [(0, "#4a37ff"), (1, "#150a5c")])
        img = over(img, col, layer[..., None])
        ext = np.maximum(ext, layer)
    img = over(img, hexc("#0a0520"), arr(gm(stroke=round(5 * k))) * (1 - front[..., None]))
    rainbow = box_ramp(gm(), [(0, "#ff2d55"), (0.2, "#ff9500"), (0.4, "#ffe600"),
                              (0.6, "#28e05c"), (0.8, "#1ea0ff"), (1, "#b14dff")])
    img = over(img, rainbow, front[..., None])
    # glossy highlight on the upper half of the face
    t = bbox_t(front)
    img = add(img, np.ones(3), front[..., None] * (np.clip(0.42 - t, 0, 0.42) / 0.42 * 0.45)[..., None])
    return to_image(img)


OPTIONS = {
    "A-memphis": opt_a,
    "B-sunset-stripes": opt_b,
    "C-paper-cup": opt_c,
    "D-slime": opt_d,
    "E-wordart": opt_e,
}
