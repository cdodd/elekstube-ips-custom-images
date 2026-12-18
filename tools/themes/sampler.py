"""Style sampler: four directions the repo doesn't have yet, to pick a theme from.

Render: python3 tools/clockkit.py render tools/themes/sampler.py [OPTION ...]
Saved sets: A -> sets/split-flap/, C -> sets/sumi-ink/

A  split-flap   mechanical flip-clock cards: off-white digits split by a hinge (dark)
B  marble-gold  embossed gold serif digits on white marble, thin gold frame (bright, full-bleed)
C  sumi-ink     brush-ink digits on washi paper with an enso wash and a red kanji seal (bright)
D  aurora       glowing white digits under northern lights, pine-tree silhouettes (dark)
"""
import math
import random

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from clockkit import (H, KANJI, W, add, arr, blur, box_ramp, font, fx, glyph, hexc, is_label,
                      mask_img, noise, over, ramp, text_mask, tile_seed, to_image, vgrad)

DIDONE_B = "/usr/share/fonts/truetype/noto/NotoSerifDisplay-Bold.ttf"
SERIF_CJK_B = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


# ---------- shared helpers ----------

def fbm(seed, octaves=((4, 1.0), (8, 0.5), (16, 0.25), (32, 0.12), (64, 0.06))):
    """Smooth fractal noise in 0..1, shape (H, W)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((H, W), np.float32)
    for cells, amp in octaves:
        small = rng.random((int(cells * H / W) + 3, cells + 3)).astype(np.float32)
        big = ndimage.zoom(small, (H / cells * 1.0, W / cells * 1.0), order=3)
        acc += big[:H, :W] * amp
    acc -= acc.min()
    return acc / acc.max()


def rounded(box, r):
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).rounded_rectangle(box, r, fill=255)
    return m


def emboss(a, radius=6, light=(-1, -1)):
    """Light/shade from the slope of a blurred alpha: (highlight, shadow) 2-D arrays."""
    b = ndimage.gaussian_filter(a, radius)
    gy, gx = np.gradient(b)
    s = -(gx * light[0] + gy * light[1])
    s = s / (np.abs(s).max() + 1e-6)
    return np.clip(s, 0, 1), np.clip(-s, 0, 1)


# ---------- A: split-flap ----------

def opt_a(tile):
    img = np.full((H, W, 3), hexc("#050506"))
    card = (36, 150, W - 36, 810)
    hinge = (card[1] + card[3]) / 2
    cm = rounded(card, 34)
    # drop shadow
    img = over(img, hexc("#000000"), arr(blur(rounded((card[0], card[1] + 14, card[2], card[3] + 14), 34), 14)) * 0.8)
    upper = vgrad([(0, "#323236"), (hinge / H, "#26262a"), (1, "#26262a")])
    lower = vgrad([(0, "#1b1b1e"), (hinge / H, "#141416"), (0.62, "#1d1d20"), (1, "#202023")])
    img = over(img, np.where(YY[..., None] < hinge, upper, lower), arr(cm))
    # faint top-edge highlight on the card
    rim = np.clip(arr(cm) - arr(rounded((card[0], card[1] + 4, card[2], card[3]), 34)), 0, 1)
    img = add(img, hexc("#ffffff"), rim * 0.12)

    if is_label(tile):
        c = (W / 2, hinge - 40)
        g = glyph(tile, "sans_b", W * 0.72, H * 0.50, c)
    else:
        c = (W / 2, hinge)
        g = glyph(tile, "sans_b", W * 0.70, H * 0.58, c)
    ga = arr(g)
    col = np.where(YY[..., None] < hinge, hexc("#f1efe8"), hexc("#d9d6cd"))
    img = over(img, col, ga)
    # shadow cast by the upper flap onto the lower half, just under the hinge
    shade = np.clip(1 - (YY - hinge) / 70, 0, 1) * (YY > hinge)
    img = img * (1 - 0.35 * shade[..., None] * arr(cm))

    # hinge gap and pins
    hm = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(hm)
    d.rectangle((0, hinge - 5, W, hinge + 5), fill=255)
    img = over(img, hexc("#030303"), arr(hm) * arr(cm))
    pins = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(pins)
    for x0 in (card[0] - 8, card[2] - 20):
        d.rounded_rectangle((x0, hinge - 22, x0 + 28, hinge + 22), 6, fill=255)
    img = over(img, box_ramp(pins, [(0, "#6a6a70"), (0.5, "#b9b9c0"), (1, "#4a4a50")]), arr(pins))
    return to_image(noise(img, 0.012, seed=tile_seed(tile)))


# ---------- B: marble and gold ----------

GOLD = [(0, "#fff6cf"), (0.18, "#f2d27a"), (0.42, "#b98523"), (0.5, "#8c5c12"),
        (0.58, "#d9a640"), (0.8, "#f7e08f"), (1, "#a4701c")]


def marble(seed):
    n = fbm(seed, ((2, 1.0), (4, 0.5), (8, 0.25), (16, 0.08)))
    n2 = fbm(seed + 50, ((2, 1.0), (5, 0.5), (10, 0.2)))
    v = np.sin((XX * 0.8 + YY * 0.55) / 110 + n * 5.0)
    veins = np.exp(-(v ** 2) / 0.006)                  # thin dark veins
    soft = np.exp(-(v ** 2) / 0.08) * 0.5              # wider grey haze around them
    v2 = np.sin((XX * -0.5 + YY * 0.9) / 140 + n2 * 4.0)
    fine = np.exp(-(v2 ** 2) / 0.0025) * 0.3           # hairline cross veins
    img = np.full((H, W, 3), hexc("#f5f3ee"))
    img = img - (n2[..., None] - 0.5) * 0.06           # cloudy body
    img = over(img, hexc("#b9b7b4"), (soft * 0.5)[..., None])
    img = over(img, hexc("#6f6e70"), (veins * 0.75)[..., None])
    img = over(img, hexc("#9a9896"), fine[..., None])
    return img


def opt_b(tile):
    img = marble(700 + tile_seed(tile))
    # thin gold frame
    fr = np.clip(arr(rounded((26, 26, W - 26, H - 26), 18)) - arr(rounded((34, 34, W - 34, H - 34), 12)), 0, 1)
    img = over(img, ramp(YY / H, GOLD)[..., ::1], fr)

    c = (W / 2, H * 0.48)
    if is_label(tile):                                 # sturdier serif, darker gold: hairlines vanish when small
        g = glyph(tile, "serif_b", W * 0.80, H * 0.46, c)
    else:
        g = glyph(tile, DIDONE_B, W * 0.74, H * 0.56, c)
    a = arr(g)[..., 0]
    k = fx(tile)
    # soft drop shadow
    sh = ndimage.shift(ndimage.gaussian_filter(a, 10 * k), (14 * k, 10 * k), order=1)
    img = over(img, hexc("#3a3428"), (sh * 0.45)[..., None])
    gold = box_ramp(g, GOLD) * (0.7 if is_label(tile) else 1.0)
    img = over(img, gold, a[..., None])
    hi, lo = emboss(a, 5 * k)
    img = add(img, hexc("#fff8e0"), (hi * a * 0.9)[..., None])
    img = over(img, hexc("#4a2e05"), (lo * a * 0.55)[..., None])
    return to_image(noise(img, 0.01, seed=tile_seed(tile)))


# ---------- C: sumi ink ----------

def warp(a, seed, amp, scale_octaves=((10, 1.0), (24, 0.5), (60, 0.25))):
    dx = (fbm(seed, scale_octaves) - 0.5) * 2 * amp
    dy = (fbm(seed + 1, scale_octaves) - 0.5) * 2 * amp
    return ndimage.map_coordinates(a, [YY + dy, XX + dx], order=1, mode="constant")


def enso(seed):
    """Brushed circle wash, open at the top right."""
    rng = random.Random(seed)
    cx, cy, R = W / 2, H * 0.47, 228
    ang = (np.degrees(np.arctan2(YY - cy, XX - cx)) + 360 - 300) % 360   # 0 at the brush start
    t = ang / 330
    r = np.hypot(XX - cx, YY - cy)
    width = 30 * np.clip(1.1 - t ** 1.5, 0.15, 1) * (0.85 + 0.15 * np.sin(t * 9 + rng.random()))
    ring = np.clip(1 - np.abs(r - R - 6 * np.sin(t * 3)) / width, 0, 1) * (t <= 1)
    streak = ndimage.gaussian_filter(np.random.default_rng(seed).random((H, W)), (0.5, 6))
    return np.clip(ring * 1.6, 0, 1) * (0.55 + 0.9 * streak)


def opt_c(tile):
    seed = 300 + tile_seed(tile)
    # washi paper: warm cream, fibres, soft vignette
    img = np.full((H, W, 3), hexc("#f2ead8"))
    fib = ndimage.gaussian_filter(np.random.default_rng(1).random((H, W)), (0.6, 9))
    img = img - ((fib - fib.mean()) * 0.5)[..., None]
    vig = np.hypot((XX - W / 2) / W, (YY - H / 2) / H)
    img = img - (vig ** 2 * 0.18)[..., None] * hexc("#6b4a20")

    k = fx(tile)
    img = over(img, hexc("#45403a"), (np.clip(enso(seed), 0, 1) * 0.28)[..., None])

    c = (W / 2, H * 0.47)
    g = glyph(tile, SERIF_CJK_B, W * 0.72, H * (0.44 if is_label(tile) else 0.52), c)
    a = arr(g)[..., 0]
    a = ndimage.gaussian_filter(a, 1.5)
    a = warp(a, seed, 7 * k)
    # dry-brush: streaks along the stroke direction that thin out the ink near edges
    streak = ndimage.gaussian_filter(np.random.default_rng(seed).random((H, W)), (1.2, 14 if not is_label(tile) else 6))
    streak = (streak - streak.min()) / (streak.max() - streak.min())
    edge = np.clip(1 - ndimage.gaussian_filter(a, 6 * k), 0, 1)
    a = np.clip(a - np.clip(streak - 0.55, 0, 1) * 4 * (0.25 + edge), 0, 1)
    a = np.clip((a - 0.4) * 3 + 0.4, 0, 1)
    bleed = ndimage.gaussian_filter(a, 5 * k) * 0.35
    img = over(img, hexc("#3c362e"), bleed[..., None])
    tone = 0.9 + 0.1 * fbm(seed + 9, ((6, 1.0), (14, 0.5)))
    img = over(img, hexc("#14110d") * tone[..., None] + (1 - tone[..., None]) * 0.3, a[..., None])

    # red hanko seal with the kanji numeral carved out
    s = 120
    x0, y0 = W - 60 - s, H - 70 - s
    seal = np.zeros((H, W), np.float32)
    seal[y0:y0 + s, x0:x0 + s] = 1
    seal = warp(seal, seed + 20, 3)
    kan = arr(text_mask(KANJI[tile], font(SERIF_CJK_B, 92), (x0 + s / 2, y0 + s / 2)))[..., 0]
    speck = np.random.default_rng(seed + 3).random((H, W)) < 0.06
    seal = np.clip(seal - kan - speck * 0.7, 0, 1)
    img = over(img, hexc("#b8281e"), (seal * 0.92)[..., None])
    return to_image(noise(img, 0.012, seed=tile_seed(tile)))


# ---------- D: aurora ----------

def aurora():
    """Curtain of light: alpha (H, W) and colour (H, W, 3); the same on every tube."""
    base = 430 + 70 * np.sin(XX / 120 + 0.8) + 30 * np.sin(XX / 47 + 2.1)   # lower edge of the curtain
    above = base - YY
    body = np.where(above > 0, np.exp(-above / 210), np.exp(above / 45))
    rays = ndimage.gaussian_filter1d(np.random.default_rng(42).random(W), 3)
    rays = (rays - rays.min()) / (rays.max() - rays.min())
    rays = 0.35 + 0.9 * rays[None, :] ** 1.5
    a = np.clip(body * rays, 0, 1)
    h = np.clip(above / 360, 0, 1)
    col = ramp(h, [(0, "#b6ffd9"), (0.12, "#36f59a"), (0.5, "#19c6a8"), (0.8, "#5a4bd6"), (1, "#b13ad1")])
    return a, col


def trees(seed):
    rng = random.Random(seed)
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    d.rectangle((0, H - 70, W, H), fill=255)
    x = -30
    while x < W + 30:
        h = rng.uniform(90, 210)
        w = h * 0.42
        base = H - 60 + rng.uniform(-8, 8)
        for i in range(5):                                  # stacked tiers
            ty = base - h * (i / 5)
            tw = w * (1 - i / 6)
            d.polygon([(x - tw / 2, ty), (x + tw / 2, ty), (x, ty - h * 0.38)], fill=255)
        x += rng.uniform(36, 70)
    return m


def opt_d(tile):
    img = vgrad([(0, "#01030a"), (0.5, "#03101c"), (0.85, "#062233"), (1, "#03131c")])
    rng = random.Random(9)
    st = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(st)
    for _ in range(110):
        x, y, r = rng.uniform(0, W), rng.uniform(0, H * 0.8), rng.choice([2, 2, 3, 3, 4])
        d.ellipse((x - r, y - r, x + r, y + r), fill=rng.randint(100, 255))
    img = add(img, hexc("#e8f0ff"), arr(st) + arr(blur(st, 5)) * 0.5)
    a, col = aurora()
    img = add(img, col, (ndimage.gaussian_filter(a, 18) * 0.6)[..., None])
    img = add(img, col, (a * 0.75)[..., None])

    c = (W / 2, H * 0.46)
    g = glyph(tile, "fira_b", W * 0.72, H * (0.46 if is_label(tile) else 0.54), c)
    k = fx(tile)
    ga = arr(g)
    img = img * (1 - 0.55 * arr(blur(g, 26 * k)))                   # dark halo so the digit separates
    img = add(img, hexc("#3dffb0"), arr(blur(g, 30 * k)) * 0.55)
    img = over(img, box_ramp(g, [(0, "#ffffff"), (0.6, "#e8fff4"), (1, "#a8f5d6")]), ga)

    tm = trees(77)
    img = add(img, hexc("#2fd9a0"), arr(blur(tm, 10)) * 0.12)       # faint rim light on the treeline
    img = over(img, hexc("#010307"), arr(tm))
    return to_image(noise(img, 0.015, seed=tile_seed(tile)))


OPTIONS = {
    "A-split-flap": opt_a,
    "B-marble-gold": opt_b,
    "C-sumi-ink": opt_c,
    "D-aurora": opt_d,
}
