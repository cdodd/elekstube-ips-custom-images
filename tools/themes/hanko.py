"""Hanko theme: Japanese square-seal digits on the washi paper of sets/sumi-ink.

Render: python3 tools/clockkit.py render tools/themes/hanko.py [OPTION ...]
Saved sets: E -> sets/hanko-tall-seal/
Shares its paper, warp and noise helpers with sampler.py (option C, sets/sumi-ink).

A  hakubun      big vermilion square seal with the digit carved out, brush-ink kanji below
B  shubun       raised red digit inside a red square border, brush-ink kanji above
C  seal-script  digit stretched to fill the square like seal script, carved frame, small round kanji seal
D  tall-seal    tall rectangular seal with the kanji and digit both carved out (biggest digits), even ink
E  tall-seal-black  D on pure black: paper shows only through the carving and specks, not around the seal
"""
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clockkit import (H, KANJI, W, arr, font, fx, glyph, hexc, is_label, noise, over,  # noqa: E402
                      text_mask, tile_seed, to_image)
from sampler import SERIF_CJK_B, XX, YY, fbm, rounded, warp  # noqa: E402

VERMILION = "#c4301e"


# ---------- shared helpers ----------

def paper():
    """The sumi-ink washi paper: warm cream, horizontal fibres, soft vignette."""
    img = np.full((H, W, 3), hexc("#f2ead8"))
    fib = ndimage.gaussian_filter(np.random.default_rng(1).random((H, W)), (0.6, 9))
    img = img - ((fib - fib.mean()) * 0.5)[..., None]
    vig = np.hypot((XX - W / 2) / W, (YY - H / 2) / H)
    return img - (vig ** 2 * 0.18)[..., None] * hexc("#6b4a20")


def brush_ink(img, a, seed, k, streak_len=14):
    """Paint alpha `a` as dry-brush sumi ink (the sumi-ink digit treatment)."""
    a = warp(ndimage.gaussian_filter(a, 1.5), seed, 7 * k)
    streak = ndimage.gaussian_filter(np.random.default_rng(seed).random((H, W)), (1.2, streak_len))
    streak = (streak - streak.min()) / (streak.max() - streak.min())
    edge = np.clip(1 - ndimage.gaussian_filter(a, 6 * k), 0, 1)
    a = np.clip(a - np.clip(streak - 0.55, 0, 1) * 4 * (0.25 + edge), 0, 1)
    a = np.clip((a - 0.4) * 3 + 0.4, 0, 1)
    img = over(img, hexc("#3c362e"), (ndimage.gaussian_filter(a, 5 * k) * 0.35)[..., None])
    tone = 0.9 + 0.1 * fbm(seed + 9, ((6, 1.0), (14, 0.5)))
    return over(img, hexc("#14110d") * tone[..., None] + (1 - tone[..., None]) * 0.3, a[..., None])


def kanji_ink(img, tile, center, size, seed):
    a = arr(text_mask(KANJI[tile], font(SERIF_CJK_B, size), center))[..., 0]
    return brush_ink(img, a, seed, 0.6, streak_len=8)


def rect(box, r=0):
    return arr(rounded(box, r))[..., 0]


def rotate(a, deg, center):
    im = Image.fromarray(np.uint8(np.clip(a, 0, 1) * 255))
    return np.asarray(im.rotate(deg, Image.BICUBIC, center=center), np.float32) / 255


def rough_edges(a, seed, k=1.0):
    return warp(ndimage.gaussian_filter(a, 1.0), seed, 3.5 * k, ((14, 1.0), (36, 0.5), (90, 0.25)))


def impression(a, seed, k=1.0, flat=False):
    """Turn a clean seal alpha into a hand-pressed stamp: rough edges, uneven ink, specks.
    flat=True keeps the edges and specks but drops the cloudy uneven pressure."""
    a = rough_edges(a, seed, k)
    if flat:
        cov = 1.0
    else:
        p = fbm(seed + 5, ((5, 1.0), (14, 0.6), (40, 0.4)))
        cov = np.clip(0.9 + (p - 0.5) * 0.6, 0.72, 1.0)        # uneven pressure
    grain = ndimage.gaussian_filter(np.random.default_rng(seed + 6).random((H, W)), 1.3)
    voids = np.clip((grain - np.quantile(grain, 0.97)) * 40, 0, 1)
    rim = np.clip(a - ndimage.gaussian_filter(a, 4), 0, 1)     # ink pools at the edges
    return np.clip(a * cov * (1 - voids * 0.85) + rim * 0.5, 0, 1)


def stamp(img, a, seed, k=1.0, col=VERMILION, flat=False):
    a = impression(a, seed, k, flat)
    if flat:                                                   # solid, even ink
        return over(img, hexc(col), (a * 0.97)[..., None])
    tint = 0.92 + 0.08 * fbm(seed + 8, ((4, 1.0), (10, 0.5)))
    return over(img, hexc(col) * tint[..., None], (a * 0.93)[..., None])


def tilt(tile, seed, amount=2.0):
    """Small hand-stamped rotation, different on each tube."""
    return random.Random(seed * 31 + tile_seed(tile)).uniform(-amount, amount)


def stretched(tile, fontname, box, stroke=0, max_stretch=1.6):
    """Digit scaled to fill `box` vertically and widened toward its width, like seal script."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    big = Image.new("L", (1600, 1600), 0)
    ImageDraw.Draw(big).text((200, 100), tile, font=font(fontname, 1000), fill=255, stroke_width=stroke,
                             stroke_fill=255)
    big = big.crop(big.getbbox())
    nw, nh = big.size
    tw = int(min(bw, nw * bh / nh * max_stretch))
    out = Image.new("L", (W, H), 0)
    out.paste(big.resize((tw, int(bh)), Image.LANCZOS), (int(x0 + (bw - tw) / 2), int(y0)))
    return arr(out)[..., 0]


# ---------- A: hakubun (carved-out digit) ----------

def opt_a(tile):
    seed = 400 + tile_seed(tile)
    k = fx(tile)
    img = paper()
    s, c = 460, (W / 2, 400)
    box = (c[0] - s / 2, c[1] - s / 2, c[0] + s / 2, c[1] + s / 2)
    g = arr(glyph(tile, SERIF_CJK_B, s * (0.9 if is_label(tile) else 0.74), s * (0.62 if is_label(tile) else 0.80), c))[..., 0]
    seal = np.clip(rect(box, 14) - g, 0, 1)
    img = stamp(img, rotate(seal, tilt(tile, 1), c), seed, k)
    img = kanji_ink(img, tile, (W / 2, 790), 150, seed + 50)
    return to_image(noise(img, 0.012, seed=tile_seed(tile)))


# ---------- B: shubun (raised digit in a border) ----------

def opt_b(tile):
    seed = 500 + tile_seed(tile)
    k = fx(tile)
    img = paper()
    img = kanji_ink(img, tile, (W / 2, 165), 140, seed + 50)
    s, c = 450, (W / 2, 565)
    box = (c[0] - s / 2, c[1] - s / 2, c[0] + s / 2, c[1] + s / 2)
    t = 26
    border = np.clip(rect(box, 22) - rect((box[0] + t, box[1] + t, box[2] - t, box[3] - t), 10), 0, 1)
    inner = s - 2 * t
    g = arr(glyph(tile, SERIF_CJK_B, inner * (0.92 if is_label(tile) else 0.76), inner * (0.62 if is_label(tile) else 0.80), c,
                  stroke=round(5 * k)))[..., 0]
    seal = np.maximum(border, g)
    img = stamp(img, rotate(seal, tilt(tile, 2), c), seed, k)
    return to_image(noise(img, 0.012, seed=tile_seed(tile)))


# ---------- C: seal script (stretched digit, carved frame) ----------

def opt_c(tile):
    seed = 600 + tile_seed(tile)
    k = fx(tile)
    img = paper()
    s, c = 470, (W / 2, 420)
    box = (c[0] - s / 2, c[1] - s / 2, c[0] + s / 2, c[1] + s / 2)
    m = 30                                              # carved frame line inset
    frame = np.clip(rect((box[0] + m, box[1] + m, box[2] - m, box[3] - m))
                    - rect((box[0] + m + 12, box[1] + m + 12, box[2] - m - 12, box[3] - m - 12)), 0, 1)
    ib = (box[0] + m + 40, box[1] + m + 40, box[2] - m - 40, box[3] - m - 40)
    if is_label(tile):
        g = arr(glyph(tile, "narrow_b", (ib[2] - ib[0]) * 1.0, (ib[3] - ib[1]) * 0.9, c))[..., 0]
    else:
        g = stretched(tile, "narrow_b", ib, stroke=10)
    seal = np.clip(rect(box, 6) - frame - g, 0, 1)
    img = stamp(img, rotate(seal, tilt(tile, 3), c), seed, k)

    # small round seal with the kanji, raised (shubun), lower right
    rc, r = (W - 135, 825), 70
    ring = ((np.hypot(XX - rc[0], YY - rc[1]) < r) & (np.hypot(XX - rc[0], YY - rc[1]) > r - 9)).astype(np.float32)
    kan = arr(text_mask(KANJI[tile], font(SERIF_CJK_B, 84), rc, stroke=2))[..., 0]
    img = stamp(img, np.maximum(ring, kan), seed + 70, 0.6)
    return to_image(noise(img, 0.012, seed=tile_seed(tile)))


# ---------- D: tall seal (kanji over digit, both carved) ----------

def tall_seal(tile, black=False):
    seed = 700 + tile_seed(tile)
    k = fx(tile)
    img = paper()
    sw, sh, c = 350, 760, (W / 2, H / 2)
    box = (c[0] - sw / 2, c[1] - sh / 2, c[0] + sw / 2, c[1] + sh / 2)
    kan = arr(text_mask(KANJI[tile], font(SERIF_CJK_B, 150), (c[0], box[1] + 125)))[..., 0]
    dc = (c[0], box[1] + 250 + (sh - 250) / 2 - 10)
    g = arr(glyph(tile, SERIF_CJK_B, sw * (0.92 if is_label(tile) else 0.76), (sh - 290) * (0.62 if is_label(tile) else 0.94), dc))[..., 0]
    seal = np.clip(rect(box, 26) - kan - g, 0, 1)
    deg = tilt(tile, 4, 1.2)
    if black:                                           # keep the paper only inside the seal's own outline
        outline = rough_edges(rotate(rect(box, 26), deg, c), seed, k)
        inside = np.clip((ndimage.gaussian_filter(outline, 3) - 0.75) * 4, 0, 1)   # inset, so no cream fringe
        img = img * inside[..., None]
    img = stamp(img, rotate(seal, deg, c), seed, k, flat=True)
    out = noise(img, 0.012, seed=tile_seed(tile))
    if black:                                           # no grain on the black
        out = img + (out - img) * outline[..., None]
    return to_image(out)


def opt_d(tile):
    return tall_seal(tile)


# ---------- E: tall seal on pure black ----------

def opt_e(tile):
    return tall_seal(tile, black=True)


OPTIONS = {
    "A-hakubun": opt_a,
    "B-shubun": opt_b,
    "C-seal-script": opt_c,
    "D-tall-seal": opt_d,
    "E-tall-seal-black": opt_e,
}
