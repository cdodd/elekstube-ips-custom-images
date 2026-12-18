"""Vaporwave theme: four options. Worked example of a clockkit theme.

Render: python3 tools/clockkit.py render tools/themes/vaporwave.py [OPTION ...]
Saved sets: C -> sets/vaporwave-window/, D -> sets/vaporwave-glitch/
"""
import random

import numpy as np
from PIL import Image, ImageDraw

from clockkit import (H, KANJI, W, add, arr, blur, box_ramp, font, fx, glyph, grid_mask, hexc, is_label,
                      noise, over, ramp, scanlines, text_mask, tile_seed, to_array, to_image, vgrad)


# ---------- A: sunset grid + chrome digits ----------

def opt_a(tile):
    horizon = int(H * 0.66)
    img = vgrad([(0, "#0b0020"), (0.30, "#3b0a63"), (0.52, "#a0146e"), (0.66, "#ff7a3d"), (0.661, "#14002b"), (1, "#05000f")])

    # striped sun
    R, cx, cy = 205, W / 2, horizon - 120
    yy, xx = np.mgrid[0:H, 0:W]
    inside = ((xx - cx) ** 2 + (yy - cy) ** 2) <= R * R
    rel = (yy - (cy - R * 0.15)) / (R * 1.2)
    gap = np.clip(rel, 0, 1) * 26
    cut = (rel > 0) & (((yy - (cy - R * 0.15)) % 44) < gap)
    sun = inside & ~cut & (yy < horizon)
    sun_col = ramp((yy - (cy - R)) / (2 * R), [(0, "#fff36b"), (0.45, "#ff9a3c"), (1, "#ff2e88")])
    sun_a = np.asarray(blur(Image.fromarray((sun * 255).astype(np.uint8)), 1.5), np.float32)[..., None] / 255
    img = over(img, sun_col, sun_a)
    img = add(img, hexc("#ff4fa3"), arr(blur(Image.fromarray((inside * 255).astype(np.uint8)), 40)) * 0.35 * (yy[..., None] < horizon))

    # grid
    g = grid_mask(horizon, spread=170)
    img = add(img, hexc("#ff2bd6"), arr(blur(g, 10)) * 0.9)
    img = add(img, hexc("#ffb3f0"), arr(g))

    # chrome glyph
    c = (W / 2, H * 0.42)
    gm = lambda center=c, stroke=0: glyph(tile, "sans_bi", W * 0.86, H * 0.52, center, stroke)  # noqa: E731
    fill = gm()
    outline = gm(stroke=round(12 * fx(tile)))
    img = add(img, hexc("#ff2bd6"), arr(blur(outline, 26)) * 0.9)
    img = over(img, hexc("#12002a"), arr(outline))
    chrome = box_ramp(fill, [(0, "#ffffff"), (0.25, "#a8ecff"), (0.49, "#2a7fd4"), (0.5, "#1a0838"),
                             (0.56, "#7a1fa2"), (0.8, "#ff5cb8"), (1, "#ffe1f3")])
    img = over(img, chrome, arr(fill))
    # top highlight edge
    hi = np.clip(arr(fill) - arr(gm((c[0] + 3, c[1] + 5))), 0, 1)
    img = add(img, np.ones(3), hi * 0.8)
    return to_image(img)


# ---------- B: neon noir ----------

def opt_b(tile):
    img = np.zeros((H, W, 3))
    horizon = int(H * 0.78)
    img = add(img, hexc("#2a0845"), arr(Image.fromarray(np.uint8(np.clip((np.arange(H) - H * 0.55) / (H * 0.45), 0, 1)[:, None].repeat(W, 1) * 255))))
    g = grid_mask(horizon, n_h=6, spread=200, width=3)
    img = add(img, hexc("#7b2ff7"), arr(blur(g, 6)) * 0.6)
    img = add(img, hexc("#b388ff"), arr(g) * 0.5)

    c = (W / 2, H * 0.43)
    gm = lambda stroke=0: glyph(tile, "fira_b", W * 0.72, H * 0.50, c, stroke)  # noqa: E731
    k = fx(tile)
    fill = gm()
    outer = gm(round(16 * k))
    tube = np.clip(arr(outer) - arr(fill), 0, 1)
    tube_img = Image.fromarray(np.uint8(tube[..., 0] * 255))
    core = np.clip(arr(gm(round(11 * k))) - arr(gm(round(5 * k))), 0, 1)

    # cyan ghost (chromatic offset)
    sh = np.roll(tube, round(-10 * k), axis=1)
    img = add(img, hexc("#00e5ff"), arr(blur(Image.fromarray(np.uint8(sh[..., 0] * 255)), 14)) * 0.7)
    img = add(img, hexc("#00e5ff"), sh * 0.45)
    # pink tube with glow
    img = add(img, hexc("#ff1f8f"), arr(blur(tube_img, 45)) * 1.0)
    img = add(img, hexc("#ff1f8f"), arr(blur(tube_img, 14)) * 1.2)
    img = over(img, hexc("#ff3ea5"), tube)
    img = over(img, hexc("#ffe0f0"), core)

    # kanji numeral, top right
    k = text_mask(KANJI[tile], font("cjk_b", 96), (W - 80, 90))
    img = add(img, hexc("#00e5ff"), arr(blur(k, 10)) * 0.8)
    img = over(img, hexc("#bff8ff"), arr(k))
    img = scanlines(img, 0.22)
    return to_image(img)


# ---------- C: aesthetic window (pastel 90s desktop) ----------

def bevel(dr, box, raised=True, t=6):
    x0, y0, x1, y1 = box
    lt, rb = ("#ffffff", "#5a5a7a") if raised else ("#5a5a7a", "#ffffff")
    dr.rectangle(box, fill="#d4cfe6")
    dr.rectangle((x0, y0, x1, y0 + t), fill=lt)
    dr.rectangle((x0, y0, x0 + t, y1), fill=lt)
    dr.rectangle((x0, y1 - t, x1, y1), fill=rb)
    dr.rectangle((x1 - t, y0, x1, y1), fill=rb)


def opt_c(tile):
    img = vgrad([(0, "#ff9ad5"), (0.5, "#c49bff"), (1, "#74e8f8")])
    # checker floor at the bottom
    horizon = int(H * 0.86)
    yy, xx = np.mgrid[0:H, 0:W]
    depth = np.maximum(yy - horizon, 1)
    u = (xx - W / 2) / depth * 40
    v = 4000 / depth
    chk = ((np.floor(u / 20) + np.floor(v / 20)) % 2 == 0) & (yy > horizon)
    img = over(img, hexc("#ffffff"), chk[..., None] * 0.55)

    pil = to_image(img)
    win = (28, 150, W - 28, 790)
    # window shadow
    sh = Image.new("L", (W, H), 0)
    ImageDraw.Draw(sh).rectangle((win[0] + 18, win[1] + 18, win[2] + 18, win[3] + 18), fill=255)
    pil = to_image(over(to_array(pil), hexc("#5b2a86"), arr(sh) * 0.45))
    dr = ImageDraw.Draw(pil)
    bevel(dr, win)
    # title bar
    tb = (win[0] + 12, win[1] + 12, win[2] - 12, win[1] + 72)
    xs = np.linspace(0, 1, W)[None, :].repeat(H, 0)
    tcol = ramp(xs, [(0, "#ff71ce"), (1, "#01cdfe")])
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).rectangle(tb, fill=255)
    pil = to_image(over(to_array(pil), tcol, arr(m)))
    dr = ImageDraw.Draw(pil)
    dr.text((tb[0] + 14, tb[1] + 10), f"{tile}.exe", font=font("dejavu_b", 36), fill="#ffffff")
    # buttons
    bw = 44
    for i, sym in enumerate(["×", "□", "_"]):
        bx1 = tb[2] - 8 - i * (bw + 6)
        bx0 = bx1 - bw
        bevel(dr, (bx0, tb[1] + 8, bx1, tb[3] - 8), t=4)
        sf = font("dejavu_b", 30)
        l, t, r, b = dr.textbbox((0, 0), sym, font=sf)
        dr.text(((bx0 + bx1) / 2 - (l + r) / 2, (tb[1] + tb[3]) / 2 - (t + b) / 2), sym, font=sf, fill="#2b1a4a")
    # content area (sunken)
    ca = (win[0] + 22, tb[3] + 14, win[2] - 22, win[3] - 22)
    bevel(dr, ca, raised=False, t=5)
    img = to_array(pil)
    cm = Image.new("L", (W, H), 0)
    ImageDraw.Draw(cm).rectangle((ca[0] + 6, ca[1] + 6, ca[2] - 6, ca[3] - 6), fill=255)
    img = over(img, vgrad([(0, "#2d1b69"), (1, "#0d0221")]), arr(cm))

    # glyph with hard offset shadow
    mw, mh = (ca[2] - ca[0]) * 0.86, (ca[3] - ca[1]) * 0.80
    c = ((ca[0] + ca[2]) / 2, (ca[1] + ca[3]) / 2 + 4)
    o = 16 * fx(tile)
    shm = glyph(tile, "serif_bi", mw, mh, (c[0] + o, c[1] + o))
    img = over(img, hexc("#01cdfe"), arr(shm) * arr(cm))
    fill = glyph(tile, "serif_bi", mw, mh, c)
    img = over(img, box_ramp(fill, [(0, "#fff0fb"), (0.5, "#ff9ad5"), (1, "#ff3fa4")]), arr(fill))

    # text: katakana header + kanji under the window
    hdr = text_mask("ヴェイパーウェイヴ", font("cjk_b", 46), (W / 2, 84))
    img = over(img, hexc("#5b2a86"), arr(text_mask("ヴェイパーウェイヴ", font("cjk_b", 46), (W / 2 + 4, 88))) * 0.6)
    img = over(img, hexc("#ffffff"), arr(hdr))
    k = text_mask(KANJI[tile], font("cjk_b", 90), (W / 2, 862))
    img = over(img, hexc("#ff71ce"), arr(text_mask(KANJI[tile], font("cjk_b", 90), (W / 2 + 6, 868))))
    img = over(img, hexc("#ffffff"), arr(k))
    return to_image(img)


# ---------- D: glitch (RGB split, no tape overlay) ----------

def opt_d(tile):
    rng = random.Random(1000 + tile_seed(tile))
    img = vgrad([(0, "#05010f"), (0.35, "#3a0ca3"), (0.7, "#b5179e"), (1, "#f72585")])
    fill = arr(glyph(tile, "narrow_b", W * 0.8, H * 0.6, (W / 2, H * 0.5)))
    k = fx(tile)
    sh = round(12 * k)
    img = add(img, hexc("#ff004c"), np.roll(fill, -sh, axis=1) * 0.9)
    img = add(img, hexc("#00f0ff"), np.roll(fill, sh, axis=1) * 0.9)
    img = over(img, hexc("#fbf8ff"), fill)

    # glitch slices
    if is_label(tile):
        # small words: thin slices with small shifts so the letters stay readable
        for _ in range(5):
            y0 = rng.randint(int(H * 0.25), int(H * 0.75))
            hgt = rng.randint(4, 10)
            dx = rng.choice([-1, 1]) * rng.randint(6, 14)
            img[y0:y0 + hgt] = np.roll(img[y0:y0 + hgt], dx, axis=1)
    else:
        for _ in range(4):
            y0 = rng.randint(int(H * 0.2), int(H * 0.8))
            hgt = round(rng.randint(10, 40) * k)
            dx = round(rng.choice([-1, 1]) * rng.randint(16, 48) * k)
            img[y0:y0 + hgt] = np.roll(img[y0:y0 + hgt], dx, axis=1)
    img = scanlines(img, 0.2)
    return to_image(noise(img, 0.035, seed=tile_seed(tile)))


OPTIONS = {
    "A-sunset-chrome": opt_a,
    "B-neon-noir": opt_b,
    "C-aesthetic-window": opt_c,
    "D-vhs-glitch": opt_d,
}
