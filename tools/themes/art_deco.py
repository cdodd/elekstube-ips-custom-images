"""Art deco theme: five options. Fonts are OFL Google Fonts in tools/fonts/, which the repo
doesn't ship: download them from Google Fonts (file names below) to render this theme.

Render: python3 tools/clockkit.py render tools/themes/art_deco.py [OPTION ...]
"""
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from clockkit import (H, W, add, arr, blur, box_ramp, fit_font, fx, glyph, hexc, is_label,
                      mask_img, noise, over, ramp, text_mask, tile_seed, to_image, vgrad)

GOTHIC_DEMI = "/usr/share/fonts/opentype/urw-base35/URWGothic-Demi.otf"
GOTHIC_BOOK = "/usr/share/fonts/opentype/urw-base35/URWGothic-Book.otf"
DIDONE_B = "/usr/share/fonts/truetype/noto/NotoSerifDisplay-Bold.ttf"
_FD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")
FEDERANT = os.path.join(_FD, "Federant-Regular.ttf")
CINZEL = os.path.join(_FD, "CinzelDecorative-Black.ttf")
LIMELIGHT = os.path.join(_FD, "Limelight-Regular.ttf")
MONOTON = os.path.join(_FD, "Monoton-Regular.ttf")
POIRET = os.path.join(_FD, "PoiretOne-Regular.ttf")
RIBEYE = os.path.join(_FD, "RibeyeMarrow-Regular.ttf")

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


# ---------- shared helpers ----------

def tall_glyph(tile, fontname, maxw, maxh, center, sx=0.72, stroke=0):
    """Digit squeezed horizontally by sx for tall deco proportions. Labels are not squeezed."""
    if is_label(tile):
        return glyph(tile, fontname, maxw, maxh, center, stroke)
    wide = int(W / sx)
    f = fit_font(fontname, maxw / sx, maxh)
    m = text_mask(tile, f, (center[0] / sx, center[1]), stroke, size=(wide, H))
    return m.resize((W, H), Image.LANCZOS)


def dist_in(mask):
    """Distance (px) from each inside pixel to the glyph edge."""
    return ndimage.distance_transform_edt(arr(mask)[..., 0] > 0.5)


def band(d, lo, hi, soft=1.5):
    """Soft 0..1 band where lo < d < hi."""
    a = np.clip((d - lo) / soft, 0, 1) * np.clip((hi - d) / soft, 0, 1)
    return a[..., None]


def rect_mask(boxes, width=None):
    m = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(m)
    for b in boxes:
        if width:
            dr.rectangle(b, outline=255, width=width)
        else:
            dr.rectangle(b, fill=255)
    return m


def stepped_frame(inset, width, step=26, steps=2):
    """Rectangle outline with stepped (ziggurat) notches in each corner."""
    m = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(m)
    x0, y0, x1, y1 = inset, inset, W - 1 - inset, H - 1 - inset
    s = step * steps
    pts = [(x0 + s, y0)]
    pts += [(x1 - s, y0)]
    for i in range(steps):  # top-right corner steps
        pts += [(x1 - s + i * step, y0 + (i + 1) * step), (x1 - s + (i + 1) * step, y0 + (i + 1) * step)]
    pts[-1] = (x1, y0 + s)
    pts += [(x1, y1 - s)]
    for i in range(steps):
        pts += [(x1 - (i + 1) * step, y1 - s + i * step), (x1 - (i + 1) * step, y1 - s + (i + 1) * step)]
    pts[-1] = (x1 - s, y1)
    pts += [(x0 + s, y1)]
    for i in range(steps):
        pts += [(x0 + s - i * step, y1 - (i + 1) * step), (x0 + s - (i + 1) * step, y1 - (i + 1) * step)]
    pts[-1] = (x0, y1 - s)
    pts += [(x0, y0 + s)]
    for i in range(steps):
        pts += [(x0 + (i + 1) * step, y0 + s - i * step), (x0 + (i + 1) * step, y0 + s - (i + 1) * step)]
    pts[-1] = (x0 + s, y0)
    dr.line(pts, fill=255, width=width, joint="curve")
    return m


def rays(cx, cy, n, duty=0.5, soft=0.004):
    """Alternating sunburst wedges around (cx, cy): 0..1 array."""
    th = np.arctan2(YY - cy, XX - cx)
    ph = (th * n / (2 * np.pi)) % 1.0
    return np.clip(((duty / 2) - np.abs(ph - 0.5)) / soft + 0.5, 0, 1)


GOLD = [(0, "#fff3c4"), (0.3, "#f2c75c"), (0.55, "#b8862b"), (0.75, "#f0cf73"), (1, "#8a5a17")]


# ---------- A: Gatsby black & gold ----------

def opt_a(tile):
    k = fx(tile)
    img = vgrad([(0, "#000000"), (1, "#0a0806")])
    # sunburst fan rising from the bottom edge
    r = rays(W / 2, H + 40, 28, duty=0.5, soft=0.01)
    fade = np.clip((YY - H * 0.25) / (H * 0.75), 0, 1) ** 1.4
    img = add(img, hexc("#c9962e"), (r * fade * 0.16)[..., None])
    # concentric fan arcs at the bottom
    d = np.hypot(XX - W / 2, YY - (H + 40))
    arcs = np.zeros_like(d)
    for rad in (150, 190, 230):
        arcs = np.maximum(arcs, np.clip(1 - np.abs(d - rad) / 3.5, 0, 1))
    img = over(img, hexc("#d4a748"), arcs[..., None] * 0.9)
    # double stepped frame
    img = over(img, hexc("#c9962e"), arr(stepped_frame(14, 6)))
    img = over(img, hexc("#8a6420"), arr(stepped_frame(34, 3, step=22)))

    c = (W / 2, H * 0.43)
    g = lambda stroke=0: tall_glyph(tile, FEDERANT, W * 0.72, H * 0.56, c, sx=0.86, stroke=stroke)  # noqa: E731
    fill = g()
    outer = g(round(14 * k))
    img = add(img, hexc("#b8862b"), arr(blur(fill, 30)) * 0.55)
    img = over(img, hexc("#000000"), arr(outer))
    # thin gold keyline around the digit
    ring = np.clip(arr(outer) - arr(g(round(9 * k))), 0, 1)
    img = over(img, hexc("#d9ad52"), ring)
    img = over(img, box_ramp(fill, GOLD), arr(fill))
    # inline: dark line running down the middle of each stroke
    dd = dist_in(fill)
    img = over(img, hexc("#1a1206"), band(dd, 11 * k, 16 * k) * 0.9)
    return to_image(img)


# ---------- B: emerald skyscraper, ivory Didone ----------

def opt_b(tile):
    k = fx(tile)
    img = vgrad([(0, "#010d0b"), (0.5, "#06332b"), (1, "#021612")])
    cx, cy = W / 2, H * 0.58
    # skyscraper crown: concentric arches with triangular sunburst windows
    d = np.hypot(XX - cx, YY - cy)
    above = (YY < cy)[..., None]
    crown = np.zeros_like(d)
    for i, rad in enumerate((420, 340, 260)):
        crown = np.maximum(crown, np.clip(1 - np.abs(d - rad) / 4, 0, 1))
        win = (d > rad - 70) & (d < rad - 14)
        r = rays(cx, cy, 16 + i * 8, duty=0.28, soft=0.02)
        crown = np.maximum(crown, (win * r * (1 - (d - (rad - 70)) / 56)) * 0.55)
    img = add(img, hexc("#e6c27a"), crown[..., None] * above * 0.55)
    # vertical spire lines below the arch
    for x in (cx - 220, cx - 190, cx + 190, cx + 220):
        img = over(img, hexc("#b9954f"), arr(rect_mask([(x - 2, cy, x + 2, H)])) * 0.6)
    # stepped base
    base = [(cx - 150 - i * 50, H - 70 + i * 0 - (2 - i) * 34, cx + 150 + i * 50, H) for i in range(3)]
    img = over(img, hexc("#0b4a3d"), arr(rect_mask(base)))
    img = over(img, hexc("#d4b06a"), arr(rect_mask(base, width=4)))

    c = (W / 2, H * 0.47)
    gw, gh = W * 0.74, H * 0.48
    fill = glyph(tile, CINZEL, gw, gh, c)
    img = over(img, hexc("#000000"), arr(blur(glyph(tile, CINZEL, gw, gh,
                                                       (c[0] + 10 * k, c[1] + 14 * k)), 10)) * 0.8)
    edge = glyph(tile, CINZEL, gw, gh, c, stroke=round(7 * k))
    img = over(img, box_ramp(edge, GOLD), arr(edge))
    img = over(img, box_ramp(fill, [(0, "#fffaf0"), (0.6, "#f3e6c8"), (1, "#d9c49a")]), arr(fill))
    return to_image(img)


# ---------- C: cream travel poster ----------

def opt_c(tile):
    k = fx(tile)
    img = vgrad([(0, "#f3e8cc"), (1, "#e6d6ae")])
    cx, cy = W / 2, H * 0.43
    # red sun with horizontal cut stripes in its lower half
    d = np.hypot(XX - cx, YY - cy)
    sun = np.clip(230 - d, 0, 1)
    cut = (YY > cy + 40) & (((YY - cy) % 46) < np.clip((YY - cy) / 9, 0, 22))
    img = over(img, hexc("#c8312a"), (sun * ~cut)[..., None])
    # black bands at the bottom, stepped
    for i, (y, hgt) in enumerate(((H - 200, 20), (H - 160, 34), (H - 108, 108))):
        img = over(img, hexc("#141414"), arr(rect_mask([(0, y, W, y + hgt)])))
    # thin border
    img = over(img, hexc("#141414"), arr(rect_mask([(18, 18, W - 19, H - 19)], width=5)))
    # gold chevrons in the bottom band
    for i in range(5):
        x = 54 + i * 108
        pts = [(x - 30, H - 70), (x, H - 40), (x + 30, H - 70)]
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).line(pts, fill=255, width=8)
        img = over(img, hexc("#d9a640"), arr(m))

    c = (W / 2, H * 0.43)
    fill = tall_glyph(tile, LIMELIGHT, W * 0.78, H * 0.56, c, sx=0.84)
    sh = tall_glyph(tile, LIMELIGHT, W * 0.78, H * 0.56, (c[0] + 14 * k, c[1] + 14 * k), sx=0.84)
    if is_label(tile):  # cream lettering with a black keyline reads better on the red sun
        edge = tall_glyph(tile, LIMELIGHT, W * 0.78, H * 0.56, c, stroke=7)
        img = over(img, hexc("#141414"), arr(edge))
        img = over(img, hexc("#f3e8cc"), arr(fill))
        return to_image(noise(img, 0.02, seed=tile_seed(tile)))
    img = over(img, hexc("#d9a640"), arr(sh))
    img = over(img, hexc("#141414"), arr(fill))
    # tri-line: two cream lines inside each stroke
    dd = dist_in(fill)
    img = over(img, hexc("#f3e8cc"), (band(dd, 9 * k, 14 * k) + band(dd, 20 * k, 25 * k)).clip(0, 1))
    return to_image(noise(img, 0.02, seed=tile_seed(tile)))


# ---------- D: Miami Beach neon ----------

def opt_d(tile):
    k = fx(tile)
    img = vgrad([(0, "#03040e"), (0.7, "#0a1030"), (1, "#141a44")])
    # porthole: aqua rising-sun semicircle at the bottom with rays
    cx, cy = W / 2, H - 30
    d = np.hypot(XX - cx, YY - cy)
    ring = np.zeros_like(d)
    for rad in (150, 105):
        ring = np.maximum(ring, np.clip(1 - np.abs(d - rad) / 4, 0, 1))
    rr = rays(cx, cy, 24, duty=0.12, soft=0.02) * (d > 165) * (d < 232)
    neon_bg = mask_img(np.maximum(ring, rr) * (YY < cy))
    img = add(img, hexc("#19e6d6"), arr(blur(neon_bg, 14)) * 0.9)
    img = over(img, hexc("#bffff8"), arr(neon_bg) * 0.85)
    # "eyebrow" speed lines, three on each side near the top
    lines = rect_mask([(x0, 95 + i * 30, x0 + 120, 101 + i * 30) for i in range(3) for x0 in (34, W - 154)])
    img = add(img, hexc("#19e6d6"), arr(blur(lines, 10)) * 0.9)
    img = over(img, hexc("#d6fffb"), arr(lines))

    c = (W / 2, H * 0.43)
    fnt = POIRET if is_label(tile) else MONOTON
    sw = 5 if is_label(tile) else 2
    tube = tall_glyph(tile, fnt, W * 0.80, H * 0.48, c, sx=0.80, stroke=sw)
    core = tall_glyph(tile, fnt, W * 0.80, H * 0.48, c, sx=0.80)
    img = add(img, hexc("#ff2f9a"), arr(blur(tube, 50)) * 1.0)
    img = add(img, hexc("#ff3fa8"), arr(blur(tube, 14)) * 1.2)
    img = over(img, hexc("#ff5cb8"), arr(tube))
    img = over(img, hexc("#ffe6f4"), arr(core) * 0.85)
    return to_image(img)


# ---------- E: Ribeye Marrow, silver on oxblood lacquer ----------

def opt_e(tile):
    k = fx(tile)
    img = vgrad([(0, "#0c0204"), (0.5, "#2a060c"), (1, "#0c0204")])
    # fan at the top: half sunburst with scalloped arcs
    cx, cy = W / 2, -40
    d = np.hypot(XX - cx, YY - cy)
    fan = rays(cx, cy, 30, duty=0.5, soft=0.01) * (d < 200)
    img = add(img, hexc("#a8a8b8"), (fan * 0.16)[..., None])
    arcs = np.zeros_like(d)
    for rad in (120, 200):
        arcs = np.maximum(arcs, np.clip(1 - np.abs(d - rad) / 3, 0, 1))
    img = over(img, hexc("#cfd2dc"), arcs[..., None] * 0.9)
    # mirrored fan at the bottom
    img = np.maximum(img, img[::-1] * (YY > H / 2)[..., None])
    img = over(img, hexc("#bfc3cf"), arr(stepped_frame(14, 4, step=20)))

    c = (W / 2, H * 0.5)
    g = lambda stroke=0, cc=c: glyph(tile, RIBEYE, W * 0.80, H * 0.52, cc, stroke)  # noqa: E731
    fill = g()
    img = over(img, hexc("#000000"), arr(blur(g(cc=(c[0] + 10 * k, c[1] + 12 * k)), 8)) * 0.8)
    img = add(img, hexc("#c22a46"), arr(blur(fill, 30)) * 0.5)
    img = over(img, box_ramp(fill, [(0, "#ffffff"), (0.45, "#c9ccd6"), (0.5, "#6a6e7c"),
                                    (0.75, "#e8eaf0"), (1, "#9a9eab")]), arr(fill))
    return to_image(img)


OPTIONS = {
    "A-gatsby-gold": opt_a,
    "B-emerald-skyscraper": opt_b,
    "C-cream-poster": opt_c,
    "D-miami-neon": opt_d,
    "E-oxblood-silver": opt_e,
}
