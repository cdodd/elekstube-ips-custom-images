"""Christmas theme: nine options (A-D first round, E-H second, I a second jumper).

Render: python3 tools/clockkit.py render tools/themes/christmas.py [OPTION ...]
Saved sets: D -> sets/christmas-sweater/, I -> sets/christmas-reindeer/
"""
import math
import random

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, maximum_filter1d

from clockkit import (H, W, add, arr, blur, box_ramp, fx, glyph, hexc, is_label, mask_img, noise, over,
                      ramp, tile_seed, to_array, to_image, vgrad)


def disc_mask(points, h=H, w=W):
    """L mask of filled circles [(x, y, r), ...]."""
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    for x, y, r in points:
        d.ellipse((x - r, y - r, x + r, y + r), fill=255)
    return m


def snow_cap(fill_a, depth, seed, lump=18):
    """Lumpy snow resting on every upward-facing edge of a glyph mask (float H x W)."""
    # pixels with ink somewhere within `depth` below them, but not ink themselves
    below = maximum_filter1d(fill_a, size=depth, axis=0, origin=-(depth // 2))
    cap = np.clip(below - fill_a, 0, 1)
    # also sit a little into the top of the stroke so it reads as covering it
    into = np.clip(fill_a - np.roll(fill_a, depth // 3, axis=0), 0, 1)
    cap = np.maximum(cap, into)
    # lumpy, rounded edge: modulate by smooth noise then blur + threshold
    rng = np.random.default_rng(seed)
    n = rng.random((H // lump + 2, W // lump + 2))
    n = np.asarray(Image.fromarray(np.uint8(n * 255)).resize((W + 2 * lump, H + 2 * lump), Image.BICUBIC),
                   np.float32)[lump:lump + H, lump:lump + W] / 255
    top_fade = cap * (0.55 + 0.6 * n)
    m = blur(mask_img(top_fade), 5)
    a = np.asarray(m, np.float32) / 255
    return np.clip((a - 0.42) * 6, 0, 1)[..., None]


# ---------- A: snowy night ----------

def opt_a(tile):
    img = vgrad([(0, "#02040f"), (0.45, "#0a1840"), (0.8, "#1b3170"), (1, "#25407f")])
    yy, xx = np.mgrid[0:H, 0:W]

    # stars (same sky on every tube)
    rs = random.Random(7)
    stars = [(rs.uniform(0, W), rs.uniform(0, H * 0.45), rs.uniform(1.5, 3.5)) for _ in range(40)]
    img = add(img, hexc("#cfe0ff"), arr(blur(disc_mask(stars), 1.2)) * 0.9)

    # snowy hills: two layers, x-only shape so horizons line up across tubes
    h1 = H * 0.86 + 22 * np.sin(xx / W * 2 * math.pi) + 10 * np.sin(xx / W * 6 * math.pi + 1)
    h2 = H * 0.91 + 18 * np.cos(xx / W * 4 * math.pi)
    img = over(img, vgrad([(0, "#9fb4dd"), (1, "#6f86bf")]), (yy > h1)[..., None] * 1.0)
    img = over(img, vgrad([(0.85, "#eef4ff"), (1, "#b9c9ea")]), (yy > h2)[..., None] * 1.0)

    # small pine silhouettes on the back hill
    tm = Image.new("L", (W, H), 0)
    td = ImageDraw.Draw(tm)
    for tx, s in [(70, 1.0), (118, 0.7), (450, 0.85)]:
        base = H * 0.86 + 22 * math.sin(tx / W * 2 * math.pi) + 10 * math.sin(tx / W * 6 * math.pi + 1) + 6
        for k in range(3):
            w0, top = 46 * s * (1 - k * 0.25), base - 40 * s * (k + 1)
            td.polygon([(tx - w0, base - 34 * s * k), (tx + w0, base - 34 * s * k), (tx, top - 26 * s)], fill=255)
    img = over(img, hexc("#0c2236"), arr(tm) * (yy[..., None] < h2[..., None]))

    # glyph: icy white with blue gradient, soft glow
    c = (W / 2, H * 0.47)
    fill = glyph(tile, "sans_b", W * 0.78, H * 0.52, c)
    k = fx(tile)
    img = add(img, hexc("#6fa8ff"), arr(blur(fill, 30)) * 0.55)
    shadow = glyph(tile, "sans_b", W * 0.78, H * 0.52, (c[0] + 8 * k, c[1] + 10 * k))
    img = over(img, hexc("#020615"), arr(blur(shadow, 4)) * 0.7)
    body = box_ramp(fill, [(0, "#ffffff"), (0.5, "#d7e8ff"), (1, "#8fb4f0")])
    img = over(img, body, arr(fill))
    fa = arr(fill)[..., 0]
    edge = np.clip(fa - np.roll(np.roll(fa, -4, 0), 3, 1), 0, 1)[..., None]
    img = over(img, hexc("#5f86c9"), edge * 0.6)

    # snow cap
    cap = snow_cap(fa, round(42 * k), seed=11 + tile_seed(tile), lump=max(8, round(22 * k)))
    img = over(img, hexc("#8ea9d6"), np.roll(cap, 4, axis=0) * 0.6)
    img = over(img, hexc("#ffffff"), cap)

    # falling snow (varies per tube)
    rf = random.Random(100 + tile_seed(tile))
    flakes = [(rf.uniform(0, W), rf.uniform(0, H * 0.9), rf.uniform(3, 8)) for _ in range(55)]
    fm = disc_mask(flakes)
    img = add(img, hexc("#ffffff"), arr(blur(fm, 2)) * 0.85 * (1 - 0.7 * arr(fill)))
    return to_image(img)


# ---------- B: candy cane ----------

def opt_b(tile):
    img = vgrad([(0, "#0d3b24"), (1, "#05190f")])
    yy, xx = np.mgrid[0:H, 0:W]

    # gold bokeh (same layout per tube, colours fixed)
    rb = random.Random(21)
    bk = [(rb.uniform(-20, W + 20), rb.uniform(-20, H + 20), rb.uniform(14, 40)) for _ in range(22)]
    img = add(img, hexc("#f5c86a"), arr(blur(disc_mask(bk), 6)) * 0.22)

    c = (W / 2, H * 0.46)
    k = fx(tile)
    fnt = "roman_b"
    fill = glyph(tile, fnt, W * 0.80, H * 0.55, c)
    outer = glyph(tile, fnt, W * 0.80, H * 0.55, c, stroke=round(14 * k))
    img = add(img, hexc("#ff5a5a"), arr(blur(outer, 28)) * 0.45)
    img = over(img, hexc("#000000"), arr(blur(glyph(tile, fnt, W * 0.80, H * 0.55, (c[0] + 10 * k, c[1] + 12 * k),
                                                      stroke=round(14 * k)), 6)) * 0.6)
    img = over(img, hexc("#ffffff"), arr(outer))
    img = over(img, hexc("#8a0f1c"), arr(glyph(tile, fnt, W * 0.80, H * 0.55, c, stroke=round(6 * k))))

    # diagonal red/white stripes with a rounded "shine"
    period = 64 * (0.6 if k < 1 else 1)
    t = ((xx + yy * 0.9) % period) / period
    stripe = np.clip((np.abs(t - 0.5) - 0.22) * 18, 0, 1)[..., None]  # 1 = white, 0 = red
    if k < 1:
        stripe = stripe * 0  # labels: solid red, stripes make the small words unreadable
    col = hexc("#d3122a") * (1 - stripe) + hexc("#fff6f0") * stripe
    img = over(img, col, arr(fill))
    # cylindrical shading: darker toward right/bottom edges of the stroke
    fa = arr(fill)
    inner = arr(blur(fill, 10))
    img = img * (1 - fa * (1 - inner) * 0.45)
    hi = np.clip(fa[..., 0] - np.roll(np.roll(fa[..., 0], 8, 0), 6, 1), 0, 1)[..., None]
    img = add(img, hexc("#ffffff"), arr(blur(mask_img(hi), 3)) * 0.55)

    # holly sprig at the bottom
    hm = Image.new("L", (W, H), 0)
    hd = ImageDraw.Draw(hm)
    hy = H * 0.885
    for sx in (-1, 1):
        pts = []
        for i in range(13):
            a = i / 12 * math.pi
            px = W / 2 + sx * (20 + (1 - math.cos(a)) * 0.5 * 170)
            py = hy - math.sin(a) * 42
            pts.append((px, py - (10 if i % 2 else 0)))
        for i in range(12, -1, -1):
            a = i / 12 * math.pi
            px = W / 2 + sx * (20 + (1 - math.cos(a)) * 0.5 * 170)
            py = hy + math.sin(a) * 42
            pts.append((px, py + (10 if i % 2 else 0)))
        hd.polygon(pts, fill=255)
    leaf = arr(hm)
    img = over(img, ramp((xx - W / 2) / W + 0.5, [(0, "#1f7a3a"), (0.5, "#2e9a4c"), (1, "#1f7a3a")]), leaf)
    vein = Image.new("L", (W, H), 0)
    ImageDraw.Draw(vein).line([(W / 2 - 180, hy), (W / 2 + 180, hy)], fill=255, width=5)
    img = over(img, hexc("#145226"), arr(vein) * leaf)
    berries = [(W / 2 - 22, hy - 16, 22), (W / 2 + 22, hy - 16, 22), (W / 2, hy + 16, 22)]
    bm = disc_mask(berries)
    img = over(img, hexc("#c4102a"), arr(bm))
    img = add(img, hexc("#ffffff"), arr(blur(disc_mask([(x - 7, y - 7, 6) for x, y, _ in berries]), 2)) * 0.8)
    return to_image(img)


# ---------- C: fairy lights (black, floating) ----------

BULB_COLS = ["#ff3b3b", "#ffd23b", "#3bff6e", "#3bb4ff", "#ff6be0"]


def opt_c(tile):
    img = np.zeros((H, W, 3))
    # a swag of wire per tube, attached at the tube edges, so tubes read as one string
    xs = np.linspace(0, W, 400)
    y0, sag = 70, 95
    wire = [(x, y0 + sag * (1 - ((x - W / 2) / (W / 2)) ** 2)) for x in xs]
    wm = Image.new("L", (W, H), 0)
    ImageDraw.Draw(wm).line(wire, fill=255, width=6)
    img = over(img, hexc("#1d3a22"), arr(wm))

    rot = tile_seed(tile)
    bulbs = []
    for i, x in enumerate([40, 150, 270, 390, 500]):
        y = y0 + sag * (1 - ((x - W / 2) / (W / 2)) ** 2)
        bulbs.append((x, y, BULB_COLS[(i + rot) % len(BULB_COLS)]))
    for x, y, col in bulbs:
        bm = Image.new("L", (W, H), 0)
        bd = ImageDraw.Draw(bm)
        bd.ellipse((x - 17, y + 14, x + 17, y + 64), fill=255)
        img = add(img, hexc(col), arr(blur(bm, 40)) * 1.2)
        img = add(img, hexc(col), arr(blur(bm, 12)) * 0.9)
        img = over(img, hexc(col), arr(bm))
        img = add(img, hexc("#ffffff"), arr(blur(disc_mask([(x - 5, y + 30, 6)]), 3)) * 0.9)
        cap = Image.new("L", (W, H), 0)
        ImageDraw.Draw(cap).rectangle((x - 10, y - 2, x + 10, y + 18), fill=255)
        img = over(img, hexc("#2c4a30"), arr(cap))

    # warm gold serif digit with glow
    c = (W / 2, H * 0.58)
    k = fx(tile)
    fnt = "serif_b"
    fill = glyph(tile, fnt, W * 0.80, H * 0.52, c)
    img = add(img, hexc("#ff9d2e"), arr(blur(fill, 45)) * 0.7)
    img = add(img, hexc("#ffbf4a"), arr(blur(fill, 14)) * 0.6)
    gold = box_ramp(fill, [(0, "#fff4c2"), (0.35, "#ffd36b"), (0.55, "#c98a1c"), (0.7, "#ffe08a"), (1, "#a8670e")])
    img = over(img, gold, arr(fill))
    inner = np.clip(arr(fill)[..., 0] - arr(glyph(tile, fnt, W * 0.80, H * 0.52, (c[0] - 3 * k, c[1] - 4 * k)))[..., 0], 0, 1)
    img = add(img, hexc("#fff8e0"), inner[..., None] * 0.7)

    # a few twinkles
    rt = random.Random(300 + tile_seed(tile))
    keep_out = np.asarray(glyph(tile, fnt, W * 0.80, H * 0.52, c, stroke=40))  # no twinkles on the digit
    placed = 0
    while placed < 5:
        x, y = rt.uniform(40, W - 40), rt.uniform(H * 0.28, H * 0.95)
        if keep_out[int(y), int(x)]:
            continue
        placed += 1
        s = rt.uniform(14, 26)
        sm = Image.new("L", (W, H), 0)
        sd = ImageDraw.Draw(sm)
        sd.polygon([(x, y - s), (x + s * 0.18, y), (x, y + s), (x - s * 0.18, y)], fill=255)
        sd.polygon([(x - s, y), (x, y + s * 0.18), (x + s, y), (x, y - s * 0.18)], fill=255)
        img = add(img, hexc("#fff1c4"), arr(blur(sm, 1.5)) * 0.8 * (1 - arr(fill)))
    return to_image(img)


# ---------- D: ugly sweater (bright, knitted) ----------

ST = 20  # stitch size at 4x (5 px on the panel)


def knit(cols):
    """cols: (rows, cols, 3) stitch colours -> H x W knitted image."""
    rows, ncols = cols.shape[:2]
    # one stitch: a V of two slanted lobes, shaded
    sy, sx = np.mgrid[0:ST, 0:ST] + 0.5
    lobe_l = (((sx - ST * 0.3) / (ST * 0.26)) ** 2 + ((sy - ST * 0.5 + (sx - ST * 0.3) * 0.9) / (ST * 0.62)) ** 2)
    lobe_r = (((sx - ST * 0.7) / (ST * 0.26)) ** 2 + ((sy - ST * 0.5 - (sx - ST * 0.7) * 0.9) / (ST * 0.62)) ** 2)
    shade = np.clip(1.15 - 0.55 * np.minimum(lobe_l, lobe_r), 0.35, 1.1)
    shade = np.where(np.minimum(lobe_l, lobe_r) < 1, shade, 0.4)
    big = np.repeat(np.repeat(cols, ST, 0), ST, 1)
    sh = np.tile(shade, (rows, ncols))[..., None]
    return np.clip(big * sh, 0, 1)


def opt_d(tile):
    rows, ncols = H // ST + 1, W // ST + 1
    red, white, green = hexc("#c8162b"), hexc("#f4efe6"), hexc("#1b6b3a")
    cols = np.tile(red, (rows, ncols, 1)).astype(float)
    r_idx, c_idx = np.mgrid[0:rows, 0:ncols]

    # fair-isle bands top and bottom (patterns repeat on whole stitches so tubes line up)
    def band(r0):
        cols[r0] = white
        cols[r0 + 6] = white
        for dr in range(1, 6):
            # zig-zag trees / diamonds
            m = np.abs((c_idx[r0 + dr] % 9) - 4) <= (dr if dr <= 3 else 6 - dr)
            cols[r0 + dr][m] = green

    band(2)
    band(rows - 9)
    # dotted rows next to bands
    for r in (10, rows - 11):
        cols[r][c_idx[r] % 3 == 1] = white

    c = (W / 2, H * 0.5)
    if fx(tile) == 1:
        # digit rendered at stitch resolution
        fill = glyph(tile, "sans_b", W * 0.80, H * 0.50, c)
        padded = Image.new("L", (ncols * ST, rows * ST), 0)
        padded.paste(fill, (0, 0))  # knit() is cropped from the top-left, so stitches align
        small = np.asarray(padded.resize((ncols, rows), Image.BOX), np.float32) / 255
        on = small > 0.45
        # outline one stitch around the digit in green for contrast
        ring = (maximum_filter1d(maximum_filter1d(on.astype(np.uint8), 3, axis=0), 3, axis=1) > 0) & ~on
        cols[ring & (r_idx > 10) & (r_idx < rows - 11)] = green
        cols[on] = white
    img = knit(cols)[:H, :W]

    if fx(tile) < 1:
        # labels are too small to knit legibly: sew on a felt patch instead
        patch = (44, 290, W - 44, 670)
        pm = Image.new("L", (W, H), 0)
        ImageDraw.Draw(pm).rounded_rectangle(patch, 40, fill=255)
        sm = Image.new("L", (W, H), 0)
        ImageDraw.Draw(sm).rounded_rectangle((patch[0] + 8, patch[1] + 8, patch[2] + 8, patch[3] + 8), 40, fill=255)
        img = over(img, hexc("#3a0008"), arr(blur(sm, 8)) * 0.6)
        img = over(img, hexc("#f4efe6"), arr(pm))
        # running stitch around the edge
        st = Image.new("L", (W, H), 0)
        sd = ImageDraw.Draw(st)
        x0, y0, x1, y1 = patch[0] + 22, patch[1] + 22, patch[2] - 22, patch[3] - 22
        for x in range(int(x0) + 20, int(x1) - 20, 34):
            sd.line([(x, y0), (x + 18, y0)], fill=255, width=6)
            sd.line([(x, y1), (x + 18, y1)], fill=255, width=6)
        for y in range(int(y0) + 20, int(y1) - 20, 34):
            sd.line([(x0, y), (x0, y + 18)], fill=255, width=6)
            sd.line([(x1, y), (x1, y + 18)], fill=255, width=6)
        img = over(img, green, arr(st))
        lab = glyph(tile, "sans_b", 360, 330, (W / 2, (patch[1] + patch[3]) / 2))
        img = over(img, red, arr(lab))
    # soft wool fuzz
    img = to_array(to_image(img))
    img = noise(img, 0.025, seed=tile_seed(tile))
    return to_image(img)


# ---------- shared helpers for E-H ----------

def signed_dist(mask):
    """Signed distance in px from a mask's edge: negative inside, positive outside."""
    on = np.asarray(mask) > 127
    return distance_transform_edt(~on) - distance_transform_edt(on)


def band(d, center, width):
    """Anti-aliased band where |d - center| < width / 2."""
    return np.clip(width / 2 - np.abs(d - center) + 0.5, 0, 1)


def smooth_noise(seed, cell, h=H, w=W):
    rng = np.random.default_rng(seed)
    n = rng.random((h // cell + 3, w // cell + 3))
    big = Image.fromarray(np.uint8(n * 255)).resize(((w // cell + 3) * cell, (h // cell + 3) * cell), Image.BICUBIC)
    return np.asarray(big, np.float32)[cell:cell + h, cell:cell + w] / 255


def relief(mask, sigma, light=(-0.55, -0.7, 0.45), depth=6.0):
    """Puffy 3D lighting for a mask: returns (diffuse, specular) float H x W."""
    hgt = gaussian_filter(np.asarray(mask, np.float32) / 255, sigma)  # float: no banding
    gy, gx = np.gradient(hgt)
    n = np.stack([-gx * depth * sigma, -gy * depth * sigma, np.ones_like(hgt)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    l = np.array(light) / np.linalg.norm(light)
    diff = np.clip((n * l).sum(-1), 0, 1)
    hv = l + np.array([0, 0, 1.0])
    hv /= np.linalg.norm(hv)
    spec = np.clip((n * hv).sum(-1), 0, 1)
    return diff, spec


# ---------- E: gingerbread ----------

SPRINKLE_COLS = ["#ff7eb6", "#fff6e8", "#3fbf6a", "#e8283c", "#ffd23b"]


def cookie(img, mask, k, icing_text=None):
    """Bake a gingerbread cookie in the shape of `mask`, piped with icing."""
    d = signed_dist(mask)
    a = arr(mask)
    # drop shadow onto the background
    img = over(img, hexc("#050201"), arr(blur(mask, 14)) * 0.8)
    # baked colour: darker toward the edges
    depth = np.clip(-d / (34 * k), 0, 1)
    col = ramp(depth, [(0, "#5e2c0e"), (0.35, "#9a5320"), (1, "#bd7638")])
    tex = smooth_noise(5, 24) * 0.12 + smooth_noise(6, 6) * 0.08
    col = col * (0.92 + tex)[..., None]
    diff, spec = relief(mask, 16 * k)
    col = col * (0.55 + 0.6 * diff)[..., None] + (spec ** 30 * 0.18)[..., None]
    # darker freckles from the dough
    rng = np.random.default_rng(9)
    fr = disc_mask([(x, y, rng.uniform(2, 4)) for x, y in rng.random((260, 2)) * (W, H)])
    col = over(col, hexc("#4a2009"), arr(blur(fr, 1)) * 0.45)
    img = over(img, col, a)

    # icing: a piped line set in from the edge, or the given text mask
    if icing_text is None:
        ice = band(d, -24 * k, 15 * k) * (d < 0)
        ice_m = mask_img(ice)
    else:
        ice_m = icing_text
    ia = arr(ice_m)
    sh = ImageChops.offset(blur(ice_m, 3), round(4 * k), round(6 * k))
    img = over(img, hexc("#3a1606"), arr(sh) * 0.55 * a)
    idiff, ispec = relief(ice_m, 3.5 * k + 1, depth=3)
    icol = hexc("#f6f1ea") * (0.72 + 0.32 * idiff)[..., None] + (ispec ** 20 * 0.35)[..., None]
    img = over(img, icol, ia)
    return img


def opt_e(tile):
    k = fx(tile)
    yy, xx = np.mgrid[0:H, 0:W]
    img = vgrad([(0, "#1b0d06"), (0.5, "#241109"), (1, "#140904")])
    c = (W / 2, H * 0.5)

    if not is_label(tile):
        g = glyph(tile, "sans_b", W * 0.74, H * 0.50, c, stroke=10)
        m = mask_img(np.clip((arr(blur(g, 12)) - 0.5) * 8, 0, 1))  # round the corners: puffy dough
        img = cookie(img, m, k)
        keep = np.asarray(blur(m, 1).filter(ImageFilter.MaxFilter(41)))
    else:
        plaque = (50, 270, W - 50, 690)
        pm = Image.new("L", (W, H), 0)
        ImageDraw.Draw(pm).rounded_rectangle(plaque, 70, fill=255)
        txt = glyph(tile, "fira_b", 360, 340, (W / 2, (plaque[1] + plaque[3]) / 2))
        txt = mask_img(np.clip((arr(blur(txt, 3)) - 0.45) * 6, 0, 1))
        border = mask_img(band(signed_dist(pm), -30, 14) * (signed_dist(pm) < 0))
        img = cookie(img, pm, 1.0, icing_text=ImageChops.lighter(txt, border))
        keep = np.asarray(pm.filter(ImageFilter.MaxFilter(41)))

    # sprinkles scattered around the cookie (different on each tube)
    rs = random.Random(500 + tile_seed(tile))
    placed = 0
    while placed < 14:
        x, y = rs.uniform(20, W - 20), rs.uniform(20, H - 20)
        if keep[int(y), int(x)]:
            continue
        placed += 1
        ang, ln = rs.uniform(0, math.pi), 16
        dx, dy = math.cos(ang) * ln, math.sin(ang) * ln
        sm = Image.new("L", (W, H), 0)
        sd = ImageDraw.Draw(sm)
        sd.line([(x - dx, y - dy), (x + dx, y + dy)], fill=255, width=11)
        for ex, ey in ((x - dx, y - dy), (x + dx, y + dy)):
            sd.ellipse((ex - 5.5, ey - 5.5, ex + 5.5, ey + 5.5), fill=255)
        img = over(img, hexc(rs.choice(SPRINKLE_COLS)), arr(blur(sm, 1)) * 0.95)
    img = noise(img, 0.015, seed=tile_seed(tile))
    return to_image(img)


# ---------- F: neon sign on a brick wall ----------

def bricks():
    bw, bh, mortar = 135, 60, 7  # 540 / 135 and 960 / 60: the wall continues across tubes
    yy, xx = np.mgrid[0:H, 0:W]
    row = yy // bh
    off = np.where(row % 2 == 1, bw / 2, 0)
    bx = (xx + off) % bw
    by = yy % bh
    m = (np.minimum(bx, bw - bx) > mortar / 2) & (np.minimum(by, bh - by) > mortar / 2)
    bid = (row * 7 + ((xx + off) // bw) * 13) % 5
    shade = 0.75 + 0.07 * bid
    brick = hexc("#2a1410") * shade[..., None]
    img = np.where(m[..., None], brick, hexc("#0d0807"))
    img = img * (0.85 + 0.3 * smooth_noise(41, 30))[..., None]
    return img


def neon(img, mask, col, core, w, k):
    d = signed_dist(mask)
    tube = band(d, 0, w)
    tm = mask_img(tube)
    img = img * (1 - 0.35 * arr(blur(tm, 60)))  # tube shadow darkens the wall a little
    img = add(img, hexc(col), arr(blur(tm, 70 * k)) * 0.9)
    img = add(img, hexc(col), arr(blur(tm, 22 * k)) * 0.9)
    img = over(img, hexc(col), tube[..., None])
    hot = band(d, 0, w * 0.4)
    img = over(img, hexc(core), hot[..., None] * 0.9)
    return img


def star_mask(cx, cy, r, inner=0.42, n=5):
    pts = []
    for i in range(2 * n):
        rr = r if i % 2 == 0 else r * inner
        a = -math.pi / 2 + i * math.pi / n
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return m


def opt_f(tile):
    k = fx(tile)
    img = bricks() * 0.8
    c = (W / 2, H * 0.55)
    fnt = "serif_bi"
    if not is_label(tile):
        g = glyph(tile, fnt, W * 0.80, H * 0.50, c)
        img = neon(img, g, "#ff1f3d", "#ffe3e8", 16, k)
    else:
        # small words: outlined tubes merge, so the letters themselves are the tube
        g = glyph(tile, "sans_b", W * 0.80, H * 0.50, c)
        d = signed_dist(g)
        img = add(img, hexc("#ff1f3d"), arr(blur(g, 30)) * 0.9)
        img = add(img, hexc("#ff1f3d"), arr(blur(g, 10)) * 0.7)
        img = over(img, hexc("#ff1f3d"), arr(g))
        img = over(img, hexc("#ffe3e8"), np.clip(-d - 4, 0, 1)[..., None] * 0.9)
    # a warm star above, the same on every tube
    s = star_mask(W / 2, H * 0.13, 62)
    img = neon(img, s, "#3cff7a", "#e6ffef", 12, 1.0)
    return to_image(img)


# ---------- G: glass baubles hanging from a pine garland ----------

BAUBLE_COLS = [("#c5102a", "#ff8a8a"), ("#0d7a3c", "#8dffb7"), ("#c98a12", "#ffe69a"), ("#1b3fa8", "#9ab8ff")]


def garland():
    """Pine needles along the top, tiled so it runs seamlessly across tubes."""
    rg = random.Random(77)
    layers = []
    for shade in ["#0a2a14", "#12401f", "#1d5a2d", "#2c7a3d"]:
        m = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(m)
        for _ in range(260):
            x = rg.uniform(0, W)
            y = 40 + 50 * math.sin(x / W * 2 * math.pi) * 0 + rg.gauss(60, 32)
            ang = rg.uniform(0.2, math.pi - 0.2) + (math.pi if rg.random() < 0.5 else 0)
            ln = rg.uniform(28, 60)
            for ox in (-W, 0, W):
                d.line([(x + ox, y), (x + ox + math.cos(ang) * ln, y + math.sin(ang) * ln)], fill=255, width=5)
        layers.append((shade, m))
    return layers


def opt_g(tile):
    k = fx(tile)
    img = np.zeros((H, W, 3))
    # faint warm bokeh behind
    rb = random.Random(31)
    bk = [(rb.uniform(-20, W + 20), rb.uniform(H * 0.2, H), rb.uniform(14, 34)) for _ in range(12)]
    img = add(img, hexc("#ffb347"), arr(blur(disc_mask(bk), 8)) * 0.12)

    base, hi = BAUBLE_COLS[2] if is_label(tile) else BAUBLE_COLS[int(tile) % 4]
    c = (W / 2, H * 0.6)
    g = glyph(tile, "sans_b", W * 0.78, H * 0.50, c, stroke=round(6 * k))
    g = mask_img(np.clip((arr(blur(g, 8 * k)) - 0.5) * 8, 0, 1))
    ga = arr(g)
    fa = ga[..., 0]

    # thread + cap: hang from the top-most ink near the middle
    rows = np.where(fa.max(1) > 0.5)[0]
    top = rows[0]
    xs = np.where(fa[top + 6] > 0.5)[0]
    ax = xs[np.argmin(np.abs(xs - W / 2))]
    th = Image.new("L", (W, H), 0)
    ImageDraw.Draw(th).line([(ax, 90), (ax, top + 4)], fill=255, width=4)
    img = over(img, hexc("#d8b46a"), arr(th) * 0.9)

    # glossy glass
    diff, spec = relief(g, 18 * k, depth=7)
    floor = 0.4 if is_label(tile) else 0.18
    glass = hexc(base) * (floor + 0.95 * diff ** 1.4)[..., None]
    d = signed_dist(g)
    rim = np.clip(1 + d / (14 * k), 0, 1)  # light reflected around the inner edge
    glass = add(glass, hexc(hi), (rim * 0.35 * (1 - diff))[..., None])
    glass = add(glass, hexc("#ffffff"), (spec ** 60 * 1.0)[..., None])
    glass = add(glass, hexc("#ffffff"), (spec ** 8 * 0.15)[..., None])
    img = add(img, hexc(hi), arr(blur(g, 40)) * 0.25)
    img = over(img, glass, ga)

    # gold cap
    cw, ch = 34 * k + 6, 26 * k + 6
    cm = Image.new("L", (W, H), 0)
    ImageDraw.Draw(cm).rounded_rectangle((ax - cw / 2, top - ch * 0.6, ax + cw / 2, top + ch * 0.4), 6, fill=255)
    cap = box_ramp(cm, [(0, "#fff0b8"), (0.4, "#d9a12b"), (1, "#7a5208")])
    img = over(img, cap, arr(cm))
    loop = Image.new("L", (W, H), 0)
    ImageDraw.Draw(loop).ellipse((ax - 9, top - ch * 0.6 - 16, ax + 9, top - ch * 0.6 + 2), outline=255, width=4)
    img = over(img, hexc("#e0b85a"), arr(loop))

    # garland over the top
    for shade, m in garland():
        img = over(img, hexc("#000000"), arr(blur(m, 6)) * 0.4)
        img = over(img, hexc(shade), arr(m))
    return to_image(img)


# ---------- H: vintage Christmas card (bright, printed) ----------

def opt_h(tile):
    k = fx(tile)
    yy, xx = np.mgrid[0:H, 0:W]
    paper = hexc("#f2e6cc") * (0.94 + 0.08 * smooth_noise(61, 40) + 0.04 * smooth_noise(62, 5))[..., None]
    img = paper
    # border: thick red rule + thin green rule (inset the same on every tube)
    fm = Image.new("L", (W, H), 0)
    fd = ImageDraw.Draw(fm)
    fd.rectangle((22, 22, W - 22, H - 22), outline=255, width=12)
    gm = Image.new("L", (W, H), 0)
    ImageDraw.Draw(gm).rectangle((46, 46, W - 46, H - 46), outline=255, width=5)

    # row of little trees along the bottom, a star in the top
    tm = Image.new("L", (W, H), 0)
    td = ImageDraw.Draw(tm)
    for cx in (135, 270, 405):
        for j in range(3):
            wdt, yb = 46 - j * 11, 870 - j * 30
            td.polygon([(cx - wdt, yb), (cx + wdt, yb), (cx, yb - 50)], fill=255)
    trunk = Image.new("L", (W, H), 0)
    for cx in (135, 270, 405):
        ImageDraw.Draw(trunk).rectangle((cx - 7, 870, cx + 7, 888), fill=255)
    star = star_mask(W / 2, 128, 42)

    c = (W / 2, H * 0.48)
    fnt = "serif_bi"
    g = glyph(tile, fnt, W * 0.74, H * 0.52, c)
    g2 = glyph(tile, fnt, W * 0.74, H * 0.52, (c[0] + 12 * k, c[1] + 12 * k))

    # ink: slightly uneven, like letterpress
    grit = np.clip(0.88 + 0.12 * smooth_noise(71, 3) + 0.05 * smooth_noise(72, 30), 0, 1)[..., None]
    red, green, gold = hexc("#b3122e"), hexc("#1f5c3a"), hexc("#c08a1e")
    ink = lambda im, col, a: im * (1 - a * grit) + col * (paper * 0 + 1) * a * grit  # noqa: E731
    img = ink(img, red, arr(fm))
    img = ink(img, green, arr(gm))
    img = ink(img, green, arr(tm))
    img = ink(img, hexc("#6b3a1a"), arr(trunk))
    img = ink(img, gold, arr(star))
    img = ink(img, green, arr(g2))   # offset second colour
    img = ink(img, red, arr(g))
    # paper shows through a fine highlight on the red glyph
    hl = np.clip(arr(g)[..., 0] - arr(ImageChops.offset(g, -5, -6))[..., 0], 0, 1)
    img = over(img, hexc("#f7d8c8"), hl[..., None] * 0.5)
    img = noise(img, 0.012, seed=tile_seed(tile))
    return to_image(img)


# ---------- I: reindeer jumper (green knit, red bands) ----------

REINDEER = [  # 14 x 11 stitches, facing left
    "X...X.........",
    "X.X.X.X.......",
    ".XXXXX........",
    "...XX.........",
    "..XXX.........",
    "XXXXX.........",
    "...XXXXXXXXX.X",
    "...XXXXXXXXXX.",
    "...XXXXXXXXX..",
    "...X.X...X.X..",
    "...X.X...X.X..",
]


def opt_i(tile):
    rows, ncols = H // ST, W // ST  # 48 x 27 stitches exactly
    red, white, green = hexc("#c8162b"), hexc("#f4efe6"), hexc("#17603a")
    cols = np.tile(green, (rows, ncols, 1)).astype(float)
    r_idx, c_idx = np.mgrid[0:rows, 0:ncols]

    # top band: one reindeer per tube on red, edged with white rows
    cols[0] = white
    cols[1:14] = red
    cols[14] = white
    for dr, line in enumerate(REINDEER):
        for dc, ch in enumerate(line):
            if ch == "X":
                cols[2 + dr, 7 + dc] = white
    # bottom band: white zig-zag on red (period 9 divides the 27-stitch width)
    cols[41] = white
    cols[42:48] = red
    for dr in range(5):
        m = np.abs((c_idx[43 + dr] % 9) - 4) <= dr
        cols[43 + dr][m] = white

    body = (r_idx >= 16) & (r_idx <= 39)
    c = (W / 2, H * 0.575)
    if not is_label(tile):
        fill = glyph(tile, "sans_b", W * 0.76, H * 0.44, c)
        small = np.asarray(fill.resize((ncols, rows), Image.BOX), np.float32) / 255
        on = small > 0.45
        grow = lambda b: maximum_filter1d(maximum_filter1d(b.astype(np.uint8), 3, axis=0), 3, axis=1) > 0  # noqa: E731
        solid = binary_fill_holes(on)
        ring = grow(on) & ~on  # outline outside and around the counters
        clear = grow(grow(solid))
    else:
        patch = (44, 330, W - 44, 790)
        clear = np.zeros((rows, ncols), bool)
        clear[patch[1] // ST - 1:patch[3] // ST + 1, :] = True
    # snowflake dots scattered on the green, kept clear of the digit
    dots = (((r_idx - 18) % 6 == 0) & (c_idx % 9 == np.where((r_idx - 18) // 6 % 2, 6, 2))) & body & ~clear
    cols[dots] = white
    if not is_label(tile):
        cols[ring] = white
        cols[on] = red
    img = knit(cols)

    if is_label(tile):
        # a red felt patch with white letters and white running stitch
        pm = Image.new("L", (W, H), 0)
        ImageDraw.Draw(pm).rounded_rectangle(patch, 40, fill=255)
        sm = ImageChops.offset(pm, 8, 8)
        img = over(img, hexc("#062012"), arr(blur(sm, 8)) * 0.6)
        img = over(img, hexc("#b3122a"), arr(pm))
        st = Image.new("L", (W, H), 0)
        sd = ImageDraw.Draw(st)
        x0, y0, x1, y1 = patch[0] + 22, patch[1] + 22, patch[2] - 22, patch[3] - 22
        for x in range(int(x0) + 20, int(x1) - 20, 34):
            sd.line([(x, y0), (x + 18, y0)], fill=255, width=6)
            sd.line([(x, y1), (x + 18, y1)], fill=255, width=6)
        for y in range(int(y0) + 20, int(y1) - 20, 34):
            sd.line([(x0, y), (x0, y + 18)], fill=255, width=6)
            sd.line([(x1, y), (x1, y + 18)], fill=255, width=6)
        img = over(img, white, arr(st))
        lab = glyph(tile, "sans_b", 360, 330, (W / 2, (patch[1] + patch[3]) / 2))
        img = over(img, white, arr(lab))
    img = to_array(to_image(img))
    img = noise(img, 0.025, seed=tile_seed(tile))
    return to_image(img)


OPTIONS = {
    "A-snowy-night": opt_a,
    "B-candy-cane": opt_b,
    "C-fairy-lights": opt_c,
    "D-ugly-sweater": opt_d,
    "E-gingerbread": opt_e,
    "F-neon-sign": opt_f,
    "G-glass-baubles": opt_g,
    "H-vintage-card": opt_h,
    "I-reindeer-jumper": opt_i,
}
