"""Realistic graffiti theme: spray-painted digits on real-looking walls.

Render: python3 tools/clockkit.py render tools/themes/graffiti.py [OPTION ...]
Saved sets: A -> sets/graffiti-brick-piece/, B -> sets/graffiti-chrome-throwup/,
C -> sets/graffiti-stencil/, D -> sets/graffiti-shutter-tag/

No graffiti font is installed, so the lettering is built from bold fonts: warped,
fattened into bubbles, outlined, extruded, then sprayed (soft edges, overspray
speckle, drips) and shaded by the wall's own relief so mortar lines and shutter
ribs show through the paint.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from clockkit import (H, LABELS, W, box_ramp, font, fx, glyph, hexc, is_label, mask_img, noise, ramp, text_mask,
                      tile_seed, to_image)

WALL_SEED = 77   # walls share a seed per option so tubes line up; per-tile detail uses tile_seed


# ---------- noise & mask helpers (2-D float arrays, 0..1) ----------

def fnoise(seed, scales=((160, 1.0), (40, 0.5), (8, 0.3), (2, 0.2))):
    """Fractal value noise, roughly zero-mean, unit-ish amplitude."""
    rng = np.random.default_rng(seed)
    out = np.zeros((H, W))
    for s, a in scales:
        small = rng.standard_normal((H // s + 4, W // s + 4))
        big = ndi.zoom(small, s, order=3)[:H, :W]
        out += a * big / (big.std() + 1e-9)
    return out / sum(a for _, a in scales)


def m2(mask):
    return np.asarray(mask, np.float32) / 255


def a3(a):
    return np.clip(a, 0, 1)[..., None]


def dilate(a, r):
    d = ndi.distance_transform_edt(a < 0.5)
    return np.clip(r + 0.5 - d, 0, 1)


def erode(a, r):
    d = ndi.distance_transform_edt(a >= 0.5)
    return np.clip(d - r + 0.5, 0, 1)


def smooth(a, r):
    """Round off corners: blur then re-threshold (keeps size, kills sharp angles)."""
    b = ndi.gaussian_filter(a, r)
    return np.clip((b - 0.5) * 6 + 0.5, 0, 1)


def shift(a, dx, dy):
    return ndi.shift(a, (dy, dx), order=1, cval=0)


def warp(a, seed, amp, scale=200, skew=0.0, rot=0.0, center=(W / 2, H / 2)):
    """Hand-drawn wobble: smooth random displacement, italic skew, small rotation."""
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    cx, cy = center
    dx = fnoise(seed, ((scale, 1.0), (scale // 2, 0.4))) * amp
    dy = fnoise(seed + 1, ((scale, 1.0), (scale // 2, 0.4))) * amp
    c, s = np.cos(rot), np.sin(rot)
    rx, ry = xx - cx, yy - cy
    sx = cx + c * rx - s * ry + skew * ry + dx
    sy = cy + s * rx + c * ry + dy
    return ndi.map_coordinates(a, [sy, sx], order=1, cval=0)


def over(base, col, a):
    col = hexc(col) if isinstance(col, str) else col
    return base * (1 - a3(a)) + col * a3(a)


def paint(base, col, a, relief, rng, halo=7, haze=0.18, speck=0.05):
    """Spray a layer: slightly soft edge, speckled overspray halo, density wobble,
    colour shaded by the wall relief."""
    col = hexc(col) if isinstance(col, str) else col
    soft = ndi.gaussian_filter(a, 1.3)
    wide = ndi.gaussian_filter(a, halo)
    dots = (rng.random(a.shape) < speck).astype(float)
    over_a = np.clip(wide - soft, 0, 1) * haze * (0.35 + 6 * dots)
    alpha = np.clip(soft * (0.93 + 0.07 * fnoise(int(rng.integers(1e6)), ((60, 1), (6, 0.6)))) + over_a, 0, 1)
    shaded = np.clip(col * relief[..., None], 0, 1)
    return base * (1 - a3(alpha)) + shaded * a3(alpha)


def drips(a, rng, n, lmin, lmax, w, ylim=H - 24, spacing=None):
    """Paint runs: thin streaks from the bottom edges of mask `a`, each ending in a bead."""
    b = a > 0.5
    edge = b & ~np.roll(b, -1, axis=0)
    edge[-2:] = False
    ys, xs = np.nonzero(edge)
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    if len(xs) == 0:
        return np.zeros((H, W))
    spacing = spacing or w * 3
    used = []
    for i in rng.permutation(len(xs)):
        if len(used) >= n:
            break
        x, y = xs[i], ys[i]
        if any(abs(x - u) < spacing for u in used):
            continue
        used.append(x)
        ln = min(rng.uniform(lmin, lmax), ylim - y - w)
        if ln < w:
            continue
        ww = w * rng.uniform(0.55, 1.0)
        y0 = y - ww
        # tapering streak, then a bead at the end
        d.polygon([(x - ww / 2, y0), (x + ww / 2, y0), (x + ww * 0.32, y + ln), (x - ww * 0.32, y + ln)], fill=255)
        r = ww * 0.55
        d.ellipse((x - r, y + ln - r, x + r, y + ln + r * 1.25), fill=255)
    return m2(m)


def sparkle(a_shape, pts, size):
    """Four-point shine stars (the classic graffiti glint)."""
    m = Image.new("L", (a_shape[1], a_shape[0]), 0)
    d = ImageDraw.Draw(m)
    for x, y, k in pts:
        s, t = size * k, size * k * 0.13
        d.polygon([(x, y - s), (x + t, y), (x, y + s), (x - t, y)], fill=255)
        d.polygon([(x - s * 0.7, y), (x, y - t), (x + s * 0.7, y), (x, y + t)], fill=255)
        d.ellipse((x - t * 1.6, y - t * 1.6, x + t * 1.6, y + t * 1.6), fill=255)
    return ndi.gaussian_filter(m2(m), 0.8)


def shine(fill, k, off=7, inset=10):
    """Thin white highlight just inside the top-left edge of a fill, broken into dashes."""
    inner = erode(fill, inset * k)
    band = np.clip(inner - shift(inner, off * k, off * k * 1.3), 0, 1)
    yy, xx = np.mgrid[0:H, 0:W]
    dash = (np.sin((xx + yy * 0.6) / (26 * k)) > -0.55).astype(float)
    return ndi.gaussian_filter(band * dash, 1.0)


def bbox(a):
    ys, xs = np.nonzero(a > 0.5)
    return xs.min(), ys.min(), xs.max(), ys.max()


def finish(img, seed, vignette=0.35, grain=0.02):
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H * 0.45) / (H * 0.7)) ** 2)
    img = img * (1 - vignette * np.clip(r - 0.35, 0, 1))[..., None]
    return to_image(noise(img, grain, seed=seed))


# ---------- walls (return float RGB image, relief) ----------

def brick_wall(seed, palette, mortar_col, bw=180, bh=60, gap=9, light=1.0):
    """Running-bond brick. 540 / 180 = 3 bricks across, offset 90, so courses line
    up from tube to tube. relief ~1 on brick faces, < 1 in the recessed mortar."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    row = yy // bh
    off = (row % 2) * (bw // 2)
    col = (xx + off) // bw
    lx, ly = (xx + off) % bw, yy % bh
    pal = np.array([hexc(c) for c in palette])
    pick = rng.integers(0, len(pal), (H // bh + 2, W // bw + 3))
    jit = rng.normal(0, 0.06, (H // bh + 2, W // bw + 3))
    base = pal[pick[row, col]] * (1 + jit[row, col])[..., None]

    # distance into the brick face from its edge (mortar is the gap at lx<gap, ly<gap)
    de = np.minimum.reduce([lx - gap, bw - 1 - lx, ly - gap, bh - 1 - ly]).astype(float)
    face = np.clip((de + 1) / 2, 0, 1)
    tex = fnoise(seed + 1, ((30, 0.6), (6, 0.5), (2, 0.6), (1, 0.4)))
    pits = (rng.random((H, W)) < 0.004)
    pits = ndi.gaussian_filter(pits.astype(float), 1.2) * 6
    edge_wear = np.clip(1 - de / 6, 0, 1) * 0.12
    brick = base * (1 + 0.10 * tex - 0.25 * np.clip(pits, 0, 1) - edge_wear)[..., None]

    mtex = fnoise(seed + 2, ((4, 1), (1, 0.8)))
    mortar = hexc(mortar_col) * (1 + 0.12 * mtex)[..., None]
    # shadow cast into the joint below each course (light from above)
    shadow = np.where((ly < gap) & (ly >= 0), 0.62 + 0.38 * (ly / gap), 1.0)
    mortar = mortar * shadow[..., None]
    img = brick * face[..., None] + mortar * (1 - face[..., None])

    relief = (1 + 0.08 * tex - 0.2 * np.clip(pits, 0, 1)) * face + (0.62 + 0.1 * mtex) * (1 - face)
    grime = fnoise(seed + 3, ((240, 1), (60, 0.4)))
    lightv = light * (1.05 - 0.18 * yy / H)          # a little darker toward the ground
    img = img * (lightv * (1 - 0.08 * grime))[..., None]
    return np.clip(img, 0, 1), relief


def concrete_wall(seed, base_col, light, seams=(), stains=0.12):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    tex = fnoise(seed, ((200, 1.0), (50, 0.6), (10, 0.35), (2, 0.4), (1, 0.3)))
    pores = ndi.gaussian_filter((rng.random((H, W)) < 0.006).astype(float), 1.0) * 5
    lum = 1 + 0.10 * tex - 0.3 * np.clip(pores, 0, 1)
    streak = fnoise(seed + 5, ((120, 1.0),))
    rain = np.clip(ndi.gaussian_filter(streak, (90, 6)) * 3, -1, 1)   # vertical water stains
    lum *= 1 - stains * np.clip(rain, 0, 1)
    relief = lum.copy()
    for sy in seams:     # formwork joints, the same height on every tube
        d = np.abs(yy - sy)
        groove = np.clip(1 - d / 5, 0, 1)
        lum -= 0.35 * groove
        relief -= 0.3 * groove
        lum += 0.10 * np.clip(1 - np.abs(yy - sy - 7) / 3, 0, 1)   # lit lip under the joint
    img = hexc(base_col) * lum[..., None] * light[..., None]
    return np.clip(img, 0, 1), relief


def shutter_wall(seed, base_col, rib=40):
    """Roller shutter: horizontal ribs (960 / 40 = 24), lit from above."""
    yy, xx = np.mgrid[0:H, 0:W]
    ph = (yy % rib) / rib
    prof = 0.78 + 0.32 * np.sin(np.pi * ph) ** 0.6 - 0.25 * (ph > 0.93)
    tex = fnoise(seed, ((120, 1.0), (20, 0.4), (2, 0.3)))
    rust = np.clip(fnoise(seed + 9, ((60, 1.0), (8, 0.5))) - 0.9, 0, 1)
    relief = prof * (1 + 0.05 * tex)
    img = hexc(base_col) * relief[..., None] * (1 + 0.15 * tex)[..., None]
    img = over(img, hexc("#4a2a18"), rust * 0.5)
    return np.clip(img, 0, 1), relief


# ---------- lettering ----------

def letters(tile, fontname, maxw, maxh, center, fat, round_r, seed, amp, skew, rot):
    """Base letter shape: glyph, fattened (bubble), rounded, warped."""
    k = fx(tile)
    g = m2(glyph(tile, fontname, maxw, maxh, center))
    if fat:
        g = smooth(dilate(g, fat * k), round_r * k)
    return np.clip(warp(g, seed, amp * k, skew=skew, rot=rot, center=center), 0, 1)


def label_parts(tile, fontname, center, word_w, fat, round_r, seed, amp, skew):
    """Label tiles for bubble styles: each letter (and the arrow) is its own shape, so
    each gets its own outline and they overlap like a real piece instead of merging.
    Letters bounce and tilt a little; the font size is shared by DATE and MONTH."""
    rng = np.random.default_rng(seed)
    word, arrow = LABELS[tile]
    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    track = -0.02   # tight spacing: outlines overlap

    def width(w, f):
        return sum(d.textlength(ch, font=f) for ch in w) + track * f.size * (len(w) - 1)

    size = 300
    while max(width(w, font(fontname, size)) for w, _ in LABELS.values()) > word_w:
        size -= 2
    f = font(fontname, size)
    x = center[0] - width(word, f) / 2
    cy = center[1] - 70
    parts = []
    for i, ch in enumerate(word):
        adv = d.textlength(ch, font=f)
        m = text_mask(ch, f, (x + adv / 2, cy + rng.uniform(-6, 6)))
        g = smooth(dilate(m2(m), fat), round_r)
        parts.append(np.clip(warp(g, seed + i, amp, skew=skew, rot=rng.uniform(-0.08, 0.08),
                                  center=(x + adv / 2, cy)), 0, 1))
        x += adv + track * size
    am = text_mask(arrow, font("dejavu_b", 150), (center[0], center[1] + 95))
    parts.append(np.clip(warp(smooth(dilate(m2(am), fat), round_r), seed + 9, amp, skew=skew), 0, 1))
    return parts


# ---------- A: brick wall piece ----------

def opt_a(tile):
    k, ts = fx(tile), tile_seed(tile)
    rng = np.random.default_rng(100 + ts)
    img, rel = brick_wall(WALL_SEED, ["#9c3b26", "#a8452c", "#8a3220", "#b25236", "#7d2c1d", "#9a4a30"], "#b9ae9c")
    c = (W / 2 - 6, H * 0.44)
    if is_label(tile):
        fills = label_parts(tile, "sans_b", c, W * 0.76, 4, 3, 520 + ts, 3, 0.13)
        ol, ex, ed, ct = 7, 8, 4, 8
    else:
        rot = rng.uniform(-0.05, 0.05)
        fills = [letters(tile, "sans_b", W * 0.56, H * 0.42, c, 20, 11, 500 + ts, 13, 0.13, rot)]
        ol, ex, ed, ct = 14, 16, 7, 13
    outs = [dilate(f, ol) for f in fills]
    exts = []
    for o in outs:
        e = np.zeros_like(o)
        for i in range(1, ex + 1):
            e = np.maximum(e, shift(o, i * 1.0, i * 0.9))
        exts.append(e)
    fill_all, out_all, ext_all = (np.max(fills, 0), np.max(outs, 0), np.max(exts, 0))
    edge = dilate(np.maximum(out_all, ext_all), ed)
    cut = dilate(edge, ct)

    img = paint(img, "#eaf7ff", cut, rel, rng, halo=10)
    img = paint(img, "#121016", edge, rel, rng, haze=0.1)
    x0, y0, x1, y1 = bbox(ext_all)
    tt = np.clip((np.arange(W)[None, :] - x0) / max(x1 - x0, 1), 0, 1).repeat(H, 0)
    img = paint(img, ramp(tt, [(0, "#5a2a9c"), (1, "#24104a")]), ext_all * (1 - out_all), rel, rng, haze=0)
    fill_col = box_ramp(mask_img(fill_all), [(0, "#fff46a"), (0.35, "#ffb02a"), (0.7, "#ff4a6e"), (1, "#d42a9c")])
    # fade bubbles: lighter circles inside the fill
    bub = Image.new("L", (W, H), 0)
    bd = ImageDraw.Draw(bub)
    bx0, by0, bx1, by1 = bbox(fill_all)
    for _ in range(9):
        r = rng.uniform(10, 30) * k
        x, y = rng.uniform(bx0, bx1), rng.uniform(by0 + (by1 - by0) * 0.45, by1)
        bd.ellipse((x - r, y - r, x + r, y + r), fill=255)
    fill_col = over(fill_col, hexc("#ffd2f0"), m2(bub) * 0.55)
    for f, o in zip(fills, outs):       # left to right, each letter over the last
        img = paint(img, "#121016", o, rel, rng, haze=0)
        img = paint(img, fill_col, f, rel, rng, haze=0.05)
        if not is_label(tile):
            img = paint(img, "#ffffff", shine(f, k) * 0.9, rel, rng, haze=0)
    run = drips(fill_all, rng, 4 if not is_label(tile) else 3, 30 * k, 170 * k, 13 * k) * (1 - fill_all)
    img = paint(img, fill_col, run, rel, rng, haze=0)
    tx, ty = bx0 + (bx1 - bx0) * 0.22, by0 + 26 * k
    img = paint(img, "#ffffff", sparkle(fill_all.shape, [(tx, ty, 1.0), (bx1 - 30 * k, by1 - 60 * k, 0.6)], 46 * k), rel, rng, haze=0)
    return finish(img, ts, vignette=0.45)


# ---------- B: chrome throw-up, night wall ----------

def opt_b(tile):
    k, ts = fx(tile), tile_seed(tile)
    rng = np.random.default_rng(200 + ts)
    yy = np.mgrid[0:H, 0:W][0]
    light = 0.95 - 0.75 * np.clip(yy / H, 0, 1) ** 0.8          # street lamp overhead
    img, rel = concrete_wall(WALL_SEED + 1, "#56585e", light, seams=(int(H * 0.88),), stains=0.25)
    c = (W / 2, H * 0.45)
    if is_label(tile):
        fills = label_parts(tile, "fira_b", c, W * 0.74, 4, 3, 620 + ts, 3, 0.06)
        ol, ct = 7, 6
    else:
        rot = rng.uniform(-0.06, 0.06)
        fills = [letters(tile, "fira_b", W * 0.54, H * 0.42, c, 22, 12, 600 + ts, 10, 0.06, rot)]
        ol, ct = 15, 10
    outs = [dilate(f, ol) for f in fills]
    fill_all, out_all = np.max(fills, 0), np.max(outs, 0)
    shadow = shift(dilate(out_all, 2), 16 * k, 20 * k)
    cut = dilate(out_all, ct)

    # purple cloud backdrop behind the throw-up
    cl = Image.new("L", (W, H), 0)
    cd = ImageDraw.Draw(cl)
    x0, y0, x1, y1 = bbox(out_all)
    for _ in range(0 if is_label(tile) else 16):
        r = rng.uniform(50, 95) * k
        ang = rng.uniform(0, 2 * np.pi)
        x = (x0 + x1) / 2 + np.cos(ang) * (x1 - x0) * 0.55
        y = (y0 + y1) / 2 + np.sin(ang) * (y1 - y0) * 0.52
        cd.ellipse((x - r, y - r, x + r, y + r), fill=255)
    cloud = smooth(np.maximum(m2(cl), dilate(out_all, 30 * k)), 8)
    img = paint(img, "#6b2fd0", cloud, rel, rng, halo=14, haze=0.3)
    img = paint(img, "#ff4fd8", cloud - erode(cloud, 9 * k), rel, rng, halo=4, haze=0.1)
    img = paint(img, "#120a20", shadow * 0.75, rel, rng, haze=0)
    img = paint(img, "#f2f2f2", cut, rel, rng, haze=0.08)
    chrome = box_ramp(mask_img(fill_all), [(0, "#ffffff"), (0.30, "#dfe5ec"), (0.48, "#8c97a6"),
                                           (0.5, "#2c323c"), (0.62, "#6d7684"), (0.85, "#cfd6de"), (1, "#ffffff")])
    for f, o in zip(fills, outs):
        img = paint(img, "#0b0b0e", o, rel, rng, haze=0)
        img = paint(img, chrome, f, rel, rng, haze=0)
        if not is_label(tile):
            img = paint(img, "#ffffff", shine(f, k, off=8, inset=11), rel, rng, haze=0)
    fx0, fy0, fx1, fy1 = bbox(fill_all)
    img = paint(img, "#ffffff", sparkle(fill_all.shape, [(fx0 + (fx1 - fx0) * 0.3, fy0 + 30 * k, 1.0),
                                                         (fx1 - 25 * k, (fy0 + fy1) / 2 + 40 * k, 0.55)], 52 * k), rel, rng, haze=0)
    run = drips(cloud, rng, 3, 30 * k, 120 * k, 12 * k) * (1 - cloud)
    img = paint(img, "#6b2fd0", run, rel, rng, haze=0)
    return finish(img, ts, vignette=0.3)


# ---------- C: two-layer stencil on pale concrete ----------

def stencil_cut(g, k, gap):
    """Bridges: for each enclosed counter, a vertical gap through the glyph at its centre."""
    lab, n = ndi.label(g < 0.5)
    out = g.copy()
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    for i in range(1, n + 1):
        if i in border:
            continue
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 200:
            continue
        cx = xs.mean()
        x0, x1 = int(cx - gap * k / 2), int(cx + gap * k / 2)
        out[:, x0:x1] = 0
    return out


def opt_c(tile):
    k, ts = fx(tile), tile_seed(tile)
    rng = np.random.default_rng(300 + ts)
    yy = np.mgrid[0:H, 0:W][0]
    img, rel = concrete_wall(WALL_SEED + 2, "#cfcac0", 1.02 - 0.12 * yy / H, seams=(int(H * 0.1), int(H * 0.9)))
    # buffed patches: old tags painted out in a slightly different grey
    for i in range(2):
        pr = np.random.default_rng(WALL_SEED + 40 + ts * 3 + i)
        pm = Image.new("L", (W, H), 0)
        x, y = pr.uniform(-60, W - 200), pr.uniform(H * 0.15, H * 0.7)
        ImageDraw.Draw(pm).rectangle((x, y, x + pr.uniform(180, 320), y + pr.uniform(120, 260)), fill=255)
        img = paint(img, ["#bdb8ad", "#c9c2b2"][i], m2(pm) * 0.8, rel, pr, halo=14, haze=0.5)

    c = (W / 2, H * 0.47)
    g = m2(glyph(tile, "narrow_b", W * 0.70, H * 0.54, c))
    g = stencil_cut(g, k, 18)
    red = shift(g, 13 * k, 11 * k)
    img = paint(img, "#c8211f", red, rel, rng, halo=6, haze=0.22, speck=0.07)
    img = paint(img, "#141414", g, rel, rng, halo=5, haze=0.28, speck=0.06)
    run = drips(g, rng, 2 if is_label(tile) else 3, 20 * k, 110 * k, 7 * k, spacing=60) * (1 - g)
    img = paint(img, "#141414", run * 0.9, rel, rng, haze=0)
    return finish(img, ts, vignette=0.25, grain=0.025)


# ---------- D: fluorescent tag on a black roller shutter ----------

def opt_d(tile):
    k, ts = fx(tile), tile_seed(tile)
    rng = np.random.default_rng(400 + ts)
    img, rel = shutter_wall(WALL_SEED + 3, "#24272c")
    c = (W / 2, H * 0.42)
    rot = rng.uniform(-0.07, 0.03)
    fill = letters(tile, "sans_bi", W * 0.66, H * 0.48, c, 4, 4, 700 + ts, 16, 0.10, rot)
    out = dilate(fill, 9 * k)
    run_f = drips(out, rng, 6 if not is_label(tile) else 4, 60 * k, 330 * k, 15 * k, spacing=34 * k)
    img = paint(img, "#ff2a8a", np.maximum(out, run_f), rel, rng, halo=12, haze=0.35, speck=0.08)
    run = drips(fill, rng, 3, 40 * k, 220 * k, 10 * k) * (1 - out)
    lime = hexc("#c6ff2e")
    img = paint(img, lime, np.maximum(fill, run), rel, rng, halo=6, haze=0.2)
    # UV-ish bloom
    glow = ndi.gaussian_filter(np.maximum(out, run_f), 22)
    img = np.clip(img + hexc("#ff2a8a") * a3(glow * 0.22), 0, 1)
    img = paint(img, "#f6ffe0", shine(fill, k, off=5, inset=8) * 0.8, rel, rng, haze=0)
    return finish(img, ts, vignette=0.4)


OPTIONS = {
    "A-brick-piece": opt_a,
    "B-chrome-throwup": opt_b,
    "C-stencil": opt_c,
    "D-shutter-tag": opt_d,
}
