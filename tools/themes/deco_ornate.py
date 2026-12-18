"""Ornate art deco, drawn as real materials: four options. Every raised or inlaid part is
built as a height map and lit (bevels, reflections, specular highlights), so the metal,
marble, lacquer and glass read as objects rather than flat colour. Installed fonts only.

Render: python3 tools/clockkit.py render tools/themes/deco_ornate.py [OPTION ...]
Saved sets: A -> sets/art-deco-gilt-lacquer/
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from clockkit import (H, W, add, arr, blur, fit_font, fx, glyph, hexc, is_label, mask_img, over,
                      ramp, text_mask, tile_seed, to_image)

DIDONE = "/usr/share/fonts/truetype/noto/NotoSerifDisplay-Bold.ttf"
GOTHIC = "/usr/share/fonts/opentype/urw-base35/URWGothic-Demi.otf"
NARROW = "/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Bold.otf"

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
LIGHT = np.array([-0.45, -0.65, 0.62])
LIGHT /= np.linalg.norm(LIGHT)
HALF = LIGHT + [0, 0, 1]
HALF /= np.linalg.norm(HALF)

# Metal reflection ramps. t=0 reflects the bright sky above, ~0.6 the dark horizon,
# 1 the ground below; flat faces sit around 0.3-0.45.
GOLD = [(0, "#fff6d6"), (0.18, "#f7d886"), (0.38, "#dcab4c"), (0.52, "#a8761f"),
        (0.6, "#4e320b"), (0.72, "#8a5e1c"), (0.86, "#d0a04a"), (1, "#3c2608")]
BRASS = [(0, "#fbf1cf"), (0.2, "#e8cf8a"), (0.4, "#c19a4e"), (0.53, "#8d6a2c"),
         (0.6, "#3d2c10"), (0.75, "#7d5f2a"), (1, "#2e220e")]
STEEL = [(0, "#ffffff"), (0.22, "#d7deea"), (0.42, "#96a3b8"), (0.55, "#4a5468"),
         (0.62, "#161b26"), (0.78, "#566074"), (1, "#20242d")]
CHROME = [(0, "#ffffff"), (0.25, "#e2e9f4"), (0.45, "#93a2bb"), (0.52, "#2c3448"),
          (0.57, "#0b0d14"), (0.66, "#3a3b42"), (0.84, "#b9b2a6"), (1, "#ece5d8")]
NICKEL = [(0, "#ffffff"), (0.25, "#e6e7e3"), (0.45, "#a9aca8"), (0.56, "#5b5f5e"),
          (0.62, "#2a2d2e"), (0.8, "#8d918f"), (1, "#3b3e3f")]
ONYX = [(0, "#9aa0a8"), (0.2, "#4a4e55"), (0.4, "#16171a"), (0.6, "#070708"), (1, "#000000")]


# ---------- relief & lighting ----------

def heightmap(mask, width, kind="round"):
    """Height (px) of a raised part: rises over `width` px from its edge, then flat."""
    d = ndimage.distance_transform_edt(arr(mask)[..., 0] > 0.5)
    t = np.clip(d / max(width, 1e-3), 0, 1)
    if kind == "round":
        t = np.sqrt(1 - (1 - t) ** 2)
    return t * width


def normals(h, smooth=1.5):
    h = ndimage.gaussian_filter(h, smooth)
    gy, gx = np.gradient(h)
    n = np.dstack([-gx, -gy, np.ones_like(h)])
    return n / np.linalg.norm(n, axis=2, keepdims=True)


def shade(n, stops, tilt=0.0, diffuse=0.45, spec=0.9, rough=70, env=0.85):
    """Polished material: environment reflection from `stops`, plus diffuse and specular.
    `tilt` (scalar or HxW) shifts the reflection, so flat faces show a sweep of light."""
    rx, ry = 2 * n[..., 2] * n[..., 0], 2 * n[..., 2] * n[..., 1]
    t = 0.5 + 0.5 * (ry * env + rx * 0.3) + tilt
    col = ramp(t, stops)
    lam = np.clip((n @ LIGHT) / LIGHT[2], 0, 1.4)
    col = col * (1 - diffuse + diffuse * lam)[..., None]
    s = np.clip(n @ HALF, 0, 1) ** rough
    return np.clip(col + spec * s[..., None], 0, 1)


def sweep(lo, hi, y0=0, y1=H, slant=0.35):
    """Diagonal light sweep across a flat face, from lo (top-left) to hi (bottom-right)."""
    t = ((YY - y0) + (XX - W / 2) * slant) / (y1 - y0)
    return lo + (hi - lo) * np.clip(t, 0, 1)


def drop_shadow(img, mask, dx, dy, r, a=0.8, col="#000000"):
    sh = Image.new("L", (W, H), 0)
    sh.paste(mask, (int(dx), int(dy)))
    return over(img, col, arr(blur(sh, r)) * a)


def fbm(seed, base=3, octaves=6, persist=0.55):
    """Fractal noise in -1..1-ish, (H, W)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((H, W), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        gw, gh = base * 2 ** o + 1, int(base * 2 ** o * H / W) + 1
        g = rng.standard_normal((gh, gw)).astype(np.float32)
        out += amp * np.asarray(Image.fromarray(g, "F").resize((W, H), Image.BICUBIC))
        total += amp
        amp *= persist
    return out / total


def brushed(seed, horizontal=True, amount=0.06):
    rng = np.random.default_rng(seed + 100)
    g = rng.standard_normal((H, W)).astype(np.float32)
    g = ndimage.gaussian_filter(g, (0.6, 40) if horizontal else (40, 0.6))
    return 1 + amount * g / (g.std() + 1e-6)


# ---------- shapes ----------

def tall_glyph(tile, fontname, maxw, maxh, center, sx=0.75, stroke=0):
    """Digit squeezed horizontally by sx for tall deco proportions. Labels are not squeezed."""
    if is_label(tile):
        return glyph(tile, fontname, maxw, maxh, center, stroke)
    f = fit_font(fontname, maxw / sx, maxh)
    m = text_mask(tile, f, (center[0] / sx, center[1]), stroke, size=(int(W / sx), H))
    return m.resize((W, H), Image.LANCZOS)


def rays(cx, cy, n, duty=0.5, soft=0.004):
    """Alternating sunburst wedges around (cx, cy): 0..1 array."""
    th = np.arctan2(YY - cy, XX - cx)
    ph = (th * n / (2 * np.pi)) % 1.0
    if np.ndim(duty):
        duty = np.asarray(duty)
    return np.clip(((duty / 2) - np.abs(ph - 0.5)) / soft + 0.5, 0, 1)


def ring(cx, cy, r0, r1):
    d = np.hypot(XX - cx, YY - cy)
    return np.clip(np.minimum(d - r0, r1 - d) + 0.5, 0, 1)


def stepped_frame(inset, width, step=26, steps=2):
    """Rectangle outline with stepped (ziggurat) notches in each corner."""
    m = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(m)
    x0, y0, x1, y1 = inset, inset, W - 1 - inset, H - 1 - inset
    s = step * steps
    pts = [(x0 + s, y0), (x1 - s, y0)]
    for i in range(steps):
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


def lighter(*masks):
    a = np.max([arr(m)[..., 0] for m in masks], axis=0)
    return mask_img(a)


def fan(cx, cy, up, r_hub, r_in, r_out, r_rim, n=22, duty=0.62):
    """Half sunburst: hub, rays and an outer rim, opening up (up=True) or down."""
    half = (YY <= cy) if up else (YY >= cy)
    d = np.hypot(XX - cx, YY - cy)
    hub = np.clip(r_hub - d + 0.5, 0, 1)
    spokes = rays(cx, cy, n, duty, soft=0.01) * np.clip(np.minimum(d - r_in, r_out - d) + 0.5, 0, 1)
    rim = ring(cx, cy, r_rim - 12, r_rim)
    return mask_img(np.maximum.reduce([hub, spokes, rim]) * half)


# ---------- A: black lacquer and gilded bronze ----------

def opt_a(tile):
    k = fx(tile)
    # lacquer: near-black with a soft diagonal sheen
    sheen = np.exp(-(((XX - W * 0.15) * 0.55 + (YY - H * 0.35) * 0.45) / 160) ** 2)
    img = np.dstack([np.full((H, W), v) for v in hexc("#070605")]) + sheen[..., None] * hexc("#1a1612") * 0.9

    # gilded ornament: stepped frame, keyline, fans top and bottom with base bars
    frame = stepped_frame(18, 16, step=24)
    key = stepped_frame(46, 6, step=20)
    fan_t = fan(W / 2, 200, True, 30, 44, 140, 162)
    fan_b = fan(W / 2, H - 200, False, 30, 44, 140, 162)
    bars = mask_img(((np.abs(YY - 206) < 5) | (np.abs(YY - (H - 206)) < 5)) & (np.abs(XX - W / 2) < 200))
    orn = lighter(frame, fan_t, fan_b, bars)
    h = np.maximum.reduce([heightmap(frame, 9), heightmap(key, 3), heightmap(fan_t, 6),
                           heightmap(fan_b, 6), heightmap(bars, 4)])
    orn = lighter(orn, key)
    img = drop_shadow(img, orn, 5, 7, 5, 0.9)
    gilt = shade(normals(h), GOLD, tilt=sweep(-0.22, -0.02))
    img = over(img, gilt, arr(orn))

    # digit: tall Didone in raised polished gold
    c = (W / 2, H * 0.5)
    g = tall_glyph(tile, DIDONE, W * 0.70, H * 0.48, c, sx=0.74, stroke=3 if is_label(tile) else 0)
    l, t, r, b = g.getbbox()
    img = drop_shadow(img, g, 9 * k, 13 * k, 9, 0.95)
    hd = heightmap(g, 11 * k, "round")
    img = over(img, shade(normals(hd), GOLD, tilt=sweep(-0.25, 0.0, t, b)), arr(g))
    return to_image(img)


# ---------- B: verde marble with brass inlay ----------

def marble(seed, base, mottle, vein, vein_a=0.75):
    n1, n2, n3 = fbm(seed, 2, 6), fbm(seed + 7, 4, 5), fbm(seed + 13, 6, 4)
    img = ramp(0.5 + 0.45 * n1, [(0, base), (0.55, base), (1, mottle)])
    v1 = 1 - np.abs(np.sin((XX * 0.004 + YY * 0.006) * np.pi * 2.2 + n1 * 5.5))
    v2 = 1 - np.abs(np.sin((XX * -0.007 + YY * 0.003) * np.pi * 3 + n2 * 7))
    veins = np.clip(v1 ** 28 * 1.0 + v2 ** 60 * 0.7, 0, 1) * np.clip(0.6 + n3, 0, 1)
    img = over(img, vein, veins[..., None] * vein_a)
    return img + (n3[..., None] * 0.025)


def opt_b(tile):
    k = fx(tile)
    img = marble(41 + tile_seed(tile), "#0a2219", "#2c5a45", "#d9eadf")

    # brass inlay: arched doorway frame with an inner line, sunburst corners, stepped plinth
    arch = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(arch)
    for inset, wid in ((34, 10), (58, 5)):
        r = W / 2 - inset
        dr.arc((inset, inset, W - inset, inset + 2 * r), 180, 360, fill=255, width=wid)
        dr.line([(inset + wid / 2, inset + r), (inset + wid / 2, H - inset)], fill=255, width=wid)
        dr.line([(W - inset - wid / 2, inset + r), (W - inset - wid / 2, H - inset)], fill=255, width=wid)
        dr.line([(inset, H - inset - wid / 2), (W - inset, H - inset - wid / 2)], fill=255, width=wid)
    # rays in the spandrels above the arch
    corner = np.zeros((H, W))
    for cx in (0, W):
        d = np.hypot(XX - cx, YY)
        corner = np.maximum(corner, rays(cx, 0, 64, 0.16, 0.03) * (d > 20) * (d < 205))
    outside = np.hypot(XX - W / 2, YY - (34 + W / 2 - 34)) > (W / 2 - 34 + 14)
    corner *= outside & (YY < 34 + W / 2 - 34)
    plinth = Image.new("L", (W, H), 0)
    pd = ImageDraw.Draw(plinth)
    for hw, y in ((170, H - 110), (120, H - 150), (70, H - 190)):
        pd.rectangle((W / 2 - hw, y, W / 2 + hw, y + 40), outline=255, width=5)
    inlay = lighter(arch, mask_img(corner), plinth)
    # flush inlay: thin dark joint, then brushed brass with a tiny edge bevel
    joint = blur(inlay, 2)
    img = over(img, "#050a07", arr(joint) * 0.7)
    n = normals(heightmap(inlay, 2.5), 0.8)
    img = over(img, shade(n, BRASS, tilt=sweep(-0.15, 0.05)) * brushed(3)[..., None], arr(inlay))

    # digit: geometric sans in brass with a black enamel inline
    c = (W / 2, H * 0.50)
    g = tall_glyph(tile, GOTHIC, W * 0.70, H * 0.50, c, sx=0.82)
    l, t, r, b = g.getbbox()
    img = over(img, "#030605", arr(blur(g, 3)) * 0.8)
    hd = heightmap(g, 5 * k, "round")
    d = ndimage.distance_transform_edt(arr(g)[..., 0] > 0.5)
    enamel = np.clip(np.minimum(d - 13 * k, 20 * k - d) + 0.5, 0, 1)
    hd = hd - enamel * 2.5 * k
    face = shade(normals(hd, 1.0), BRASS, tilt=sweep(-0.2, 0.05, t, b)) * brushed(5)[..., None]
    face = over(face, shade(normals(hd, 1.0), ONYX, tilt=0.15, spec=0.6), enamel[..., None])
    img = over(img, face, arr(g))

    # polished stone: one broad soft reflection across the slab
    gloss = np.exp(-(((XX - W * 0.2) * 0.7 - (YY - H * 0.25) * 0.3) / 120) ** 2)
    return to_image(add(img, "#ffffff", gloss[..., None] * 0.05))


# ---------- C: Chrysler crown at night, chrome digits ----------

def opt_c(tile):
    k = fx(tile)
    img = ramp(YY / H, [(0, "#02030a"), (0.55, "#081025"), (1, "#121c3a")])
    # searchlights from below
    for x0, ang in ((-60, 0.42), (W + 60, -0.38)):
        th = np.arctan2(XX - x0, H + 80 - YY)
        beam = np.exp(-((th - ang) / 0.045) ** 2) * np.clip((H + 80 - YY) / H, 0, 1)
        img = add(img, "#8fa6d6", beam[..., None] * 0.08)

    # crown: stacked steel arches with triangular windows. Each tier is higher and
    # narrower; painted back to front so lower tiers hide the base of the ones above.
    cx = W / 2
    steel_m = np.zeros((H, W))
    hgt = np.zeros((H, W))
    lit = np.zeros((H, W))
    cy0, R0, dy, dR = H * 0.95, 290, 95, 50
    tiers = [(cy0 - i * dy, R0 - i * dR) for i in range(5)]
    rng = np.random.default_rng(7)
    for cy, R in reversed(tiers):
        d = np.hypot(XX - cx, YY - cy)
        body = (d < R) & (YY <= cy)
        rim = np.clip(np.minimum(d - (R - 14), R - d) + 0.5, 0, 1)
        r_in, r_out = R - 46, R - 17
        tri = 0.44 * np.clip((r_out - d) / (r_out - r_in), 0, 1)
        n = 2 * int(R / 18)
        win = rays(cx, cy, n, tri, 0.02) * (d > r_in) * (d < r_out)
        idx = ((np.arctan2(YY - cy, XX - cx) * n / (2 * np.pi)) % n).astype(int)
        on = (rng.random(n) < 0.85)[idx]
        steel_m = np.where(body, 1, steel_m)
        hgt = np.where(body, rim * 6 - win * 3, hgt)
        lit = np.where(body, win * on, lit)
    # spire
    top = tiers[-1][0] - tiers[-1][1]
    spire = np.clip(1 + (YY - 24) * 0.045 - np.abs(XX - cx), 0, 1) * (YY > 24) * (YY < top + 20)
    steel_m = np.maximum(steel_m, spire)
    steel = shade(normals(hgt, 1.2), STEEL, tilt=sweep(-0.05, 0.15), spec=0.6) * 0.7
    steel = over(steel, "#ffcf6a", lit[..., None])
    img = over(img, steel, steel_m[..., None])
    img = add(img, "#ffb347", arr(blur(mask_img(lit), 10)) * 0.5)
    # facade below the crown
    piers = (YY > cy0) & (np.abs(XX - cx) < R0)
    wins = ((np.abs(XX - cx) % 44) < 14) & (((YY - cy0) % 52) > 22)
    img = np.where(piers[..., None], hexc("#141a28"), img)
    img = over(img, "#e8b05a", (piers & wins)[..., None] * 0.55)

    # digit: condensed chrome with a dark outline so it lifts off the crown
    c = (W / 2, H * 0.36)
    g = lambda stroke=0: tall_glyph(tile, NARROW, W * 0.70, H * 0.46, c, sx=0.9, stroke=stroke)  # noqa: E731
    fill = g()
    l, t, r, b = fill.getbbox()
    out = g(round(14 * k))
    img = over(img, "#000000", arr(blur(out, 18)) * 0.85)
    img = over(img, "#05070d", arr(out))
    hd = heightmap(fill, 12 * k, "round")
    img = over(img, shade(normals(hd), CHROME, tilt=sweep(-0.22, 0.22, t, b), spec=1.0), arr(fill))
    return to_image(img)


# ---------- D: backlit etched glass, onyx digits in a nickel frame ----------

def opt_d(tile):
    k = fx(tile)
    rng = np.random.default_rng(11)
    back = np.exp(-(((XX - W / 2) / 420) ** 2 + ((YY - H * 0.45) / 700) ** 2))
    frost = ramp(back, [(0, "#a9b1ad"), (1, "#eef0ea")])
    frost = frost + rng.normal(0, 0.018, (H, W, 1))
    clear = ramp(YY / H, [(0, "#3c4a4c"), (1, "#26302f")])
    # etched pattern: clear glass where the design is cut, frosted elsewhere
    cx, cy = W / 2, H + 40
    d = np.hypot(XX - cx, YY - cy)
    pat = rays(cx, cy, 44, 0.5, 0.01) * (d > 180) * (d < 326)
    pat = np.maximum(pat, ring(cx, cy, 160, 174))
    pat = np.maximum(pat, ring(cx, cy, 336, 348))
    for i in range(3):  # chevrons at the top
        y = 96 + i * 36
        ch = np.abs(YY - (y + np.abs(XX - W / 2) * 0.45)) < 7
        pat = np.maximum(pat, ch * (np.abs(XX - W / 2) < 190))
    pat = ndimage.gaussian_filter(pat, 1.0)
    img = over(frost, clear, pat[..., None] * 0.85)
    # cut edges catch light on one side, shadow on the other
    gy, gx = np.gradient(ndimage.gaussian_filter(pat, 2.0))
    edge = (gx * LIGHT[0] + gy * LIGHT[1]) * 14
    img = add(img, "#ffffff", np.clip(-edge, 0, 1)[..., None] * 0.6)
    img = over(img, "#1a2222", np.clip(edge, 0, 1)[..., None] * 0.5)

    # polished nickel frame
    fr = stepped_frame(22, 30, step=28)
    outside = ~ndimage.binary_fill_holes(arr(fr)[..., 0] > 0.5)
    img = over(img, "#0a0b0b", outside[..., None].astype(float))
    img = drop_shadow(img, fr, 4, 6, 6, 0.5)
    img = over(img, shade(normals(heightmap(fr, 15), 1.2), NICKEL, tilt=sweep(-0.2, 0.05)), arr(fr))

    # digit: black onyx with a nickel rim
    c = (W / 2, H * 0.43)
    g = lambda stroke=0: tall_glyph(tile, DIDONE, W * 0.68, H * 0.46, c, sx=0.74, stroke=stroke)  # noqa: E731
    fill = g()
    l, t, r, b = fill.getbbox()
    rim = g(round(9 * k))
    img = drop_shadow(img, rim, 7 * k, 10 * k, 8, 0.55)
    img = over(img, shade(normals(heightmap(rim, 6 * k), 1.0), NICKEL, tilt=sweep(-0.2, 0.05, t, b)), arr(rim))
    on = shade(normals(heightmap(fill, 9 * k, "round")), ONYX, tilt=sweep(-0.05, 0.15, t, b), spec=1.0, rough=90)
    img = over(img, on, arr(fill))
    return to_image(img)


OPTIONS = {
    "A-gilt-lacquer": opt_a,
    "B-verde-marble": opt_b,
    "C-chrysler-crown": opt_c,
    "D-etched-glass": opt_d,
}
