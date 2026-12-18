---
name: clock-images
description: Design and generate new custom image sets (digits 0-9 plus date/month label tiles) for the EleksTube IPS clock in this repo. Draws themed procedural artwork with Python/Pillow, renders several draft options with preview sheets, iterates with the user, and saves the chosen set to sets/<name>/ with a README preview of correctly formatted 135x240 24-bit BMPs. Use this whenever the user wants new clock faces, digit images, a theme or style for the clock (retro, neon, vaporwave, pixel art, seasonal, etc.), changes to an existing generated set, or date/month images, even if they just say "make some new images" or "try a different style".
---

# Making EleksTube IPS clock image sets

The clock shows one 135×240 image per tube. A set is `0.bmp`–`9.bmp`, optionally plus
`date.bmp` and `month.bmp`, in a `sets/<name>/` folder. The BMP format is
strict (see AGENTS.md). Never hand-write BMPs: everything goes through
`tools/clockkit.py`, which writes the exact format and checks it.

The user enjoys this as a creative back-and-forth: show several distinct drafts, let
them pick and tweak, then save the one they like. Working this way matters more than
getting one image perfect at the first attempt.

## Workflow

### 1. Draft a theme file

Create `tools/themes/<slug>.py` (lowercase slug, e.g. `synthwave_miami.py`). Read
`tools/themes/vaporwave.py` first. It's a complete worked example with four quite different
options, and it shows the patterns below in practice.

A theme defines `OPTIONS = {"A-short-name": render_fn, ...}`. Each `render_fn(tile)`
returns a **540×960** image (4× the panel, downscaled later for smooth edges) as a PIL
image or a float RGB array. `tile` is `"0"`–`"9"`, `"date"` or `"month"`.

Make **3–4 options that really differ** from each other, not one idea with four colour
swaps. Vary several of these: dark vs bright background, typeface (sans, serif, condensed,
italic), how the digit is drawn (solid, outline, chrome, shadow, glitch), and the scenery
or framing. Use the letter prefix (A-, B-, …) so the user can refer to options easily. If
the request is vague, pick an interpretation and go. The drafts are the question.

Key kit helpers (`from clockkit import ...`):

| Helper | Use |
|---|---|
| `W, H` | Canvas size, 540×960 |
| `glyph(tile, font, maxw, maxh, center, stroke=0)` | **Mask of the main glyph.** For digits it's the digit. For date/month it's the word plus an arrow. Always draw the main glyph with this, so label tiles get the same treatment for free. Digits are fitted over all ten, so they're all the same size. |
| `fx(tile)` | 1.0 for digits, 0.5 for labels. Multiply stroke widths, shadow offsets, glitch amounts and texture scales (stripe width, pattern size) by it, because label words are much smaller than digits and full-strength effects make them unreadable. |
| `is_label(tile)` | True for `"date"`/`"month"`, for when labels need their own treatment |
| `text_mask(text, font(name, size), center, stroke)` | Any other text (captions, kanji, titles) |
| `vgrad(stops)`, `ramp(t, stops)`, `box_ramp(mask, stops)` | Gradients. `box_ramp` spans a glyph's own height (chrome effects). |
| `over(img, col, a)`, `add(img, col, a)`, `glow(img, col, mask, r, s)` | Paint, add light, glow. `col` is a hex string or an array. `a` is an alpha array from `arr(mask)`. |
| `arr`, `mask_img`, `blur`, `to_image`, `to_array` | Convert between masks, arrays and images |
| `grid_mask`, `scanlines`, `noise` | Synthwave floor grid, CRT lines, film grain |
| `KANJI[tile]`, `tile_seed(tile)` | Japanese numeral per tile. Stable integer for seeding randomness. |
| `FONTS` | Named fonts installed on this machine. Any `.ttf`/`.otf` path also works (`fc-list` lists them). The repo ships no font files, so use installed fonts by path; don't copy font files into the repo. |

Masks and arrays: `glyph()` and `text_mask()` return PIL "L" masks. Pass them through
`arr(mask)` to get an (H, W, 1) float alpha for `over`/`add`. Use `arr(mask)[..., 0]` for
2-D numpy work and `mask_img(a)` to convert back. Pillow, numpy and scipy (for example
`scipy.ndimage`) are available.

**Test a font before using it.** Before using any font that isn't already in `FONTS`, run
`python3 tools/clockkit.py fonts <name-or-path> ...` and look at `drafts/fontcheck.png`.
Some installed fonts are personal-use demos whose digits are a watermark (for example the
"Last Christmas" fonts), and some lack arrows or letters.

**Coarse or pixel styles** (pixel art, knitting, mosaic, LED dots): choose a cell size
that divides both 540 and 960 (any divisor of 60: 4, 12, 20 or 60 px, which is 1, 3, 5 or 15
panel pixels), so the grid lines up exactly and repeats seamlessly from tube to tube. Make
repeating patterns divide the tile width too. Small label words often can't be drawn
legibly at coarse cell sizes. In that case it's fine to give date/month a different
treatment (a smooth patch, plaque or sign in the same style) rather than forcing the effect
onto them.

Seed any randomness from `tile_seed(tile)`, so re-renders are repeatable and an option
doesn't change while the user is judging it.

### 2. Render

```bash
python3 tools/clockkit.py render tools/themes/<slug>.py            # all options
python3 tools/clockkit.py render tools/themes/<slug>.py B-neon     # just one option
```

Output goes to `drafts/<slug>/<option>/` (12 BMPs each). Previews go to
`drafts/<slug>/previews/`: `overview.png` shows every option and tile, and
`<option>-clock.png` is a six-tube mock-up showing 10:24:59 at 2×, and `<option>-date.png`
shows date mode for 18 December (`1 2 MONTH← DATE→ 1 8`), when the option has label tiles. Each option takes
about 4–7 s. Rendering one option still rebuilds `overview.png` from every option on disk.
`--digits-only` skips date/month.

### 3. Look before you show

Read `overview.png` yourself, and the clock and date mock-ups if anything looks doubtful. Fix
problems before the user sees them. The usual ones are:
- glyphs clipped at the tile edge, or digits of different sizes
- tofu boxes (□) where a font lacks a glyph. Use `cjk_b` for Japanese and `dejavu_b` for arrows and symbols.
- date/month labels that are unreadable or crowded (scale effects with `fx`)
- text that is too small. Under about 40 px at 4× (10 px on the panel) is illegible.

Then send `overview.png` and the clock and date mock-ups with SendUserFile (if no file-sending tool
is available, give their full paths). Describe each option in a sentence (a table works
well), mention any bright full-bleed options' trade-off (below), and ask which to develop
further.

### 4. Iterate

Change only what the user asked about, and re-render only that option, so options they
liked stay byte-identical. When they ask for a mix ("B's digits on A's background"), add it
as a new option (E-…) rather than overwriting, so they can compare. Re-check and re-send
previews each round.

### 5. Save the chosen set

```bash
python3 tools/clockkit.py save drafts/<slug>/<option> sets/<name>
```

This checks every file (98,042 bytes, correct header), copies the 10 digits plus
date/month if present, then writes the set's README preview `docs/previews/<name>.png` and
rebuilds `docs/gallery.png`. It refuses to overwrite an existing folder unless you pass
`--force`, so ask before replacing a set. Name folders like the existing ones: lowercase
kebab-case with a group prefix where one fits, e.g. `vaporwave-window`, `80s-memphis`,
`christmas-reindeer`. If the user only wants digits, delete `date.bmp` and `month.bmp` from
the new folder afterwards and rerun `python3 tools/clockkit.py sheets sets/<name>`. Keep only
BMPs in `sets/<name>/`.

Then finish publishing it, as "Adding a set" in `AGENTS.md` describes. `save` puts a new set
at the end of the gallery: add its name to `GALLERY_ORDER` in `clockkit.py` where it contrasts
with its neighbours and run `python3 tools/clockkit.py sheets`. Add a row to the README's set
table and a section with a short description and `docs/previews/<name>.png`. Look at the new
demo sheet and gallery before finishing. To check any
folder: `python3 tools/clockkit.py check sets/<name>`.

Uploading is a manual Windows step for the user, with EleksTube's own upload tool (not in
this repo): copy the set's BMPs into the tool's `img/` folder, then compile and upload in
`EleksTube IPS.exe`. The tool packs every file in that folder, so only BMPs belong there.

## Design notes for this display

- **It's tiny.** 135×240 pixels. Big, bold digits filling about 50–60% of the height read best
  from across a room. Thin strokes under 2 px on the panel (8 px at 4×) disappear.
- **Dark backgrounds float.** The IPS Classic shows each panel through a reflective prism.
  Black or near-black areas vanish, which gives the classic floating-digit look. Bright,
  full-bleed backgrounds show the whole panel rectangle. Both can be good, but mention the
  trade-off when offering bright designs.
- **Consistency across tubes.** Six tubes sit side by side, so backgrounds, horizons and
  glyph positions should line up from tile to tile. Vary details per digit only on purpose,
  for example the glitch slices or a kanji numeral.
- **date / month** are label tiles, matching the vendor's own sets: "DATE" with an arrow
  pointing right and "MONTH" with an arrow pointing left, in the same style as the digits.
  `glyph()` already draws them this way. When the clock shows the date, the six tubes read
  month, month, `month.bmp`, `date.bmp`, day, day (e.g. `1 2 MONTH← DATE→ 1 8` for
  18 December): the two labels sit side by side in the middle, each arrow pointing out at
  its own digits. So the labels should look good as a pair, as well as next to digits.
