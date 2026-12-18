# EleksTube IPS custom clock images

Twenty ready-to-upload image sets for the
[EleksTube IPS Classic](https://elekstube.com/products/elekstube-ips-classic) clock, plus a
small Python toolkit for creating your own.

![One digit from each set](docs/gallery.png)

Each set is a folder of `0.bmp` to `9.bmp`, plus `date.bmp` and `month.bmp` label tiles,
in the exact 135 × 240 BMP format the clock expects. Download a folder, upload it, done.

## Contents

- [The sets](#the-sets)
- [Putting a set on your clock](#putting-a-set-on-your-clock)
- [Making your own](#making-your-own)
- [Image format](#image-format)

## The sets

| Set | Style |
|-----|-------|
| [`80s-memphis`](#80s-memphis) | Yellow geometric digits, Memphis-design confetti |
| [`80s-sunset-stripes`](#80s-sunset-stripes) | Italic digits filled with sunset stripes |
| [`90s-slime`](#90s-slime) | Dripping green slime |
| [`arcade-pixel-score`](#arcade-pixel-score) | Pixel score digits with arcade sprites |
| [`art-deco-gilt-lacquer`](#art-deco-gilt-lacquer) | Raised gold deco digits on black lacquer |
| [`christmas-reindeer`](#christmas-reindeer) | Knitted jumper with a reindeer band |
| [`dos-text-mode`](#dos-text-mode) | Blue text-mode window |
| [`graffiti-brick-piece`](#graffiti-brick-piece) | Spray-painted bubble piece on a brick wall |
| [`graffiti-chrome-throwup`](#graffiti-chrome-throwup) | Chrome bubble throw-up on a night-time concrete wall |
| [`graffiti-shutter-tag`](#graffiti-shutter-tag) | Dripping fluorescent tag on a roller shutter |
| [`graffiti-stencil`](#graffiti-stencil) | Two-colour spray stencil on concrete |
| [`hanko-tall-seal`](#hanko-tall-seal) | Vermilion Japanese seal stamp on washi paper |
| [`lcd-blue-backlit`](#lcd-blue-backlit) | Ice-blue 7-segment LCD |
| [`lcd-dot-matrix-green`](#lcd-dot-matrix-green) | Green 5 × 7 dot matrix |
| [`nixie-aluminium-panel`](#nixie-aluminium-panel) | Nixie tube in a brushed aluminium panel |
| [`nixie-tube`](#nixie-tube) | Nixie tube with binary neon lamps |
| [`split-flap`](#split-flap) | Mechanical flip-clock cards |
| [`sumi-ink`](#sumi-ink) | Brush-ink digits on washi paper with a red seal |
| [`vaporwave-glitch`](#vaporwave-glitch) | RGB-split VHS glitch |
| [`vaporwave-window`](#vaporwave-window) | Pastel 90s desktop window |

A note on dark and bright sets: the IPS Classic shows each panel through a reflective
prism. Black areas vanish, so digits on a dark background seem to float. Bright,
full-bleed sets (`graffiti-brick-piece`, `graffiti-stencil`, `hanko-tall-seal`,
`nixie-aluminium-panel`, `sumi-ink`, `vaporwave-window`) show the whole panel rectangle instead.

### 80s-memphis

Yellow geometric digits with a hatched teal shadow, among Memphis-design confetti shapes on black.

![80s-memphis](docs/previews/80s-memphis.png)

### 80s-sunset-stripes

Italic digits filled with yellow-to-purple sunset stripes and a cream outline. The rainbow
band behind them lines up from tube to tube.

![80s-sunset-stripes](docs/previews/80s-sunset-stripes.png)

### 90s-slime

Glossy green dripping slime digits and a slime puddle along the bottom, on dark purple.

![90s-slime](docs/previews/90s-slime.png)

### arcade-pixel-score

Chunky yellow-to-orange pixel score digits on a grid that lines up across tubes. Below each
digit is a pellet row with a chomper or a ghost.

![arcade-pixel-score](docs/previews/arcade-pixel-score.png)

### art-deco-gilt-lacquer

Tall Didone digits in raised, polished gold on black lacquer, inside a stepped gilt frame
with sunburst fans above and below.

![art-deco-gilt-lacquer](docs/previews/art-deco-gilt-lacquer.png)

### christmas-reindeer

Green knitted jumper with a red reindeer band and a zig-zag hem, red digits outlined in
white, and red felt patches for date and month.

![christmas-reindeer](docs/previews/christmas-reindeer.png)

### dos-text-mode

Blue text-mode window with a double-line border, menu and "F1 Help" bars, and white-to-cyan
block-character digits with a drop shadow, on a dark dotted desktop.

![dos-text-mode](docs/previews/dos-text-mode.png)

### graffiti-brick-piece

A spray-painted bubble piece on a red brick wall: a yellow-to-pink fade with a black outline,
a purple 3D block, a white outer line, highlights and paint drips. Bright, full-bleed.

![graffiti-brick-piece](docs/previews/graffiti-brick-piece.png)

### graffiti-chrome-throwup

Chrome bubble digits with a black outline over a purple cloud and drips, on a dark concrete
wall lit from above.

![graffiti-chrome-throwup](docs/previews/graffiti-chrome-throwup.png)

### graffiti-shutter-tag

A fast italic tag in fluorescent yellow and hot pink, with long paint runs, on a dark
ribbed roller shutter.

![graffiti-shutter-tag](docs/previews/graffiti-shutter-tag.png)

### graffiti-stencil

Black stencil digits with bridges, sprayed over an offset red layer on pale concrete with
painted-out patches. Bright, full-bleed.

![graffiti-stencil](docs/previews/graffiti-stencil.png)

### hanko-tall-seal

A tall vermilion seal stamped on cream washi paper, with the kanji numeral and the digit
carved out of it (日 and 月 on the date and month tiles). Each tube's seal is tilted slightly,
as if stamped by hand. Bright, full-bleed.

![hanko-tall-seal](docs/previews/hanko-tall-seal.png)

### lcd-blue-backlit

Ice-blue glowing 7-segment digits with faint unlit segments on black, and 14-segment DATE and MONTH.

![lcd-blue-backlit](docs/previews/lcd-blue-backlit.png)

### lcd-dot-matrix-green

Glowing green 5 × 7 dot-matrix digits with dim unlit dots on black.

![lcd-dot-matrix-green](docs/previews/lcd-dot-matrix-green.png)

### nixie-aluminium-panel

A Nixie tube behind a recessed window in a brushed aluminium panel. Engraved 8-4-2-1
weights, orange neon lamps and black toggles show the digit in binary. Bright, full-bleed.

![nixie-aluminium-panel](docs/previews/nixie-aluminium-panel.png)

### nixie-tube

A glowing orange IN-14-style Nixie numeral with the unlit cathodes behind it, over 8-4-2-1
neon lamps and chrome toggles that show the digit in binary, on black.

![nixie-tube](docs/previews/nixie-tube.png)

### split-flap

Off-white digits on charcoal flip-clock cards, split across the middle by a hinge with
metal pins, on black.

![split-flap](docs/previews/split-flap.png)

### sumi-ink

Rough-edged black ink digits on cream washi paper, over a faint brushed ensō circle, with a
red seal in the corner carved with the Japanese numeral (日 and 月 on the date and month
tiles). Bright, full-bleed.

![sumi-ink](docs/previews/sumi-ink.png)

### vaporwave-glitch

RGB-split glitch digits over a pink-and-purple gradient.

![vaporwave-glitch](docs/previews/vaporwave-glitch.png)

### vaporwave-window

A pastel 90s desktop window titled `3.exe` (and so on), with the Japanese numeral below.
Date and month are `date.exe` and `month.exe` windows with 日 and 月.

![vaporwave-window](docs/previews/vaporwave-window.png)

## Putting a set on your clock

You need EleksTube's own upload tool (`EleksTube IPS.exe`, Windows only), which comes from
EleksTube. It isn't included here. The clock connects over USB through a CH340 serial chip,
so install the CH340 driver if no COM port shows up.

1. Back up the tool's `img/` folder.
2. Copy the set's `.bmp` files into `img/`. Copy only the BMPs: the tool packs every file in
   that folder.
3. Run `EleksTube IPS.exe`, choose the custom option, compile, select the COM port and upload.

If you run the [EleksTubeHAX](https://github.com/koshisan/EleksTubeHAX) custom firmware
instead, it uses the same 135 × 240, 24-bit images.

## Making your own

You need Python 3 with Pillow and numpy:

```bash
pip install -r requirements.txt
```

### From your own artwork

Draw each digit in any editor at 135 × 240 (or any 9:16 size), export PNGs, then convert:

```bash
python3 tools/ips_bmp.py my-zero.png sets/my-set/0.bmp
```

Then check the folder:

```bash
python3 tools/clockkit.py check sets/my-set
```

To make a preview sheet like the ones above, in `docs/previews/my-set.png`:

```bash
python3 tools/clockkit.py sheets sets/my-set
```

### With code

`tools/clockkit.py` draws whole sets from a *theme*: a Python file with a function that
draws one tile at 4× size (540 × 960) and gets downscaled for smooth edges. The kit has
helpers for fitting digits, gradients, glows, outlines, scanlines and so on, and it draws
the DATE and MONTH tiles in the same style as the digits.

[`tools/themes/vaporwave.py`](tools/themes/vaporwave.py) is a worked example. Its options
C and D became `vaporwave-window` and `vaporwave-glitch`.

```bash
python3 tools/clockkit.py render tools/themes/vaporwave.py           # every option
python3 tools/clockkit.py save drafts/vaporwave/C-aesthetic-window sets/my-set
```

`render` writes each option to `drafts/<theme>/<option>/`, with an overview of every tile
and six-tube mock-ups of the clock showing a time and a date in `drafts/<theme>/previews/`.

Fonts: the named fonts in `FONTS` at the top of `tools/clockkit.py` point at fonts
installed on a Linux machine. Change them to fonts on your system, or pass any `.ttf` or
`.otf` path. `python3 tools/clockkit.py fonts <name-or-path>` renders a test sheet, which
shows up missing glyphs and demo fonts that watermark their digits.

### With Claude Code

This repo includes a [Claude Code](https://claude.com/claude-code) skill,
[`.claude/skills/clock-images`](.claude/skills/clock-images/SKILL.md). Open the repo in
Claude Code and ask for a theme, for example "make me some synthwave clock images". It
writes a theme file, renders several different drafts, shows you previews, and saves the
one you pick to `sets/`.

## Image format

Every image is a 135 × 240 Windows BMP, 24-bit, uncompressed, bottom-up, exactly
98,042 bytes. `tools/ips_bmp.py` writes this format byte-for-byte as EleksTube's own images
do, including their unusual 108-byte header. [AGENTS.md](AGENTS.md) has the full details
and notes on how the vendor tool packs and uploads the images.
