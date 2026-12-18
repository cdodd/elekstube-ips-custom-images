# EleksTube IPS custom clock images

Custom digit images for the [EleksTube IPS Classic](https://elekstube.com/products/elekstube-ips-classic)
clock, and a small Python toolkit (`tools/`) for generating new sets. Shared publicly on
GitHub: `README.md` is the front page, with a gallery of every set.

**To make a new image set, use the `clock-images` skill** (`.claude/skills/clock-images/SKILL.md`).

## Layout

| Path | What it is |
|------|------------|
| `sets/<name>/` | Finished image sets: `0.bmp` to `9.bmp` plus `date.bmp` and `month.bmp` (label tiles: "DATE" with an arrow pointing right, "MONTH" with an arrow pointing left; in date mode the six tubes read month, month, `month.bmp`, `date.bmp`, day, day, so each arrow points at its digits). Names are lowercase kebab-case, grouped by prefix (`80s-`, `90s-`, `christmas-`, `lcd-`, `nixie-`, `vaporwave-`, …). Only BMPs belong here. |
| `docs/previews/<name>.png` | Demo sheet of every tile in a set, shown in the README. Written by `clockkit.py save`, or `clockkit.py sheets`. |
| `docs/gallery.png` | One tile from each set, at the top of the README. Rebuilt by `clockkit.py save` and `sheets`; the order is `GALLERY_ORDER` in `clockkit.py`. |
| `README.md` | Front page: gallery, one section per set (heading, one-line description, demo sheet), upload steps, how to make your own |
| `CLAUDE.md` | One line, `@AGENTS.md`, so Claude Code versions that only read CLAUDE.md pick up this file. Keep instructions here in AGENTS.md. |
| `tools/clockkit.py` | Toolkit and CLI: `render` a theme to drafts, `save` a draft to `sets/` (also writes its README preview and rebuilds the gallery), `check` a folder's format, `sheets` to rebuild the README images, `fonts` to test-render fonts |
| `tools/themes/vaporwave.py` | The worked example. Its options C and D are `sets/vaporwave-window` and `sets/vaporwave-glitch` (re-rendering reproduces them byte-for-byte). |
| `tools/themes/*.py` | The theme behind every set, plus options that weren't saved (`art_deco`, `cosmos`). Each docstring lists its saved sets, and re-rendering reproduces every set byte-for-byte. New themes go here too. |
| `tools/ips_bmp.py` | Writes the exact BMP format below (`save_ips_bmp(image_or_path, dst)`) |
| `drafts/<theme>/<option>/` | Generated draft sets with previews in `drafts/<theme>/previews/`. Git-ignored, not shared. |
| `requirements.txt` | Pillow, numpy, scipy (optional) |

Not in the repo, on purpose:
- **Fonts.** No font files are shipped. `FONTS` in `clockkit.py` names fonts installed on
  the author's Linux machine (URW base35, DejaVu, Noto CJK, Fira Sans and Roboto in
  `~/.fonts`). Themes may use any installed `.ttf`/`.otf` path. `art_deco.py` and
  `retro_computer.py` options Q–T (which include the two Nixie sets) load OFL Google Fonts
  from a `tools/fonts/` folder that isn't in the repo, so they need those fonts downloaded first.
- **The vendor upload tool** (`EleksTube IPS.exe`) and the vendor's own images. Users get
  the tool from EleksTube. How it works is documented below.

### Adding a set

1. Save it: `python3 tools/clockkit.py save drafts/<theme>/<option> sets/<name>`.
2. `save` writes `docs/previews/<name>.png` and rebuilds `gallery.png` (a set not in
   `GALLERY_ORDER` goes at the end; add the new name where it contrasts with its neighbours,
   then rerun `python3 tools/clockkit.py sheets`). If you change a set's files afterwards, or
   make one without `save`, run `python3 tools/clockkit.py sheets sets/<name>`.
3. Add the set to `README.md`: a row in "The sets" table (alphabetical) and a section with a
   `###` heading, a one- or two-sentence description and the demo sheet. Mention it under
   the dark/bright note if it has a bright full-bleed background.

## Required image format

Every image has exactly this format. Match it:

- **Size:** 135 × 240 pixels, portrait (the IPS panel is 135×240)
- **Format:** Windows BMP, **24-bit RGB**, uncompressed (`BI_RGB`), no palette, no alpha
- **Row order:** bottom-up (positive height), pixels stored as BGR
- **Row stride:** 408 bytes (405 bytes of pixels plus 3 bytes of padding)
- **Header:** 14-byte file header plus a 108-byte BITMAPV4-sized info header, so pixel data starts at offset 122. Colour space is `sRGB` and resolution is 11811 px/m (300 DPI).
- **File size:** exactly **98,042 bytes**. This is a quick sanity check.
- **Names:** `0.bmp` … `9.bmp`, and optionally `date.bmp` and `month.bmp` (lowercase)

`file` reports a correct image as:
`PC bitmap, Windows 95/NT4 and newer format, 135 x 240 x 24, cbSize 98042, bits offset 122`

Notes:
- The 108-byte header is non-standard. It has the colour-space fields but no colour masks,
  and `BGRs` sits at offset 54. A plain 40-byte BITMAPINFOHEADER 24-bit BMP (for example
  ImageMagick `BMP3:` or a Pillow default save, 97,974 bytes) is the same pixel format and
  will probably work, but it has **not** been tested on the clock. To be safe, use the
  converter below. It reproduces the vendor's original images byte-for-byte.
- The upload tool does **not** resize images. Make them 135×240 before uploading.

The [EleksTubeHAX](https://github.com/koshisan/EleksTubeHAX) custom firmware states the
same requirement ("135x240 pixels, 24bit RGB", stored in SPIFFS as `N.bmp`).

### Writing the format

Use `tools/ips_bmp.py`: `python3 tools/ips_bmp.py in.png out.bmp`, or `save_ips_bmp()`
from Python. It resizes to 135×240 if needed (a stretch, so crop to 9:16 first).
`python3 tools/clockkit.py check <folder>` checks a set.

## How the vendor upload tool works

The tool (`EleksTube IPS.exe`, Qt5, Windows only) isn't in this repo. These steps come from
the strings in the executable. Paths are relative to the tool's folder.

1. **Convert (optional, "to BMP" button):** `tools/nconvert.exe -out bmp -o img/%.bmp <chosen folder>/*.jpg`.
   It turns JPGs named `0.jpg`, `1.jpg`, … into BMPs in `img/`, without resizing.
2. **Compile:** `esptool/mkspiffs.exe -c img -b 4096 -p 256 -s 2031616 IPSimages/custom.bin`.
   It packs everything in `img/` into a 2,031,616-byte (1.9 MiB) SPIFFS image.
   Files are stored as `/0.bmp`, `/month.bmp`, and so on.
3. **Upload:** `esptool/esptool.exe --chip esp32 --port <COM> --baud 921600 write_flash -z <addr> IPSimages/<name>.bin`.
   The binary contains two flash addresses, `0x00210000` and `0x0022c000`. It isn't confirmed
   which one is used when. Let the tool choose.

The tool also ships prebuilt SPIFFS images for its built-in gallery (`IPSimages/1.bin` to
`23.bin`) and the CH340 USB-serial driver. The clock is an ESP32 that connects over USB
through a CH340 chip (install the driver if no COM port shows up).

To upload a set: back up the tool's `img/` folder, copy the set's BMPs into it (only BMPs:
`mkspiffs` packs every file in that folder), then compile and upload in the tool. The 12
images total about 1.18 MB, well within the 1.9 MiB SPIFFS image.
