"""Write images in the exact BMP format the EleksTube IPS clock uses.

135x240, 24-bit BGR, bottom-up, 122-byte header, 98,042 bytes per file.
Reproduces the repo's existing images byte-for-byte (see AGENTS.md).

CLI: python3 tools/ips_bmp.py in.png out.bmp
"""
import struct
import sys

import numpy as np
from PIL import Image

W, H = 135, 240


def save_ips_bmp(im, dst):
    """Save a PIL image (or path) to dst as an IPS clock BMP. Resizes if needed."""
    if not isinstance(im, Image.Image):
        im = Image.open(im)
    im = im.convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)
    a = np.asarray(im, dtype=np.uint8)[::-1, :, ::-1]          # bottom-up, BGR
    stride = (W * 3 + 3) & ~3                                   # 408
    rows = np.zeros((H, stride), dtype=np.uint8)
    rows[:, : W * 3] = a.reshape(H, W * 3)
    pixels = rows.tobytes()
    off = 14 + 108
    fh = struct.pack("<2sIHHI", b"BM", off + len(pixels), 0, 0, off)
    info = struct.pack("<IiiHHIIiiII", 108, W, H, 1, 24, 0, len(pixels), 11811, 11811, 0, 0)
    # Remaining 68 header bytes exactly as in the existing files (quirky: no colour masks)
    info += b"BGRs" + b"\0" * 48 + struct.pack("<I", 2) + b"\0" * 12
    with open(dst, "wb") as f:
        f.write(fh + info + pixels)


if __name__ == "__main__":
    save_ips_bmp(sys.argv[1], sys.argv[2])
