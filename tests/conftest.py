import os
import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

# Tests never download our released models (sefer_ocr/weights.py).
os.environ.setdefault("SEFER_OCR_DOWNLOAD", "off")

TEXT = ["The Temple courtyard was surrounded by a wall.",
        "Its gates faced the four directions of the world,",
        "and every gate had chambers on both sides of it.",
        "The priests entered from the east in the morning."]


def _font(size):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def make_page(path: Path, n: int):
    """A synthetic English page (no book content in the repository)."""
    im = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(im)
    f = _font(34)
    d.text((150, 120), f"Chapter {n}", font=_font(52), fill="black")
    y = 260
    for _ in range(3):
        for line in TEXT:
            d.text((150, y), line, font=f, fill="black")
            y += 52
        y += 40
    im.save(path)


needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
