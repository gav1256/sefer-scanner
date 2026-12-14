"""File and process helpers shared by the readers: fast PNG saves, image
files on paths with non-ASCII letters, layout files written whole or not
at all, and tesseract started without a console window on Windows."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

# zlib level for PNG files. Pillow's default (6) takes 0.85 s for one
# 1700x2400 page, level 1 0.24 s for a file 1% larger; the pixels are the same.
PNG_LEVEL = 1
# crops written only for tesseract to read once and then deleted
TEMP_PNG_LEVEL = 0


def save_png(im, path, temp: bool = False) -> None:
    """Save a Pillow image as PNG quickly (same pixels as a plain save).
    temp=True: a file read once and thrown away, not compressed at all."""
    im.save(path, format="PNG", compress_level=TEMP_PNG_LEVEL if temp else PNG_LEVEL)
