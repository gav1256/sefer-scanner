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


def run(cmd, **kw) -> subprocess.CompletedProcess:
    """subprocess.run for tesseract and its training tools. On Windows the
    program is started without a console window: from a windowed app each
    call would otherwise flash one (30-50 a page)."""
    if sys.platform == "win32":
        kw.setdefault("creationflags", 0x08000000)   # CREATE_NO_WINDOW
    return subprocess.run(cmd, **kw)


def imwrite(path, img) -> bool:
    """cv2.imwrite that also works when the path has non-ASCII letters (a
    work folder named after a Hebrew book, a user name): OpenCV on Windows
    cannot open such a path and returns False without a word. The image is
    encoded in memory and written with Python's own file calls."""
    import cv2
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if not ok:
        return False
    Path(path).write_bytes(buf.tobytes())
    return True


def imread(path, flags: int | None = None):
    """cv2.imread for any path (see imwrite); None when the file is missing
    or is not an image, as cv2.imread."""
    import cv2
    import numpy as np
    try:
        data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR if flags is None else flags)


def write_text(path, text: str) -> None:
    """Write a text file whole or not at all: to a file beside it, then
    moved over the old one, so a crash or power cut in the middle leaves the
    old file, not half of a new one (the next run would stop at it)."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def write_json(path, data, indent: int | None = 1) -> None:
    """A layout (or other JSON) file, written whole or not at all."""
    write_text(path, json.dumps(data, ensure_ascii=False, indent=indent))
