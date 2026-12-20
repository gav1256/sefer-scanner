"""Our own trained models, downloaded on first use.

Two small models of our own help the engine:

* "initials": the decorated-letter reader (ONNX, 2.8 MB, needs onnxruntime):
  reads the big ornamental letter that opens a chapter (sefer_ocr/initials.py);
* "layout": the page-layout detector (RT-DETRv2-r18, 80 MB, needs torch and
  transformers): finds text blocks, commentary, footnotes, headings, running
  heads, page numbers, column titles, ornaments, decorated initials, frames
  and pictures (tools/layout_model/predict.py).

The files are not in the package: they are assets of a release of this
repository (RELEASES), fetched once into the cache folder (rashi.cache_dir())
and checked against their SHA-256. SEFER_OCR_DOWNLOAD=off stops downloads
(a model already in the cache is still used).

The layout detector is fine-tuned from RT-DETRv2 (Apache-2.0,
https://github.com/lyuwenyu/RT-DETR).
"""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

from .rashi import _sha, cache_dir

# the release each model comes from, so that a better letter reader does not
# make everyone download the layout detector again
RELEASES = {"initials": "models-v2", "layout": "models-v1"}
BASE = "https://github.com/gav1256/sefer-scanner/releases/download/"

# model -> {asset name: (file name in the model's folder, SHA-256)}
MODELS: dict[str, dict[str, tuple[str, str]]] = {
    "initials": {
        "initials.onnx": ("initials.onnx", "9166d6c44acae24aadae66fd1580174d4db44294875b7e407cb734ade081c04b"),
        "initials.meta.json": ("initials.meta.json",
                               "7bc994d3778d47bfca9300d1b294d98d62b5c1b543f00b7af5d47d21257946d3"),
    },
    "layout": {
        "layout_config.json": ("config.json", "73d284a0de1f6e3f035dc1f7aa1f2582806b11158fd96d0df8ea5d04aca5ef02"),
        "layout_preprocessor_config.json": ("preprocessor_config.json",
                                            "6bdf6cf6bb7ecbe08b3da6bd2a6df4d7838d94834cffa77fefccdc355abe6f42"),
        "layout_model.safetensors": ("model.safetensors",
                                     "aad7292e62105ef6ed060e85a1542d55eb49749ce834b7a7f55a3f62fa1269dd"),
    },
}
SIZES = {"initials": "2.8 MB", "layout": "80 MB"}


def folder(name: str) -> Path:
    """Where the model's files are kept (whether or not they are there yet)."""
    return cache_dir() / RELEASES[name] / name


def present(name: str) -> bool:
    d = folder(name)
    return all((d / f).exists() for f, _ in MODELS[name].values())


def ensure(name: str, quiet: bool = False) -> Path | None:
    """The folder holding model `name`'s files, downloading what is missing
    or does not match its SHA-256. None when downloads are off and the files
    are not there; a failed download raises."""
    files = MODELS[name]
    d = folder(name)
    todo = [(a, f, h) for a, (f, h) in files.items() if not ((d / f).exists() and _sha(d / f) == h)]
    if not todo:
        return d
    if os.environ.get("SEFER_OCR_DOWNLOAD", "").lower() in ("off", "0", "no"):
        return None
    d.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(f"downloading the {name} model ({SIZES[name]}, {RELEASES[name]}) to {d}", file=sys.stderr, flush=True)
    for asset, fname, want in todo:
        tmp = d / f"{fname}.{os.getpid()}.part"
        with urllib.request.urlopen(f"{BASE}{RELEASES[name]}/{asset}", timeout=300) as r, open(tmp, "wb") as out:
            while chunk := r.read(1 << 20):
                out.write(chunk)
        got = _sha(tmp)
        if got != want:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"{asset} download is corrupt (sha256 {got}, expected {want})")
        tmp.replace(d / fname)
    return d


def try_ensure(name: str) -> Path | None:
    """ensure(), but None instead of an error (offline, blocked, ...)."""
    try:
        return ensure(name)
    except Exception as e:  # noqa: BLE001 - a missing optional model must not stop a book
        print(f"note: the {name} model could not be downloaded ({type(e).__name__}: {e}); not used",
              file=sys.stderr, flush=True)
        return None
