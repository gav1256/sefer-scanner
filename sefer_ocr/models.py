"""Extra tesseract models, downloaded on first use.

`heb_rivok` (Rivok Labs, https://github.com/RivoksLab/tesseract-heb-rivok,
v2.2, CC BY-SA 4.0) is Google's tessdata_best Hebrew model fine-tuned on
old print, vowelled text and real documents. On Rivok's public benchmark of
four books printed 1872-1922 it has 2.6% character error against 11.3% for
the stock `heb` most systems install, and it reads vowel points (niqqud).
On our own evals it raised Hebrew verse word F1 on the Messianic Temple
pages from 0.957 to 0.978 and cut character error on pointed Chumash
verses in the layout corpus from 1.7% to 0.4%.

Like DictaRashi (rashi.py) the model is not shipped in this repository: it
is downloaded once from a pinned release, checked against its SHA-256 and
kept in the user's cache folder. Tesseract takes one model folder
(--tessdata-dir), so combined() makes a folder of links to the system
models, the user's own folder and the downloaded ones.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

from . import fileio
from .rashi import cache_dir, _sha

SPECS = {
    "heb_rivok": {
        "url": "https://github.com/RivoksLab/tesseract-heb-rivok/releases/download/v2.2/heb_rivok.traineddata",
        "sha256": "48119fd81f779b3644103b5726f7e08bedfd33cc7f34fa33e13d8cc13ec56d3e",
        "about": "Hebrew print model (5.7 MB, CC BY-SA 4.0, Rivok Labs)",
    },
    # tesseract's own Yiddish model (tessdata_best, Apache 2.0): reads the
    # Yiddish letters and marks (װ ױ ײ, פֿ, אַ) that the Hebrew models miss
    "yid": {
        "url": "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/"
               "e12c65a915945e4c28e237a9b52bc4a8f39a0cec/yid.traineddata",
        "sha256": "086ec92aea9c7016c74b503c3d24906381e7e57cc3f487f12e1784eb2530ba94",
        "about": "Yiddish model (3.3 MB, Apache 2.0, tesseract tessdata_best)",
    },
}
HEBREW_MODELS = ("rivok", "stock", "yiddish")


def ensure(name: str, tessdata: str | Path | None = None, spec: dict | None = None,
           fallback: str = "using the stock Hebrew model") -> Path | None:
    """The folder holding NAME.traineddata: `tessdata` if it has it, else the
    cache folder (downloading it once). None, with a note, when it cannot be
    had (no network): the caller falls back to the stock model. spec: url,
    sha256 and about of a model not in SPECS (alphabets.py)."""
    if tessdata and (Path(tessdata) / f"{name}.traineddata").exists():
        return Path(tessdata)
    spec = spec or SPECS[name]
    d = cache_dir()
    f = d / f"{name}.traineddata"
    if f.exists() and _sha(f) == spec["sha256"]:
        return d
    try:
        d.mkdir(parents=True, exist_ok=True)
        print(f"downloading the {name} {spec['about']} to {d}", flush=True)
        # a private name: two pages read at once may both download it
        tmp = f.with_suffix(f".{os.getpid()}.part")
        with urllib.request.urlopen(spec["url"], timeout=120) as r, open(tmp, "wb") as out:
            while chunk := r.read(1 << 20):
                out.write(chunk)
        if _sha(tmp) != spec["sha256"]:
            tmp.unlink(missing_ok=True)
            raise RuntimeError("download is corrupt (SHA-256 does not match)")
        tmp.replace(f)
        return d
    except Exception as e:  # noqa: BLE001 - any failure means: use the stock model
        print(f"could not get {name} ({e}); {fallback}", flush=True)
        return None


def system_tessdata() -> Path | None:
    """tesseract's own model folder, as `tesseract --list-langs` names it."""
    try:
        out = fileio.run(["tesseract", "--list-langs"], capture_output=True, text=True, timeout=30, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r'"([^"]+)"', out.stdout + out.stderr)
    return Path(m.group(1)) if m and Path(m.group(1)).is_dir() else None


def combined(folders: list[Path | None]) -> Path:
    """One model folder holding every .traineddata of `folders` (the first
    folder that has a name wins), as links, or copies where links cannot be
    made (Windows without developer mode). Kept in the cache, one per set of
    folders."""
    folders = [Path(f) for f in folders if f]
    key = hashlib.sha256("\n".join(str(f.resolve()) for f in folders).encode()).hexdigest()[:12]
    out = cache_dir().parent / f"tessdata-{key}"
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    for f in folders:
        for m in sorted(f.glob("*.traineddata")):
            if m.name in seen:
                continue
            seen.add(m.name)
            dst = out / m.name
            if dst.is_symlink() or dst.exists():
                if dst.resolve() == m.resolve() or (not dst.is_symlink() and dst.stat().st_size == m.stat().st_size):
                    continue
                dst.unlink()
            # made under a private name and moved into place, so two pages
            # read at once cannot trip over each other's half-made link
            tmp = out / f".{m.name}.{os.getpid()}"
            tmp.unlink(missing_ok=True)
            try:
                tmp.symlink_to(m.resolve())
            except OSError:
                shutil.copyfile(m, tmp)
            os.replace(tmp, dst)
    return out


def hebrew_setup(choice: str, tessdata: str | None) -> tuple[str | None, str]:
    """(model folder to pass tesseract, Hebrew model name) for --hebrew-model."""
    name = {"rivok": "heb_rivok", "yiddish": "yid"}.get(choice)
    if not name:
        return tessdata, "heb"
    d = ensure(name, tessdata)
    if d is None:
        return tessdata, "heb"
    if tessdata and Path(tessdata) == d:
        return tessdata, name
    return str(combined([Path(tessdata) if tessdata else None, system_tessdata(), d])), name
