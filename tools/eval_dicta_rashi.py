"""Score the whole pipeline (line finding, streams, OCR) on Dicta's DictaRashi
test set: 14 real pages of books printed in Rashi script, 1,120 lines
transcribed by experts (https://github.com/Dicta-Israel-Center-for-Text-Analysis/dicta_ocr,
CC BY-NC 4.0). The pages are downloaded into a cache folder at run time and
never committed here.

    python tools/eval_dicta_rashi.py [--work DIR] [extract options, e.g. --hebrew-model stock]

Each ground-truth line is compared with the extracted line pieces whose
centre lies in its box (read right to left), with Dicta's 'letters'
normalisation (Hebrew letters, digits and spaces). Reference points: the
DictaRashi model alone, on Dicta's own line boxes: 0.63% CER; heb_rivok
alone: 5.8%; stock heb: 35%.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sefer_ocr.cli import main as cli_main  # noqa: E402
from sefer_ocr.rashi import cache_dir  # noqa: E402

REPO = ("https://raw.githubusercontent.com/Dicta-Israel-Center-for-Text-Analysis/dicta_ocr/"
        "fc3b92ca07a8703b2726a63600afc71d8ba2525d/")
NIKUD = re.compile("[֑-ׇ]")
CONTROL = re.compile("[​-‏‪-‮﻿]")


def fetch(rel: str, dst: Path) -> Path:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(REPO + rel, timeout=120) as r:
            dst.write_bytes(r.read())
    return dst


def test_set() -> tuple[list[dict], list[Path]]:
    d = cache_dir().parent / "dicta-rashi-test"
    sums = fetch("SHA256SUMS", d / "SHA256SUMS").read_text().split("\n")
    lines = json.loads(fetch("test-set/lines.json", d / "lines.json").read_text(encoding="utf-8"))
    imgs = []
    for row in sums:
        if not row.endswith(".png"):
            continue
        sha, rel = row.split()
        p = fetch(rel, d / Path(rel).name)
        if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            p.unlink()
            raise SystemExit(f"{p.name}: checksum mismatch, run again")
        imgs.append(p)
    return [l for l in lines if l["body"]], imgs


def norm(s: str) -> str:
    s = CONTROL.sub("", NIKUD.sub("", unicodedata.normalize("NFC", s)))
    return " ".join(re.sub("[^א-ת0-9 ]", " ", s).split())


def lev(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main(argv: list[str]) -> None:
    work = Path(argv[argv.index("--work") + 1]) if "--work" in argv else cache_dir().parent / "dicta-rashi-work"
    if "--work" in argv:
        i = argv.index("--work")
        argv = argv[:i] + argv[i + 2:]
    gt, imgs = test_set()
    cli_main(["extract", "-o", str(work), "--source", "Hebrew", "--target", "English", *argv,
              *map(str, imgs)])
    err = n = 0
    per = {}
    for img in sorted({g["image"] for g in gt}):
        lay = json.loads((work / "layout" / (Path(img).stem + ".json")).read_text(encoding="utf-8"))
        pieces = [l for s in lay["segments"] for l in s["lines"]]
        e2 = n2 = 0
        for g in (g for g in gt if g["image"] == img):
            x, y, w, h = g["bbox"]
            got = sorted((p for p in pieces if y <= (p["bbox"][1] + p["bbox"][3]) / 2 <= y + h
                          and min(x + w, p["bbox"][2]) - max(x, p["bbox"][0]) > 0),
                         key=lambda p: -p["bbox"][2])
            ref, hyp = norm(g["text"]), norm(" ".join(p.get("text") or "" for p in got))
            e2 += lev(ref, hyp)
            n2 += len(ref)
        per[img] = round(100 * e2 / max(1, n2), 2)
        err, n = err + e2, n + n2
    print(json.dumps({"CER": round(100 * err / n, 2), "pages": per}))


if __name__ == "__main__":
    main(sys.argv[1:])
