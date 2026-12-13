"""Score the whole pipeline (line finding, streams, OCR) on Dicta's DictaRashi
test set: 14 real pages of books printed in Rashi script, 1,120 lines
transcribed by experts (https://github.com/Dicta-Israel-Center-for-Text-Analysis/dicta_ocr,
CC BY-NC 4.0). The pages are downloaded into a cache folder at run time and
never committed here.

    python tools/eval_dicta_rashi.py [--work DIR] [extract options, e.g. --hebrew-model stock]

Ground-truth lines and extracted pieces that cover each other are
compared as groups (see score_page), read in rows right to left, with
Dicta's 'letters' normalisation (Hebrew letters, digits and spaces). Reference points: the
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
    sums = fetch("SHA256SUMS", d / "SHA256SUMS").read_text(encoding="utf-8").split("\n")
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


def _rows(boxes: list[list[int]]) -> list[int]:
    """Indexes of boxes (x0, y0, x1, y1) in reading order: in rows, right to left."""
    rows: list[list[int]] = []
    for i in sorted(range(len(boxes)), key=lambda i: boxes[i][1]):
        b = boxes[i]
        for row in rows:
            r = boxes[row[0]]
            if min(r[3], b[3]) - max(r[1], b[1]) > 0.5 * min(r[3] - r[1], b[3] - b[1]):
                row.append(i)
                break
        else:
            rows.append([i])
    return [i for row in rows for i in sorted(row, key=lambda i: -boxes[i][2])]


def score_page(gt: list[dict], pieces: list[dict]) -> tuple[int, int]:
    """Edit distance and reference length for one page. Ground-truth lines
    and extracted pieces that cover each other (at least half of the smaller
    box) are compared as one group, so a printed row that Dicta cut in two
    and we read whole (or the other way round) costs nothing; a piece that
    covers nothing that much goes to the line it overlaps most (Dicta's boxes
    come from tesseract's layout and are generous: one can reach into the
    next line's piece)."""
    gb = [[g["bbox"][0], g["bbox"][1], g["bbox"][0] + g["bbox"][2], g["bbox"][1] + g["bbox"][3]] for g in gt]
    parent = list(range(len(gt) + len(pieces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def area(b):
        return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    def ov(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    for j, p in enumerate(pieces):
        pb = p["bbox"]
        links = [i for i, b in enumerate(gb) if ov(b, pb) > 0.5 * min(area(b), area(pb))]
        if not links:
            best = max(range(len(gb)), key=lambda i: ov(gb[i], pb), default=None)
            links = [best] if best is not None and ov(gb[best], pb) > 0 else []
        for i in links:
            parent[find(len(gt) + j)] = find(i)
    groups: dict[int, tuple[list, list]] = {}
    for i, g in enumerate(gt):
        groups.setdefault(find(i), ([], []))[0].append((gb[i], g["text"]))
    for j, p in enumerate(pieces):
        root = find(len(gt) + j)
        if root in groups:
            groups[root][1].append((p["bbox"], p.get("text") or ""))
    err = n = 0
    for refs, hyps in groups.values():
        # the pieces in the order of the lines they overlap most
        order = _rows([b for b, _ in refs])
        rank = {k: r for r, k in enumerate(order)}
        hyps.sort(key=lambda h: (rank[max(range(len(refs)), key=lambda k: ov(refs[k][0], h[0]))], -h[0][2]))
        ref = norm(" ".join(refs[k][1] for k in order))
        hyp = norm(" ".join(t for _, t in hyps))
        err += lev(ref, hyp)
        n += len(ref)
    return err, n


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
        mine = [g for g in gt if g["image"] == img]
        e2, n2 = score_page(mine, pieces)
        per[img] = round(100 * e2 / max(1, n2), 2)
        err, n = err + e2, n + n2
    print(json.dumps({"CER": round(100 * err / n, 2), "pages": per}))


if __name__ == "__main__":
    main(sys.argv[1:])
