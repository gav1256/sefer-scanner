"""Score the reading of books in other alphabets on real scans with known text.

    python tools/eval_alphabets.py                         # every language, the engine as it is
    python tools/eval_alphabets.py --languages French,Latin
    python tools/eval_alphabets.py --raw fra --tessdata-dir DIR   # tesseract alone, one model
    python tools/eval_alphabets.py --source auto           # the book's alphabet found by the engine
    python tools/eval_alphabets.py --scripts               # the page's script, as alphabets.page_script finds it

The sets (tools/alphabets_manifest.json) are public ground truth made by
others, fetched at run time from each repository at a pinned commit into
the cache (checked by SHA-256), never committed:

* French and Latin: NuBIS-OCR (Sorbonne library, 1643-1989 prints, CC BY 4.0),
  whole pages with ALTO line boxes;
* German, Italian, Spanish: the FoNDUE ground truth (19th-20th c. prints,
  transcriptions CC BY 4.0), whole pages with ALTO line boxes;
* Ancient Greek: the ancientgreekocr.org test pages (five pages, text only);
* Arabic: OpenITI's gold-standard lines (CC BY-NC-SA 4.0) of four books,
  30 consecutive lines of each set one under the other as a page;
* Russian (before 1918): the Iskra newspaper (1900-1905) word images
  (Apache-2.0), set in rows as pages.

A page with line boxes is scored like tools/eval_dicta_rashi.py: the lines of
the truth and the lines read that cover each other are compared as groups,
so reading order between columns and lines cut differently cost nothing;
truth lines nothing was read on count in full. A page with text only is
scored on its whole text in reading order. Text is compared after Unicode
NFKC, one kind of quote and dash, hyphens at line ends joined, and spaces
folded; "letters CER" also drops accents and other marks.
Prints one JSON object: per language CER, letters CER, pages, seconds a page.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sefer_ocr.rashi import cache_dir  # noqa: E402

MANIFEST = Path(__file__).with_name("alphabets_manifest.json")
RAW = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"
WORDS_PER_PAGE = 60
WORD_PAGES = 5


# ---------------------------------------------------------------- fetching

def data_dir() -> Path:
    return cache_dir().parent / "alphabets-eval"


def fetch(repo: str, commit: str, path: str, sha: str) -> Path:
    dst = data_dir() / "files" / repo.replace("/", "_") / path
    if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() == sha:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = RAW.format(repo=repo, commit=commit, path=urllib.parse.quote(path))
    with urllib.request.urlopen(url, timeout=180) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit(f"{repo}/{path}: checksum mismatch")
    dst.write_bytes(data)
    return dst


# ---------------------------------------------------------------- truth

def alto_lines(xml: Path) -> list[dict]:
    """Text lines of an ALTO file: [{"bbox": [x, y, w, h], "text"}]."""
    out = []
    root = ET.parse(xml).getroot()
    for el in root.iter():
        if not el.tag.endswith("}TextLine") and el.tag != "TextLine":
            continue
        words = [s.get("CONTENT", "") for s in el if s.tag.endswith("String")]
        text = " ".join(w for w in words if w).strip()
        try:
            box = [int(float(el.get(k))) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT")]
        except (TypeError, ValueError):
            continue
        if text:
            out.append({"bbox": box, "text": text})
    return out


def _collage(crops: list, rtl: bool, width: int = 1800, row_gap: int = 0, word_gap: int = 30):
    """Crops (PIL images, their text) set in rows on a white page, as a
    line of type is set: [{"bbox", "text"}] and the page."""
    from PIL import Image
    rows, row, x = [], [], 0
    for im, t in crops:
        if row and x + im.width > width:
            rows.append(row)
            row, x = [], 0
        row.append((im, t))
        x += im.width + word_gap
    if row:
        rows.append(row)
    margin = 80
    hs = [max(im.height for im, _ in r) for r in rows]
    H = 2 * margin + sum(h + row_gap for h in hs)
    W = 2 * margin + max(sum(im.width + word_gap for im, _ in r) for r in rows)
    page = Image.new("L", (W, H), 255)
    lines, y = [], margin
    for r, h in zip(rows, hs):
        x = margin if not rtl else W - margin
        for im, t in r:
            if rtl:
                x -= im.width
            page.paste(im.convert("L"), (x, y + (h - im.height) // 2))
            lines.append({"bbox": [x, y + (h - im.height) // 2, im.width, im.height], "text": t})
            x += (im.width + word_gap) if not rtl else -word_gap
        y += h + row_gap
    return page, lines


def test_pages(languages: list[str] | None) -> list[dict]:
    """[{"language", "name", "image": Path, "lines": [...] or None, "text": str or None}]"""
    sets = json.loads(MANIFEST.read_text(encoding="utf-8"))["sets"]
    out = []
    made = data_dir() / "pages"
    made.mkdir(parents=True, exist_ok=True)
    for s in sets:
        if languages and s["language"] not in languages:
            continue
        if s["format"] in ("alto", "text"):
            img = fetch(s["repo"], s["commit"], s["image"], s["image_sha256"])
            gt = fetch(s["repo"], s["commit"], s["gt"], s["gt_sha256"])
            page = {"language": s["language"], "name": s["name"], "image": img}
            if s["format"] == "alto":
                page["lines"] = alto_lines(gt)
            else:
                page["text"] = gt.read_text(encoding="utf-8")
            out.append(page)
        elif s["format"] == "lines":
            from PIL import Image
            for grp in s["pages"]:
                crops = []
                for ln in grp["lines"]:
                    im = Image.open(fetch(s["repo"], s["commit"], ln["image"], ln["image_sha256"]))
                    t = fetch(s["repo"], s["commit"], ln["gt"], ln["gt_sha256"]).read_text(encoding="utf-8").strip()
                    crops.append((im, t))
                # one line to a row, as printed
                page, lines = _collage(crops, rtl=True, width=1, row_gap=8)
                p = made / f"{s['name']}-{grp['name']}.png"
                page.save(p)
                out.append({"language": s["language"], "name": grp["name"], "image": p, "lines": lines})
        elif s["format"] == "tesstrain-zip":
            from PIL import Image
            z = zipfile.ZipFile(fetch(s["repo"], s["commit"], s["zip"], s["zip_sha256"]))
            names = sorted(n for n in z.namelist() if n.endswith(".gt.txt") and "/._" not in n and "__MACOSX" not in n)
            pairs = []
            for n in names:
                img = n[:-7] + ".png"
                t = z.read(n).decode("utf-8").strip()
                if img in z.namelist() and t:
                    pairs.append((img, t))
            random.Random(16).shuffle(pairs)
            for k in range(WORD_PAGES):
                part = pairs[k * WORDS_PER_PAGE:(k + 1) * WORDS_PER_PAGE]
                crops = [(Image.open(io.BytesIO(z.read(i))), t) for i, t in part]
                page, lines = _collage(crops, rtl=False, row_gap=12)
                p = made / f"{s['name']}-{k + 1}.png"
                page.save(p)
                out.append({"language": s["language"], "name": f"{s['name']}-{k + 1}", "image": p, "lines": lines})
    return out


# ---------------------------------------------------------------- scoring

QUOTES = str.maketrans({c: "'" for c in "‘’‚‛′`´"} | {c: '"' for c in "“”„‟″«»"} |
                       {c: "-" for c in "‐‑‒–—―¬⸗"})


def norm(s: str, letters: bool = False) -> str:
    s = unicodedata.normalize("NFKC", s).translate(QUOTES)
    s = re.sub(r"[​-‏‪-‮﻿]", "", s)
    if letters:
        s = "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.category(c).startswith("M"))
        s = unicodedata.normalize("NFC", s)
    s = re.sub(r"\s+([;:!?,.)\]\"])", r"\1", s)
    s = re.sub(r"([(\[])\s+", r"\1", s)
    return " ".join(s.split())


def join_lines(lines: list[str]) -> str:
    """Lines as one text: a hyphen ending a line joins the word."""
    out = ""
    for ln in lines:
        ln = ln.strip().translate(QUOTES)
        if not ln:
            continue
        if out.endswith("-") and len(out) > 1 and out[-2].isalpha():
            out = out[:-1] + ln
        else:
            out = (out + " " + ln) if out else ln
    return out


def lev(a: str, b: str) -> int:
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:
        pass
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _order(boxes: list[list[int]], rtl: bool) -> list[int]:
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
    return [i for row in rows for i in sorted(row, key=lambda i: -boxes[i][2] if rtl else boxes[i][0])]


def score_boxes(gt: list[dict], pieces: list[dict], rtl: bool) -> dict:
    """Errors and length, as text and as letters, for one page: truth lines
    and lines read that cover each other are scored as one group."""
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
    res = {"err": 0, "n": 0, "lerr": 0, "ln": 0}
    for refs, hyps in groups.values():
        order = _order([b for b, _ in refs], rtl)
        hyp_order = _order([list(b) for b, _ in hyps], rtl)
        ref = join_lines([refs[k][1] for k in order])
        hyp = join_lines([hyps[k][1] for k in hyp_order])
        for key, letters in (("", False), ("l", True)):
            r, h = norm(ref, letters), norm(hyp, letters)
            res[key + "err"] += lev(r, h)
            res[key + "n"] += len(r)
    return res


def score_text(gt: str, lines: list[str]) -> dict:
    res = {}
    ref, hyp = join_lines(gt.splitlines()), join_lines(lines)
    for key, letters in (("", False), ("l", True)):
        r, h = norm(ref, letters), norm(hyp, letters)
        res[key + "err"], res[key + "n"] = lev(r, h), len(r)
    return res


# ---------------------------------------------------------------- reading

RTL = {"Arabic"}


def read_raw(img: Path, lang: str, tessdata: str | None) -> list[dict]:
    """Tesseract alone on the page (--psm 3): its lines with their boxes."""
    import csv
    cmd = ["tesseract", str(img), "-", "-l", lang, "--psm", "3"]
    if tessdata:
        cmd[3:3] = ["--tessdata-dir", tessdata]
    cmd += ["-c", "tessedit_create_tsv=1", "-c", "tessedit_create_txt=0"]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout
    lines: dict[tuple, list] = {}
    for r in csv.DictReader(io.StringIO(out), delimiter="\t", quoting=csv.QUOTE_NONE):
        if r.get("level") == "5" and (r.get("text") or "").strip():
            lines.setdefault((r["block_num"], r["par_num"], r["line_num"]), []).append(r)
    pieces = []
    for ws in lines.values():
        x0 = min(int(w["left"]) for w in ws)
        y0 = min(int(w["top"]) for w in ws)
        x1 = max(int(w["left"]) + int(w["width"]) for w in ws)
        y1 = max(int(w["top"]) + int(w["height"]) for w in ws)
        pieces.append({"bbox": [x0, y0, x1, y1], "text": " ".join(w["text"] for w in ws)})
    return pieces


def read_engine(pages: list[dict], source: str, work: Path, extra: list[str]) -> dict[str, list[dict]]:
    """The whole engine (sefer-ocr extract), one work folder per language."""
    from sefer_ocr.cli import main as cli_main
    out = {}
    imgs = [p["image"] for p in pages]
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        cli_main(["extract", "-o", str(work), "--source", source, "--target", "English", "--single-pages",
                  "--adapt", "off", *extra, *map(str, imgs)])
    for p in pages:
        lays = sorted((work / "layout").glob("*.json"))
        lay = next((json.loads(lp.read_text(encoding="utf-8")) for lp in lays
                    if json.loads(lp.read_text(encoding="utf-8")).get("source") == p["image"].name), None)
        pieces = []
        if lay:
            for sg in lay["segments"]:
                if sg.get("kind") == "skip":
                    continue
                for ln in sg["lines"]:
                    pieces.append({"bbox": ln["bbox"], "text": ln.get("text") or ""})
        out[p["name"]] = pieces
    return out


def page_order(pieces: list[dict], rtl: bool) -> list[str]:
    return [pieces[i]["text"] for i in _order([p["bbox"] for p in pieces], rtl)]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--languages", default="", help="comma separated (default: every set)")
    ap.add_argument("--raw", default=None, help="score tesseract alone with this model (e.g. fra, rus+eng)")
    ap.add_argument("--tessdata-dir", default=None)
    ap.add_argument("--source", default=None, help="the engine's --source (default: each set's language; auto: found)")
    ap.add_argument("--scripts", action="store_true", help="score alphabets.page_script on every page instead")
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--per-page", action="store_true")
    a, extra = ap.parse_known_args(argv)
    langs = [x.strip() for x in a.languages.split(",") if x.strip()] or None
    pages = test_pages(langs)
    if a.scripts:
        from sefer_ocr import alphabets
        res, ok = {}, 0
        for p in pages:
            want = alphabets.find(p["language"]).script
            t0 = time.time()
            got, conf = alphabets.page_script(p["image"])
            res[p["name"]] = {"want": want, "got": got, "conf": conf, "seconds": round(time.time() - t0, 2)}
            ok += got == want
        print(json.dumps({"right": ok, "pages": len(pages), "per_page": res}, ensure_ascii=False, indent=1))
        return
    work = a.work or data_dir() / "work"
    by_lang: dict[str, list[dict]] = {}
    for p in pages:
        by_lang.setdefault(p["language"], []).append(p)
    report, per_page = {}, {}
    for lang, ps in by_lang.items():
        rtl = lang in RTL
        t0 = time.time()
        if a.raw:
            read = {p["name"]: read_raw(p["image"], a.raw, a.tessdata_dir) for p in ps}
        else:
            w = work / re.sub(r"\W+", "_", lang + ("_" + a.source if a.source else "")).lower()
            if w.exists():
                import shutil
                shutil.rmtree(w)
            read = read_engine(ps, a.source or lang, w, extra)
        secs = (time.time() - t0) / len(ps)
        tot = {"err": 0, "n": 0, "lerr": 0, "ln": 0}
        for p in ps:
            if p.get("lines") is not None:
                r = score_boxes(p["lines"], read[p["name"]], rtl)
            else:
                r = score_text(p["text"], page_order(read[p["name"]], rtl))
            for k in tot:
                tot[k] += r[k]
            per_page[p["name"]] = round(100 * r["err"] / max(1, r["n"]), 2)
        report[lang] = {"CER": round(100 * tot["err"] / max(1, tot["n"]), 2),
                        "letters CER": round(100 * tot["lerr"] / max(1, tot["ln"]), 2),
                        "pages": len(ps), "chars": tot["n"], "seconds_per_page": round(secs, 2)}
        print(f"{lang}: {report[lang]}", file=sys.stderr, flush=True)
    out = {"languages": report}
    if a.per_page:
        out["pages"] = per_page
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
