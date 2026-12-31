"""Step 1: turn a scanned PDF (or images) into upright page images plus a
layout file listing every text segment, with its position and kind.

Kinds:
  text    -> translate
  keep    -> already in the target script (e.g. Hebrew verses); leave as is
  skip    -> noise inside photos/diagrams; leave as is
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageFilter

from . import fileio
from . import flow
from . import language
from . import mixed
from .fileio import save_png
from . import layout as L
from . import preprocess
from . import models
from . import rashi
from . import reread
from . import marks
from . import quotes
from . import doubt
from . import elements
from . import adapt as _adapt
from . import library as _library
from . import known
from . import alphabets

# tesseract's OpenMP threads thrash when several pages run at once (a page can
# take 20 min instead of 10 s); one thread per process is the documented fix
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

# folder with other tesseract models (tessdata_best, DictaRashi, ...); None = system models
TESSDATA: str | None = None


def _tess(image: str, out: str, *args: str) -> list[str]:
    """tesseract command line. --tessdata-dir must come before the config
    names at the end (tesseract reads every word after the options as a
    config file, so it was ignored there), and the `tsv` config is given as
    its setting, because a model folder of our own has no configs/ folder."""
    cmd = ["tesseract", image, out]
    if TESSDATA:
        cmd += ["--tessdata-dir", TESSDATA]
    args = list(args)
    if args and args[-1] == "tsv":
        args = args[:-1] + ["-c", "tessedit_create_tsv=1", "-c", "tessedit_create_txt=0"]
    return cmd + args


HEB = re.compile(r"[֐-׿]")
LAT = re.compile(r"[A-Za-z]")


MAX_SCAN_DPI = 450


def scan_dpi(page, dpi: int) -> int:
    """The resolution to render a PDF page at. A page that is one scanned
    image (HebrewBooks, archive scans: often 300-600 ppi, bitonal) is
    rendered at the image's own resolution, so no pixel is resampled and
    small type keeps its detail; at most MAX_SCAN_DPI (a 600 ppi scan is
    halved exactly). Scans coarser than `dpi` (phone photos saved as PDF)
    are still rendered at `dpi`, as before."""
    try:
        infos = page.get_image_info()
    except Exception:
        return dpi
    area = abs(page.rect)
    if not infos or area <= 0:
        return dpi
    big = max(infos, key=lambda x: abs(pymupdf.Rect(x["bbox"])))
    box = pymupdf.Rect(big["bbox"])
    if abs(box & page.rect) < 0.6 * area or box.width <= 0:
        return dpi
    native = big["width"] / (box.width / 72)
    if native <= dpi * 1.1:
        return dpi
    k = 1
    while native / k > MAX_SCAN_DPI:
        k += 1
    return max(dpi, int(round(native / k)))


def render_pdf(pdf: Path, out_dir: Path, dpi: int = 150, prefix: str | None = None,
               pages: set[int] | None = None) -> list[Path]:
    """One PNG per page (or per page in `pages`, counted from 1)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = prefix or _pdf_prefix(pdf)
    paths = []
    with pymupdf.open(pdf) as doc:
        for i, page in enumerate(doc, 1):
            if pages and i not in pages:
                continue
            p = out_dir / f"{prefix}_{i:03d}.png"
            if not p.exists():
                page.get_pixmap(dpi=scan_dpi(page, dpi)).save(p)
            paths.append(p)
    return paths


# tesseract's orientation confidence from which its word alone turns a page
# on which no way of reading gave words (a page of large display type)
TURN_CONF = 6.0


def _osd(img: Path) -> tuple[int, float]:
    """(degrees clockwise to turn upright, tesseract's confidence)."""
    try:
        o = fileio.run(["tesseract", str(img), "-", "--psm", "0"],
                           capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace").stdout
    except subprocess.TimeoutExpired:
        return 0, 0.0
    alphabets.remember_osd(img, o)       # the page's alphabet, for books not in Hebrew letters
    m = re.search(r"Rotate: (\d+)", o)
    c = re.search(r"Orientation confidence: ([\d.]+)", o)
    return (int(m.group(1)) if m else 0), (float(c.group(1)) if c else 0.0)


def detect_rotation(img: Path) -> int:
    """Degrees (clockwise) tesseract says the image must be rotated to be upright."""
    rot, conf = _osd(img)
    return rot if conf >= 1.0 else 0


def skew_angle(im: Image.Image, max_deg: float = 4.0) -> float:
    """Small rotation (degrees, counter-clockwise) that makes text lines horizontal,
    found by maximising the sharpness of the horizontal projection profile."""
    import numpy as np
    g = im.convert("L")
    g.thumbnail((1200, 1200))
    a = np.array(g)
    ink = (a < np.percentile(a, 50) - 40)
    best, best_score = 0.0, -1.0
    src = Image.fromarray((ink * 255).astype("uint8"))
    for deg in np.arange(-max_deg, max_deg + 0.01, 0.25):
        prof = np.array(src.rotate(deg, resample=Image.NEAREST)).sum(1).astype(float)
        score = float(np.square(np.diff(prof)).sum())
        if score > best_score:
            best, best_score = float(deg), score
    return best


def upright(img: Path) -> int:
    """Rotate the image file in place; returns the rotation applied."""
    rot, conf = _osd(img)
    if conf < 1.0:
        rot = 0
    if rot or conf < 3.0:
        # tesseract is unsure (a page of pictures, a photo with little text),
        # or it says the page lies on its side or upside down. Its test looks
        # at single letters, and on small or soft print (a Talmud page at
        # 100 dpi) it says "sideways" of an upright page with a confidence
        # of 2 to 5. So the middle of the page is read all four ways, and
        # the way that gives words wins; a page that reads well as it
        # stands is never turned.
        from . import rescan
        g = np.array(Image.open(img).convert("L"))
        score = rescan.turn_scores(g, [0, 0, g.shape[1], g.shape[0]], hebrew=True)
        t = rescan.turn_from_scores(score)
        if t:
            rot = t
        elif rescan.reads_upright(score) or conf < TURN_CONF or score[rot] < score[0]:
            # no words any way and a weak say-so is not enough to turn a page
            rot = 0
    if rot:
        im = Image.open(img)
        save_png(im.rotate(-rot, expand=True), img)
        # a 90/270 guess is sometimes upside down: check once more
        if detect_rotation(img) == 180:
            save_png(Image.open(img).rotate(180), img)
            rot = (rot + 180) % 360
    im = Image.open(img).convert("RGB")
    sk = skew_angle(im)
    if abs(sk) >= 0.25:
        save_png(im.rotate(sk, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255)), img)
    return rot


@dataclass
class Line:
    bbox: list[int]
    text: str
    conf: float
    height: int
    body: float = 0.0  # type size: height of the middle 80% of the ink


@dataclass
class Segment:
    id: str
    kind: str
    bbox: list[int]
    lines: list[Line] = field(default_factory=list)
    text: str = ""
    he: str | None = None
    role: str = ""  # head / foot / heading, when the page shows it


def _ocr_tsv(img: Path, langs: str, psms=("3", "4")) -> list[dict]:
    for psm in psms:
        try:
            out = fileio.run(_tess(str(img), "-", "-l", langs, "--psm", psm, "tsv"),
                                 capture_output=True, text=True, timeout=600, encoding="utf-8", errors="replace").stdout
            return list(csv.DictReader(io.StringIO(out), delimiter="\t", quoting=csv.QUOTE_NONE))
        except subprocess.TimeoutExpired:
            continue
    return []


SMALL_TYPE = float(os.environ.get("SEFER_OCR_SMALL_TYPE", "19"))   # type height (px) read enlarged below this
TARGET_TYPE = 30.0


def type_height(ink: np.ndarray) -> float:
    """Height of the page's letters (px): the median height of letter-sized
    blobs weighted by their ink, so the dots of an index page's leaders and
    the specks of a soft photo do not pull it down."""
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    hs, ws = st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_WIDTH]
    ok = (hs >= 4) & (hs < ink.shape[0] / 25) & (ws < 6 * hs) & (ws > 0.15 * hs)
    if ok.sum() < 20:
        return 30.0
    h, a = hs[ok], st[1:, cv2.CC_STAT_AREA][ok].astype(float)
    o = np.argsort(h)
    c = np.cumsum(a[o])
    return float(h[o][np.searchsorted(c, c[-1] / 2)])


def _ocr_scaled(norm: Image.Image, p: Path, langs: str, xh: float) -> list[dict]:
    """OCR words of a page part. Small or soft type (a photo taken from
    further away, a slightly blurred page) is read much better enlarged:
    tesseract's line reader is trained on letters about 20-30 px tall, and
    at 12-14 px the strokes that tell ב from כ, ר from ד and ״ from ־ run
    together. Such a page is read at up to 2.5x, lightly sharpened, and the
    word boxes are scaled back to the page."""
    scale = min(2.5, TARGET_TYPE / max(xh, 1.0))
    if xh >= SMALL_TYPE or scale < 1.2:
        save_png(norm, p, temp=True)
        return _ocr_tsv(p, langs)
    big = norm.resize((round(norm.width * scale), round(norm.height * scale)), Image.LANCZOS)
    big = big.filter(ImageFilter.UnsharpMask(radius=3, percent=120, threshold=2))
    save_png(big, p, temp=True)
    rows = _ocr_tsv(p, langs)
    for r in rows:
        for k in ("left", "top", "width", "height"):
            if r.get(k) not in (None, ""):
                r[k] = str(int(round(int(r[k]) / scale)))
    return rows


def _union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


VOWEL = re.compile(r"[aeiouyAEIOUY]")


def _real_latin(ws: list[dict]) -> int:
    """Latin words OCR is sure of. Hebrew read as Latin gives short, unsure
    junk ("TT Pp Wr"), so a confident 3+ letter word with a vowel is real."""
    n = 0
    for w in ws:
        t = re.sub(r"[^A-Za-z]", "", w["text"])
        if len(t) >= 3 and VOWEL.search(t) and float(w["conf"]) >= 80 and \
                len(t) >= 0.6 * len(w["text"].strip("()[],.;:\"'“”‘’")):
            n += 1
    return n


def analyse(img: Path, langs: str = "eng+heb", keep_script: re.Pattern = HEB,
            mixed: bool = False, halves: bool = True) -> dict:
    """OCR one page image into segments. mixed=True (extractor v2) classes a line
    that holds both real Latin words and Hebrew as 'text' when the Latin words
    dominate, so headings like "The Chayl החיל" are translated (the prompt
    copies the Hebrew word as is)."""
    rows = _ocr_tsv(img, langs)
    gray = np.array(Image.open(img).convert("L"))
    ink = L.binarize(gray)
    words = [r for r in rows if r.get("level") == "5" and (r.get("text") or "").strip()]
    xh = 0.6 * float(np.median([int(r["height"]) for r in words])) if words else 25.0
    gut = L.gutter_mask(ink, xh, run=14.0)
    lines: dict[tuple, list[dict]] = {}
    for r in words:
        key = (int(r["block_num"]), int(r["par_num"]), int(r["line_num"]), 0)
        # OCR sometimes runs one line across a column gutter or the spine of
        # a two-page spread: cut it where the white between words is a gutter
        piece = max([k[3] for k in lines if k[:3] == key[:3]], default=0)
        key = key[:3] + (piece,)
        if key in lines:
            last = lines[key][-1]
            a = int(last["left"]) + int(last["width"])
            b = int(r["left"])
            y0 = min(int(last["top"]), int(r["top"]))
            y1 = max(int(last["top"]) + int(last["height"]), int(r["top"]) + int(r["height"]))
            # the spine of a spread, or a wide channel between columns (word
            # spaces in justified photos line up into short rivers: not enough)
            W = gray.shape[1]
            spine = halves and a < 0.62 * W and b > 0.38 * W  # not on a single page
            if (b - a > (1.2 if spine else 3.0) * xh) and L.is_gutter(gut, y0, y1, a, b):
                key = key[:3] + (piece + 1,)
        lines.setdefault(key, []).append(r)

    # build lines
    built = []
    for key in sorted(lines):
        ws = lines[key]
        # words OCR is unsure of at the ends of a line are usually handwriting
        # (pencil brackets, page notes) or specks: keep them out of the box so
        # they are not erased
        def gap(a, b):
            return int(b["left"]) - (int(a["left"]) + int(a["width"]))
        while (len(ws) > 1 and float(ws[-1]["conf"]) < 30 and
               gap(ws[-2], ws[-1]) > 1.5 * int(ws[-2]["height"])):
            ws = ws[:-1]
        while (len(ws) > 1 and float(ws[0]["conf"]) < 30 and
               gap(ws[0], ws[1]) > 1.5 * int(ws[1]["height"])):
            ws = ws[1:]
        boxes = [[int(w["left"]), int(w["top"]), int(w["left"]) + int(w["width"]),
                  int(w["top"]) + int(w["height"])] for w in ws]
        text = " ".join(w["text"] for w in ws)
        conf = sum(float(w["conf"]) for w in ws) / len(ws)
        bb = _union(boxes)
        # line height from the median word height (robust to descenders)
        hs = sorted(b[3] - b[1] for b in boxes)
        built.append((key, Line(bb, text, conf, hs[len(hs) // 2], L.body_height(ink, bb)), ws))
    # gutter pieces of one OCR line: read each column on its own
    built.sort(key=lambda kl: (kl[0][:2], kl[0][3], kl[0][2]))

    # group lines into segments: same block+paragraph, similar size, same script
    segs: list[Segment] = []
    prev_key = None
    for idx, (key, ln, ws) in enumerate(built):
        n_keep = len(keep_script.findall(ln.text))
        n_lat = len(LAT.findall(ln.text))
        kind = "keep" if n_keep >= 3 and n_keep >= 0.3 * (n_keep + n_lat) else "text"
        if mixed and kind == "keep":
            real = _real_latin(ws)
            n_heb_words = sum(1 for w in ws if len(keep_script.findall(w["text"])) >= 2)
            if real >= 3 or (real >= 2 and real >= n_heb_words):
                kind = "text"
        if n_lat + n_keep < 2 or ln.conf < 45:
            kind = "skip"
            # v2: a full-width line OCR could not read, with target-script
            # letters in it, is a pointed verse rather than noise in a picture
            w_ln, h_ln = ln.bbox[2] - ln.bbox[0], ln.bbox[3] - ln.bbox[1]
            if mixed and n_keep >= 3 and w_ln > 10 * max(1, ln.height) and h_ln < 2.5 * ln.height:
                kind = "keep"
        cur = segs[-1] if segs else None
        # garbled tail of a verse (OCR read Hebrew as Latin junk)
        if (kind == "text" and cur and cur.kind == "keep" and ln.conf < 75 and
                ln.bbox[1] - cur.lines[-1].bbox[3] < 0.5 * ln.height):
            kind = "keep"
        same_par = prev_key is not None and key[:2] == prev_key[:2]
        gap = ln.bbox[1] - cur.lines[-1].bbox[3] if cur else 0
        h_overlap = cur and min(ln.bbox[2], cur.bbox_x1) - max(ln.bbox[0], cur.bbox_x0) > 0.3 * (ln.bbox[2] - ln.bbox[0])
        nxt = built[idx + 1][1].bbox if idx + 1 < len(built) and built[idx + 1][0][:2] == key[:2] else None
        col_change = cur and same_par and L.column_break(cur.lines[-1].bbox, ln.bbox, nxt, ln.height)
        if (cur and cur.kind == kind and h_overlap and not col_change and
                ((0.75 < ln.height / max(1, cur.lines[-1].height) < 1.33 and
                  same_par and gap < 1.2 * ln.height) or
                 (0.5 < ln.height / max(1, cur.lines[-1].height) < 2 and gap < 0.25 * ln.height))):
            cur.lines.append(ln)
        else:
            segs.append(Segment(id="", kind=kind, bbox=[], lines=[ln]))
            cur = segs[-1]
        cur.bbox_x0 = min(l.bbox[0] for l in cur.lines)
        cur.bbox_x1 = max(l.bbox[2] for l in cur.lines)
        prev_key = key
    # a garbled line sandwiched between two 'keep' lines is part of the verse
    for i in range(1, len(segs) - 1):
        if (segs[i].kind == "text" and segs[i - 1].kind == "keep" and segs[i + 1].kind == "keep"
                and HEB.search(segs[i].text or " ".join(l.text for l in segs[i].lines))):
            segs[i].kind = "keep"
    for i, s in enumerate(segs, 1):
        s.__dict__.pop("bbox_x0", None); s.__dict__.pop("bbox_x1", None)
        s.id = f"s{i}"
        s.bbox = _union([l.bbox for l in s.lines])
        # extractor 1 is kept exactly as it was (its translations are stored by text)
        s.text = L.join_lines(l.text for l in s.lines) if mixed else " ".join(l.text for l in s.lines).replace("- ", "")
    w, h = Image.open(img).size
    out = [asdict(s) for s in segs]
    # pages are often photographed as two-page spreads: heads and feet per half
    # (halves=False: the caller passes one page and marks the roles itself)
    for half in ((lambda b: (b[0] + b[2]) / 2 < w / 2, lambda b: (b[0] + b[2]) / 2 >= w / 2)
                 if halves else ()):
        side = [s for s in out if half(s["bbox"]) and s["kind"] != "skip"]
        L.mark_head_foot(side, h)
        L.mark_headings(side)
    text_lines = [l for s in out if s["kind"] == "text" for l in s["lines"]]
    body = L.main_size([l["body"] for l in text_lines],
                       [l["bbox"][2] - l["bbox"][0] for l in text_lines])
    return {"image": img.name, "size": [w, h], "body_size": round(body, 1), "segments": out}


def prepare(img: Path, dewarp: bool = True) -> dict:
    """Extractor v2 page preparation, after upright(): find the fold of a
    two-page spread and straighten each page's curved lines. The image file is
    rewritten in place (same size), so the layout boxes match the output."""
    im = Image.open(img).convert("RGB")
    gx = preprocess.find_gutter(im)
    info = {"gutter": gx, "curl": []}
    if not dewarp:
        return info
    parts = [(0, gx), (gx, im.width)] if gx else [(0, im.width)]
    changed = False
    for x0, x1 in parts:
        half, curl = preprocess.dewarp(im.crop((x0, 0, x1, im.height)))
        info["curl"].append(round(curl, 2))
        if half is not None and curl >= 0.25:
            im.paste(half, (x0, 0))
            changed = True
    if changed:
        save_png(im, img)
    return info


def _reocr_keep(im: Image.Image, seg: dict, lang: str = "heb") -> str | None:
    """Read a kept (target-script) segment again on its own, in that script
    only, with vowel points removed: much better text for pointed verses."""
    x0, y0, x1, y1 = seg["bbox"]
    pad = max(6, int(0.3 * min(l["height"] for l in seg["lines"])))
    crop = im.crop((max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad))
    if lang != "eng":
        crop = preprocess.strip_points(crop)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "k.png"
        save_png(crop, p, temp=True)
        try:
            out = fileio.run(_tess(str(p), "-", "-l", lang, "--psm", "6"),
                                 capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace").stdout
        except subprocess.TimeoutExpired:
            return None
    out = re.sub(r"[ \t]+", " ", out).strip()
    letters = LAT if lang == "eng" else HEB
    return out if len(letters.findall(out)) >= len(letters.findall(seg["text"])) * 0.8 else None


def analyse_v2(img: Path, langs: str = "eng+heb", gutter: int | None = None,
               keep_lang: str = "heb") -> dict:
    """Extractor v2: OCR each page of a spread on its own, on a lighting-
    normalised copy, with mixed-script lines classed by real words, and
    kept Hebrew segments re-read without vowel points."""
    im = Image.open(img).convert("RGB")
    W, H = im.size
    if gutter is None:
        gutter = preprocess.find_gutter(im)
    parts = [(0, gutter), (gutter, W)] if gutter else [(0, W)]
    segs: list[dict] = []
    with tempfile.TemporaryDirectory() as d:
        for i, (x0, x1) in enumerate(parts):
            p = Path(d) / f"part{i}.png"
            save_png(preprocess.normalize(im.crop((x0, 0, x1, H))), p, temp=True)
            page = analyse(p, langs, mixed=True, halves=False)["segments"]
            for s in page:
                s["bbox"] = [s["bbox"][0] + x0, s["bbox"][1], s["bbox"][2] + x0, s["bbox"][3]]
                for ln in s["lines"]:
                    ln["bbox"] = [ln["bbox"][0] + x0, ln["bbox"][1], ln["bbox"][2] + x0, ln["bbox"][3]]
            side = [s for s in page if s["kind"] != "skip"]
            L.mark_head_foot(side, H)
            L.mark_headings(side)
            segs += page
    if keep_lang:
        for s in segs:
            if s["kind"] == "keep":
                t = _reocr_keep(im, s, keep_lang)
                if t:
                    s["text"] = t
    for i, s in enumerate(segs, 1):
        s["id"] = f"s{i}"
    text_lines = [l for s in segs if s["kind"] == "text" for l in s["lines"]]
    body = L.main_size([l["body"] for l in text_lines],
                       [l["bbox"][2] - l["bbox"][0] for l in text_lines])
    return {"image": img.name, "size": [W, H], "body_size": round(body, 1), "segments": segs,
            "extractor": 2, "gutter": gutter}


def refresh_stamp() -> int:
    """The stamp of refresh's "pages" step that a page read now carries."""
    from .refresh import PAGES_STEP
    return PAGES_STEP


def analyse_v3(img: Path, langs: str = "eng+heb", gutter: int | None = None,
               source: str = "English", target: str = "Hebrew", keep_lang: str = "heb",
               rashi_mode: str = "auto", heb_model: str = "heb") -> dict:
    """Extractor 3: extractor 2's page preparation, then reading order,
    streams and paragraphs from the ink (flow.py), with OCR words hung on
    the lines found. Pages of a spread are read in the book's direction
    (a Hebrew book's right-hand page first)."""
    im = Image.open(img).convert("RGB")
    W, H = im.size
    if gutter is None:
        gutter = preprocess.find_gutter(im)
    if langs == "eng+heb" and flow.script_of(source) is flow.SCRIPTS["rtl_hebrew"]:
        # A Hebrew book read with English in the mix comes back with Hebrew
        # words misread as Latin junk ("wand", "py"): read it as Hebrew only.
        langs = heb_model
    direction = flow.direction_of(source)
    parts = [(0, gutter), (gutter, W)] if gutter else [(0, W)]
    if direction == "rtl":
        parts = parts[::-1]
    src_script, keep_script = flow.script_of(source), flow.script_of(target)
    end_marks = (":",) if src_script is flow.SCRIPTS["rtl_hebrew"] else ()
    segs, paras, streams, kinds = [], [], [], []
    with tempfile.TemporaryDirectory() as d:
        for pi, (x0, x1) in enumerate(parts):
            crop = im.crop((x0, 0, x1, H))
            norm = preprocess.normalize(crop)
            p = Path(d) / f"part{pi}.png"
            ink = L.binarize(np.array(norm))
            ink[~preprocess.paper_mask(np.array(crop))] = 0
            rows = _ocr_scaled(norm, p, langs, type_height(ink))
            words = [r for r in rows if r.get("level") == "5" and (r.get("text") or "").strip()]
            if src_script is flow.SCRIPTS["greek"]:
                words = alphabets.drop_mark_rows(words)    # rows of Greek accents read as lines
            vrules: list = []
            ink = flow.clean_ink(ink, np.array(norm), vrules)
            r = flow.analyse_page(ink, words, direction, src_script, keep_script, x0, pi, end_marks, vrules)
            # boxes where OCR read nothing (a page edge, a smudge) carry nothing to translate
            for para in r["paragraphs"]:
                para["segs"] = [sg for sg in para["segs"] if (sg.get("text") or "").strip()]
            gone = {para["id"] for para in r["paragraphs"] if not para["segs"]}
            r["paragraphs"] = [para for para in r["paragraphs"] if para["id"] not in gone]
            for st in r["streams"]:
                st["paragraphs"] = [x for x in st["paragraphs"] if x not in gone]
            flow.mark_stream_ends(r["paragraphs"], r["streams"])
            # paragraph ids unique within the photo
            ren = {}
            for para in r["paragraphs"]:
                ren[para["id"]] = f"p{len(paras) + len(ren) + 1}"
            for para in r["paragraphs"]:
                para["id"] = ren[para["id"]]
                for sg in para["segs"]:
                    sg["para"] = para["id"]
            for st in r["streams"]:
                st["paragraphs"] = [ren[x] for x in st["paragraphs"]]
            for para in r["paragraphs"]:
                segs += para["segs"]
            paras += r["paragraphs"]
            streams += r["streams"]
            kinds.append(r["kind"])
    for i, sg in enumerate(segs, 1):
        sg["id"] = f"s{i}"
    for para in paras:
        para["segs"] = [sg["id"] for sg in para["segs"]]
    n_rashi = 0
    if src_script is flow.SCRIPTS["rtl_hebrew"] and rashi_mode != "off":
        # commentaries (Rashi, Tosafot...) are set in Rashi script: read them
        # again with Dicta's model (rashi.py)
        n_rashi = rashi.apply(im, segs, streams, rashi_mode, TESSDATA, square=heb_model)
        if n_rashi:
            # the stops at the ends of re-read lines may differ: does each
            # paragraph still run on?
            byid = {sg["id"]: sg for sg in segs}
            for para in paras:
                last = byid[para["segs"][-1]]["lines"][-1] if para["segs"] else None
                if last is not None and last.get("ocr") and "ends_short" in para:
                    para["own_open_end"] = not para.get("room_below") and flow.paragraph_open(
                        last["text"], para["ends_short"], para["heading"], end_marks)
            flow.mark_stream_ends(paras, streams)
    if keep_lang:
        keeps = [sg for sg in segs if sg["kind"] == "keep" and sg["lines"]]
        # A verse set in pointed type is often found as several pieces (the
        # wide spaces of a justified line split it, and a piece can lose a
        # line to its neighbour). Pieces on the same or the next line, close
        # together and on the same side of the fold, are read again as ONE
        # box, so nothing between them is lost and nothing is read twice;
        # the text goes to the first piece and the others are emptied.
        side = (lambda b: (b[0] + b[2]) / 2 >= gutter) if gutter else (lambda b: True)
        groups: list[list[dict]] = []
        for sg in sorted(keeps, key=lambda g: (g["bbox"][1], g["bbox"][0])):
            lh = float(np.median([l["height"] for l in sg["lines"]]))
            b = sg["bbox"]
            for grp in groups:
                gb = [min(g["bbox"][0] for g in grp), min(g["bbox"][1] for g in grp),
                      max(g["bbox"][2] for g in grp), max(g["bbox"][3] for g in grp)]
                if side(gb) != side(b):
                    continue
                vgap = max(gb[1], b[1]) - min(gb[3], b[3])  # < 0: they share rows
                hgap = max(gb[0], b[0]) - min(gb[2], b[2])
                if vgap < 0.8 * lh and hgap < 6 * lh:
                    grp.append(sg)
                    break
            else:
                groups.append([sg])
        for grp in groups:
            first = min(grp, key=lambda g: (g["bbox"][1], -g["bbox"][2] if direction == "rtl" else g["bbox"][0]))
            box = {"bbox": [min(g["bbox"][0] for g in grp), min(g["bbox"][1] for g in grp),
                            max(g["bbox"][2] for g in grp), max(g["bbox"][3] for g in grp)],
                   "lines": [l for g in grp for l in g["lines"]],
                   "text": " ".join(g["text"] for g in grp)}
            t = _reocr_keep(im, box, keep_lang)
            if t:
                for g in grp:
                    g["text"] = t if g is first else ""
    # superscripts and subscripts (note markers), read on their own
    page_ink = L.binarize(np.array(_normalized(im)))
    n_marks = marks.apply(page_ink, segs, lambda boxes: read_small(im, boxes, heb_model if
                          src_script is flow.SCRIPTS["rtl_hebrew"] else langs), direction)
    if src_script is flow.SCRIPTS["rtl_hebrew"]:
        # quote marks, geresh and gershayim the page reader lost, from their ink
        quotes.apply(page_ink, segs)
        # ... and gershayim it read as a maqaf (וברש־י), from the text alone
        quotes.maqaf_marks(segs)
    lay = {"segments": segs, "paragraphs": paras, "streams": streams, "direction": direction, "page_kinds": kinds}
    heb_lang = heb_model if src_script is flow.SCRIPTS["rtl_hebrew"] else None
    elements.analyse(lay, np.array(_normalized(im).convert("L")), np.array(im.convert("L")),
                     page_ink, lambda boxes, what: read_number(im, boxes, heb_lang) if what == "number"
                     else read_small(im, boxes, "eng", height=0, digits=True) if what == "digits"
                     else read_small(im, boxes, heb_lang or langs, height=40 if what == "letters" else 48),
                     read_letter=lambda a: read_letter(a, heb_lang) if heb_lang else None)
    segs, paras, streams = lay["segments"], lay["paragraphs"], lay["streams"]
    # now that the footnotes are known: markers the notes call for, markers joined to notes
    n_marks += marks.notes_pass(page_ink, segs, lambda boxes: read_small(im, boxes, heb_model if
                                src_script is flow.SCRIPTS["rtl_hebrew"] else langs), direction,
                                read_digits=lambda boxes: read_small(im, boxes, "eng", height=0, digits=True))
    # notes the layout filed in the main text go with the footnotes, by their numbers
    filed = {"segments": segs, "paragraphs": paras, "streams": streams}
    if elements.note_roles(filed, direction):
        segs, paras, streams = filed["segments"], filed["paragraphs"], filed["streams"]
        flow.mark_stream_ends(paras, streams)
    _NORM[0] = _NORM[1] = None
    for sg in segs:
        for ln in sg["lines"]:
            ln.pop("_wb", None)
            L.keep_words(ln)
    # how much to doubt each word as read (a fifth item of each stored word)
    doubt.annotate(segs, src_script is flow.SCRIPTS["rtl_hebrew"])
    # ... and the page reader's lines that hold a doubted word, read once more on their own:
    # a word that comes out otherwise is doubted more, one that comes out the same less
    if src_script is flow.SCRIPTS["rtl_hebrew"]:
        reread.apply(im, segs, heb_model, TESSDATA)
    text_lines = [l for sg in segs if sg["kind"] == "text" for l in sg["lines"]]
    body = L.main_size([l["body"] for l in text_lines], [l["bbox"][2] - l["bbox"][0] for l in text_lines])
    return {"image": img.name, "size": [W, H], "body_size": round(body, 1), "segments": segs,
            "paragraphs": paras, "streams": streams, "page_kinds": kinds, "direction": direction,
            "source": source, "target": target, "extractor": 3, "gutter": gutter,
            "rashi_lines": n_rashi, "marks": n_marks, "elements": lay["elements"], "schema": lay["schema"],
            # read with its image in hand: refresh's "pages" step has nothing to add (refresh.PAGES_STEP)
            "refreshed": {"pages": refresh_stamp()}}


def read_letter(arr: np.ndarray, lang: str) -> str:
    """One big letter (a cleaned drop cap), black on white."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "l.png"
        h = arr.shape[0]
        img = Image.fromarray(arr)
        if h > 0 and h != 80:
            img = img.resize((max(1, round(arr.shape[1] * 80 / h)), 80), Image.LANCZOS)
        save_png(img, p, temp=True)
        try:
            return fileio.run(_tess(str(p), "-", "-l", lang, "--psm", "10"), capture_output=True,
                                  text=True, timeout=60, encoding="utf-8", errors="replace").stdout.strip()
        except subprocess.TimeoutExpired:
            return ""


def read_number(im: Image.Image, boxes: list[list[int]], heb: str | None) -> list[str]:
    """Read page numbers and section letters found inside decorations: as
    digits when they read as digits, else as Hebrew letters."""
    lat = read_small(im, boxes, "eng", height=40)
    he = read_small(im, boxes, heb, height=40) if heb else [""] * len(boxes)
    out = []
    for a, b in zip(lat, he):
        a = _digit_looks(a)
        a2 = re.sub(r"[^0-9]", "", a)
        out.append(a2 if a2 and len(a2) >= len(re.sub(r"\W", "", a)) - 1 else (b or a))
    return out


# letters the Latin reader gives for the digits of an old-style or worn page
# number ("i28" for 128: a 1 with a long serif)
_DIGIT_LOOKS = str.maketrans({"i": "1", "l": "1", "I": "1", "|": "1", "!": "1", "O": "0", "o": "0"})


def _digit_looks(t: str) -> str:
    """A word read with digits and digit look-alikes, as digits ("i28" ->
    "128"); a word without a digit is left as read."""
    return " ".join(w.translate(_DIGIT_LOOKS) if re.search(r"\d", w) and re.fullmatch(r"[0-9ilI|!Oo]+", w) else w
                    for w in t.split())


_NORM: list = [None, None]   # the last page image normalised, and the result


def _normalized(im: Image.Image) -> Image.Image:
    """preprocess.normalize(im), kept for the page in hand: the note-marker
    and page-furniture readers ask for it several times per page (0.15 s
    each on a full page). The page image is not changed while it is read."""
    if _NORM[0] is not im:
        _NORM[0], _NORM[1] = im, preprocess.normalize(im)
    return _NORM[1]


def _small_crop(norm: Image.Image, b: list[int], height: int) -> Image.Image:
    x0, y0, x1, y1 = b
    pad = max(2, (y1 - y0) // 4)
    c = norm.crop((max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad)).convert("L")
    k = (height or max(40, y1 - y0)) / max(1, c.height)
    c = c.resize((max(1, round(c.width * k)), max(1, round(c.height * k))), Image.LANCZOS)
    m = height or 40
    canvas = Image.new("L", (c.width + 2 * m, c.height + m), 255)
    canvas.paste(c, (m, m // 2))
    return canvas


def read_small(im: Image.Image, boxes: list[list[int]], lang: str, height: int = 48,
               digits: bool = False) -> list[str]:
    """Read small boxes (note markers), each enlarged to about `height` px
    on a white margin, as one line each. All the boxes go to ONE tesseract
    process through a list file (as rashi.read_lines does): starting the
    program and loading the model once per box was most of the time. Should
    tesseract not give one answer per box, they are read one by one."""
    if not boxes:
        return []
    norm = _normalized(im)
    args = ["-c", "tessedit_char_whitelist=0123456789"] if digits else []
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, b in enumerate(boxes):
            p = Path(d) / f"m{i:04d}.png"
            save_png(_small_crop(norm, b, height), p, temp=True)
            paths.append(p)

        def run(target: Path, timeout: int) -> str:
            try:
                return fileio.run(_tess(str(target), "-", "-l", lang, "--psm", "7", *args), capture_output=True,
                                      text=True, timeout=timeout, encoding="utf-8", errors="replace").stdout
            except subprocess.TimeoutExpired:
                return ""

        if len(paths) > 1:
            lst = Path(d) / "list.txt"
            lst.write_text("\n".join(str(p) for p in paths) + "\n", encoding="utf-8")
            # one form feed ends each image's text
            got = run(lst, 60 + 10 * len(paths)).split("\f")
            if len(got) == len(paths) + 1 and not got[-1].strip():
                return [t.strip() for t in got[:-1]]
        return [run(p, 60).strip() for p in paths]


def book_links(layouts: list[tuple[str, dict]]) -> dict:
    """{"links", "review"} of a book from its layouts in file order, each
    (page key, layout): what write_links puts in work/flow.json."""
    pages, kinds = [], {}
    for key, lay in layouts:
        if lay.get("extractor") != 3:
            continue
        byid = {p["id"]: p for p in lay["paragraphs"]}
        for pi in sorted({st["page"] for st in lay["streams"]}):
            sts = [st for st in lay["streams"] if st["page"] == pi and st["level"] >= 0]
            pages.append({"key": key, "streams": sts, "paragraphs": byid})
        for pi, k in enumerate(lay.get("page_kinds") or []):
            kinds[f"{key}/{pi}"] = k
    # a link inside one photo (right page to left page of a spread) is kept too;
    # "review": pages whose layout kind differs from the rest of the book
    return {"links": flow.link_pages(pages), "review": flow.pages_to_review(kinds)}


def write_links(work: Path) -> list:
    """work/flow.json: paragraphs that run from one page on to the next,
    over the whole book in file order. Rebuilt from the layouts each time."""
    lays = [(lp.stem, json.loads(lp.read_text(encoding="utf-8"))) for lp in sorted((work / "layout").glob("*.json"))]
    out = book_links(lays)
    fileio.write_text(work / "flow.json", json.dumps(out, indent=1))
    return out["links"]


def _failed_before(lp: Path) -> bool:
    """Is the layout there only a note that the page could not be read?"""
    try:
        return lp.stat().st_size < 4000 and bool(json.loads(lp.read_text(encoding="utf-8")).get("error"))
    except (OSError, ValueError):
        return False


def _retry_offline(layout_dir: Path, imgs: list[Path], rashi_on: bool, google_on: bool) -> int:
    """Pages read with the local OCR alone because a web reader could not be
    reached ("network" in the layout) are read again once it can be: their
    layouts are taken away here, so this run reads them afresh. Returns how many."""
    offline = []
    for img in imgs:
        lp = layout_dir / (img.stem + ".json")
        try:
            if lp.exists() and json.loads(lp.read_text(encoding="utf-8")).get("network"):
                offline.append(lp)
        except (OSError, ValueError):
            continue
    if not offline or not (google_on or (rashi_on and rashi.model_or_none(TESSDATA) is not None)):
        return 0
    for lp in offline:
        lp.unlink(missing_ok=True)
    print(f"the web readers can be reached again: reading {len(offline)} page(s) read offline again", flush=True)
    return len(offline)


def _read_page(img: Path, src_name: str, layout_dir: Path, version: int, langs: str, dewarp: bool,
               keep_lang: str, source: str, target: str, rashi_mode: str, heb: str, gkey: str | None,
               adapted: dict | None = None, single: bool = False, mix: dict | None = None) -> Path:
    """Read one page image into layout_dir/<stem>.json (kept if it is
    there). adapted: read the page again with the book's tuned model; the
    layout there stays until the new one is complete and takes its place.
    single: the image is one flat page (a scanner app's own page): no fold
    is looked for and its lines are not straightened again.

    A page that cannot be read does not stop the book: the error is printed
    and a layout with no segments and an "error" field is written (rescan
    lists the page as not read), and the next run tries the page again. A
    page that fails on the re-read keeps the layout it had."""
    lp = layout_dir / (img.stem + ".json")
    if lp.exists() and not adapted and not _failed_before(lp):
        return lp
    try:
        return _read_page_to(lp, img, src_name, version, langs, dewarp, keep_lang, source, target,
                             rashi_mode, heb, gkey, adapted, single, mix)
    except Exception as e:
        import traceback
        from . import net
        why = f"{type(e).__name__}: {e}"
        if net.is_network_error(e) and (rashi_mode != "off" or gkey):
            # a reader on the web could not be reached: read the page with the
            # local OCR alone, and say so, rather than lose the whole page
            print(f"note: {img.name}: a web reader could not be reached ({net.describe(e)}); "
                  "reading it with the local OCR only", file=sys.stderr, flush=True)
            try:
                _read_page_to(lp, img, src_name, version, langs, dewarp, keep_lang, source, target,
                              "off", heb, None, adapted, single, mix)
                lay = json.loads(lp.read_text(encoding="utf-8"))
                lay["network"] = f"a web reader could not be reached ({net.describe(e)})"
                fileio.write_json(lp, lay)
                return lp
            except Exception as e2:  # noqa: BLE001 - reported below like any other failure
                e, why = e2, f"{type(e2).__name__}: {e2}"
        print(f"ERROR: {img.name} could not be read ({why}); going on with the next page", flush=True)
        traceback.print_exc(file=sys.stderr)
        if adapted and lp.exists():
            return lp
        try:
            with Image.open(img) as im:
                size = list(im.size)
        except Exception:
            size = [0, 0]
        fileio.write_json(lp, {"image": img.name, "size": size, "body_size": 0.0, "segments": [], "paragraphs": [],
                               "streams": [], "page_kinds": [], "direction": flow.direction_of(source),
                               "source": src_name, "target": target, "extractor": version, "gutter": None,
                               "error": why[:300]})
        return lp


def _read_page_to(lp: Path, img: Path, src_name: str, version: int, langs: str, dewarp: bool,
                  keep_lang: str, source: str, target: str, rashi_mode: str, heb: str, gkey: str | None,
                  adapted: dict | None = None, single: bool = False, mix: dict | None = None) -> Path:
    global TESSDATA
    if not adapted:
        upright(img)
    flat = {"gutter": 0, "curl": []}     # a single flat page: 0 = no fold, nothing straightened
    if version == 1:
        data = analyse(img, langs)
    elif version == 2:
        info = flat if single else prepare(img, dewarp=dewarp)
        data = analyse_v2(img, langs, gutter=info["gutter"], keep_lang=keep_lang)
        data["curl"] = info["curl"]
    else:
        # a page read again with the tuned model is already turned and straightened
        info = flat if single else (adapted or prepare(img, dewarp=dewarp))
        # kept target-script text is re-read in that script: Hebrew with the
        # Hebrew model; English in a Hebrew book (a letter, an approbation,
        # an English title page) with the English one, as the page itself
        # was read with the Hebrew model only
        kl = ""
        if flow.script_of(target) is flow.SCRIPTS["rtl_hebrew"]:
            kl = keep_lang
        elif (flow.script_of(source) is flow.SCRIPTS["rtl_hebrew"] and langs == "eng+heb"
              and flow.script_of(target) is flow.SCRIPTS.get("latin")):
            # ... or with the book's other Latin-letter languages too (mixed.py: "fra+eng")
            kl = (mix or {}).get("keep") or "eng"
        other = alphabets.page_reading(img, source, TESSDATA) if alphabets.handles(source) else None
        if other is None and mix and mix.get("pages"):
            # a page in the alphabet of another of the book's languages (mixed.py)
            other = mixed.page_reading(img, source, mix, TESSDATA)
        if other:
            # a page printed in another alphabet than the book's (a Russian
            # title page in a French book): read with that alphabet's model
            book_tessdata, TESSDATA = TESSDATA, other[2]
            try:
                data = analyse_v3(img, other[1], gutter=info["gutter"], source=other[0], target=target,
                                  keep_lang=kl, rashi_mode=rashi_mode,
                                  heb_model=next((pg["heb"] for pg in (mix or {}).get("pages", [])
                                                  if pg["language"] == other[0] and pg.get("heb")), heb))
            finally:
                TESSDATA = book_tessdata
            data["alphabet"] = {"language": other[0], "model": other[1], "book": source}
        else:
            data = analyse_v3(img, langs, gutter=info["gutter"], source=source, target=target,
                              keep_lang=kl, rashi_mode=rashi_mode, heb_model=heb)
            # Latin, French ... in a Hebrew book going into English: translated, not kept (mixed.py)
            mixed.translate_kept(data, mix, target)
            if alphabets.handles(source):
                data["alphabet"] = {"language": source, "model": langs}
        data["curl"] = info["curl"]
        if adapted:
            data["adapted"] = True
        if rashi_mode != "off" and rashi.NETWORK_PROBLEM and flow.script_of(source) is flow.SCRIPTS["rtl_hebrew"]:
            data["network"] = rashi.NETWORK_PROBLEM
        if gkey:
            from . import google_ocr
            from . import net
            try:
                ans = google_ocr.annotate(img, gkey)
            except Exception as e:  # noqa: BLE001 - offline: the page keeps the local reading
                if not net.is_network_error(e):
                    raise
                data["network"] = f"Google Vision could not be reached ({net.describe(e)})"
                print(f"note: {img.name}: {data['network']}; kept the local OCR reading", file=sys.stderr, flush=True)
            else:
                google_ocr.apply(data, ans)
    data["source"] = src_name
    fileio.write_json(lp, data)
    print(f"extracted {img.name}: {len(data['segments'])} segments", flush=True)
    return lp


def _pdf_prefix(pdf: Path) -> str:
    return re.sub(r"\W+", "_", pdf.stem.strip()).strip("_").lower()


def _page_names(inputs: list[Path]) -> dict:
    """input -> the name its page files get in the work folder: a photo's
    file name without the ending, a PDF's name made plain (render_pdf adds
    the page). Two inputs with the same name from different folders
    (vol1/p001.jpg, vol2/p001.jpg), which used to share one page file so
    that the second was never read, are told apart: the first keeps the
    name, each later one gets a short code made from its own path, the
    same on every run. The same file given twice keeps one name."""
    names: dict = {}
    taken: dict[str, str] = {}    # name in use (lower case: Windows file names) -> the file that has it
    for src in inputs:
        pdf = src.suffix.lower() == ".pdf"
        name = _pdf_prefix(src) if pdf else src.stem
        full = os.path.abspath(str(src))
        key = ("pdf:" if pdf else "img:") + name.lower()
        if taken.setdefault(key, full) != full:
            name = f"{name}_{hashlib.sha1(full.encode('utf-8')).hexdigest()[:6]}"
            print(f"{src} has the same name as {taken[key]}: its pages are kept as {name}", flush=True)
        names[src] = name
    return names


WORKERS_ENV = "SEFER_OCR_WORKERS"


def default_workers() -> int:
    """Pages read at the same time when the caller does not say: the
    SEFER_OCR_WORKERS variable, else the processor's cores less one, 4 at
    most (the computer is usually doing other work too). 1 reads the pages
    one after another, as before. A program packed into one file
    (PyInstaller) gets 1 unless the variable is set: it must call
    multiprocessing.freeze_support() first, or each worker would open the
    whole program again."""
    env = os.environ.get(WORKERS_ENV, "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    if getattr(sys, "frozen", False):
        return 1
    return max(1, min(4, (os.cpu_count() or 2) - 1))


def _worker_init(tessdata: str | None) -> None:
    """Set up one process of the page pool: the model folder (a module
    global, which a new process does not inherit on Windows), one tesseract
    process per line batch so pools do not multiply, and a lower priority,
    so the computer stays usable while a book is read."""
    global TESSDATA
    TESSDATA = tessdata
    rashi.LINE_WORKERS = 1
    try:
        if sys.platform == "win32":
            import ctypes
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.nice(5)
    except Exception:
        pass


def _read_pages(jobs: list[tuple], workers: int, progress=None) -> list[Path]:
    """Run _read_page for each job (its arguments), `workers` pages at a
    time in processes of their own, and return the layout paths in the
    order given. Each page is read just as it is alone (a page's reading
    depends on nothing but its image), so the result does not depend on
    `workers`. If the processes cannot be started or one dies, the pages
    left are read one after another. progress(done, total, image name) is
    called in this process after each page that had to be read (pages read
    on an earlier run are not counted); if it raises, reading stops there:
    pages already read keep their layouts, and the error goes on up."""
    def waiting(j: tuple) -> bool:
        # a job with `adapted` (a 13th argument) reads its page again
        lp = j[2] / (j[0].stem + ".json")
        return bool(len(j) > 12 and j[12]) or not lp.exists() or _failed_before(lp)
    todo = [i for i, j in enumerate(jobs) if waiting(j)]
    done: dict[int, Path] = {}

    def tell(i: int) -> None:
        if progress:
            progress(len(done), len(todo), jobs[i][0].name)
    n = min(workers, len(todo))
    if n > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures.process import BrokenProcessPool
        futs: list = []
        try:
            # "spawn" everywhere: what Windows does, and safe with the
            # threads OpenCV has already started in this process
            with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_worker_init, initargs=(TESSDATA,)) as ex:
                try:
                    futs = [(i, ex.submit(_read_page, *jobs[i])) for i in todo]
                    for i, f in futs:
                        done[i] = f.result()
                        tell(i)
                except BaseException:
                    # the workers broke, or progress() stopped the reading:
                    # pages not begun are dropped (the ones being read finish)
                    for _, f in futs:
                        f.cancel()
                    raise
        except BrokenProcessPool as e:
            print(f"reading pages one at a time (the page workers stopped: {e})", flush=True)
    for i in todo:
        if i not in done:
            done[i] = _read_page(*jobs[i])
            tell(i)
    return [done[i] if i in done else j[2] / (j[0].stem + ".json") for i, j in enumerate(jobs)]


def finish(work: Path, layouts: list[Path], source: str = "Hebrew", version: int = 3,
           known_text: str = "auto", library: str | Path | None = None) -> list:
    """The passes over a whole book after its pages are read, in their one
    order (every way of reading a book ends here: read_book, and so the
    command line and the desktop app):

    0. marks.drop_stray_layouts: words read as raised note markers (a lone
       marker that no note of its page or the next opens with and that
       the book's markers do not run through) go back into the text
    1. library.fix_layouts: the typeface's confusions, learned from the typed
       text of the book (library: a folder of typed texts; None: not done)
       adapt.fix_square: a reader's letter confusions in this typeface;
       adapt.fix_strong: those of a face it hardly knows, known words too
    2. adapt.fix_split_chet: ח printed as two zayins
    3. adapt.fix_display: look-alikes in headings, titles and contents
    4. known.fix_layouts: lines of Tanakh and Onkelos (known_text 'off': not done)
    5. write_links: paragraphs that run on to the next page (work/flow.json)
    6. language.tag_layouts: the book's language from all its text, and each
       paragraph's ("lang"; work/language.json)

    1-4 are for a book in Hebrew letters read with extractor 3. They read
    and rewrite the layout files only (no page is read again), learn from
    all the book's layouts given and change only what is still as the OCR
    read it, so they are run again over the whole book each time pages are
    added: a pair of letters or a word the book's first pages were too few
    to show is then corrected on them too. Returns the links."""
    hebrew = flow.script_of(source) is flow.SCRIPTS["rtl_hebrew"]
    if version == 3:
        n = marks.drop_stray_layouts(layouts)
        if n:
            print(f"{n} stray note markers put back into the text", flush=True)
    if version == 3 and hebrew:
        _library.fix_layouts(layouts, library)
        _adapt.fix_square(layouts)
        _adapt.fix_strong(layouts)
        _adapt.fix_split_chet(layouts)
        _adapt.fix_display(layouts)
        if known_text != "off":
            known.fix_layouts(layouts)
    links = []
    if version == 3:
        links = write_links(work)
        print(f"{len(links)} paragraphs run on to the next page", flush=True)
        # the language of the book and of each paragraph, from all the text read (language.py)
        lang = language.tag_layouts(work, layouts)
        if lang.get("script"):
            print(f"language: {lang['script']} over the whole book"
                  + (f"; {len(lang['differ'])} pages read as something else" if lang["differ"] else ""), flush=True)
    return links


def _detect_source(work: Path, imgs: list[Path]) -> str:
    """--source auto: the book's language from three pages in its middle
    (alphabets.detect_book), kept in WORK/alphabet.json so that pages added
    later are read the same way. English when nothing can be told."""
    f = work / "alphabet.json"
    try:
        found = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        found = None
    if not found or not found.get("language"):
        k = len(imgs)
        picks = sorted({min(k - 1, max(0, k // 2 + d)) for d in (-1, 0, 1)}) if k > 3 else range(k)
        found = alphabets.detect_book([imgs[i] for i in picks], TESSDATA) if imgs else {"language": ""}
        found["language"] = found.get("language") or "English"
        fileio.write_json(f, found)
    print(f"the book looks like {found['language']} ({found.get('why', '')})", flush=True)
    return found["language"]


def _hebrew_too(work: Path, pages: list[tuple[Path, str]], langs: str, heb: str) -> bool:
    """A book in another alphabet that also prints Hebrew (alphabets.hebrew_too),
    judged once from up to eight pages spread over the book and kept in
    WORK/hebrew_too.json, so pages added later are read the same way."""
    f = work / "hebrew_too.json"
    try:
        found = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        found = None
    if not isinstance(found, dict) or "hebrew" not in found:
        imgs = [p for p, _ in pages]
        k = len(imgs)
        picks = sorted({round(i * (k - 1) / 7) for i in range(8)}) if k > 8 else range(k)
        found = alphabets.hebrew_too([imgs[i] for i in picks], langs, heb, TESSDATA) if imgs \
            else {"hebrew": False, "why": "no pages"}
        if imgs:
            fileio.write_json(f, found)
    if found["hebrew"]:
        print(f"the book prints Hebrew too: read with the Hebrew model as well ({found.get('why', '')})",
              flush=True)
    return bool(found["hebrew"])


def extract(inputs: list[Path], work: Path, dpi: int = 150, langs: str = "eng+heb",
            version: int = 3, dewarp: bool = True, tessdata: str | None = None,
            keep_lang: str = "heb", source: str = "English", target: str = "Hebrew",
            rashi_mode: str = "auto", hebrew_model: str = "rivok",
            english_ocr: str = "tesseract", adapt: str = "auto", known_text: str = "auto",
            workers: int | None = None, single_pages: bool = False, progress=None,
            second: str = "off", also=None, library: str | Path | None = None) -> list[Path]:
    """Read a book: the same as read_book (the name the command line and
    older callers use)."""
    return read_book(inputs, work, dpi=dpi, langs=langs, version=version, dewarp=dewarp, tessdata=tessdata,
                     keep_lang=keep_lang, source=source, target=target, rashi_mode=rashi_mode,
                     hebrew_model=hebrew_model, english_ocr=english_ocr, adapt=adapt, known_text=known_text,
                     workers=workers, single_pages=single_pages, progress=progress, second=second, also=also,
                     library=library)


def read_book(inputs: list[Path], work: Path, dpi: int = 150, langs: str = "eng+heb",
              version: int = 3, dewarp: bool = True, tessdata: str | None = None,
              keep_lang: str = "heb", source: str = "English", target: str = "Hebrew",
              rashi_mode: str = "auto", hebrew_model: str = "rivok",
              english_ocr: str = "tesseract", adapt: str = "auto", known_text: str = "auto",
              workers: int | None = None, single_pages: bool = False, progress=None,
              second: str = "off", also=None, library: str | Path | None = None) -> list[Path]:
    """The one way a book is read (the command line, and the desktop app for
    PDFs, photos and a scanner app's single pages): every input page not
    read yet is read into work/layout/, then the book's passes are run
    (finish). Returns the layout files in the inputs' order.

    version=1 reproduces the original extractor exactly (same segment ids),
    for work folders whose translations were made with it; 2 is the
    extractor before reading order and paragraphs were added. hebrew_model:
    'rivok' (default) reads Hebrew with Rivok Labs' heb_rivok (models.py),
    downloaded once; 'stock' with tesseract's own `heb`. english_ocr:
    'google' re-reads English lines with Google Cloud Vision (google_ocr.py;
    needs an API key in the environment, sends page images to Google).
    adapt: 'auto' (default) tunes the Rashi-script reader to the book's
    typeface when many words it reads are not in the word list, and reads
    the book again (adapt.py); 'on' always; 'off' never. known_text:
    'auto' (default) corrects lines that read as Tanakh or Targum Onkelos
    from the known text (known.py); 'off' leaves them as read. workers:
    pages read at the same time, each in a process of its own (None:
    default_workers(); 1: one after another); the result is the same.
    single_pages: every image is one flat page already (a scanner app
    flattened and split them): no fold is looked for (gutter 0) and the
    lines are not straightened again. progress(done, total, image name):
    called after each page read on this run (see _read_pages); the count
    starts again if the book is read a second time with its tuned reader.
    second: 'heocr' reads the doubtful lines of a book in Hebrew letters
    again with a reader that is not Tesseract and merges word by word
    (second.py; needs onnxruntime, downloads a 16 MB model once); 'off'
    (default) does not. also: the book's other languages, up to two
    ("Yiddish", "English", "French", "Hebrew" ...; mixed.py): their models
    are read with the book's, and a page printed in one of their alphabets
    is read as that language. None (the default): a book in another
    alphabet is looked at for Hebrew it prints as well (_hebrew_too); a
    list, even an empty one, reads those languages and no others.

    Pages added later: a page that has its layout is not read again, so a
    run after new photos were added reads only those; the book's passes
    (finish) run over all pages. A book whose reader was tuned on an
    earlier run keeps that tuned reader: only the pages not yet read with
    it are read again with it (the tuning itself, minutes of training, and
    the second reading of the whole book happen once per book)."""
    global TESSDATA
    TESSDATA = tessdata
    gkey = None
    if english_ocr == "google":
        from . import google_ocr
        gkey = google_ocr.api_key()
        if not gkey:
            raise SystemExit("--english-ocr google needs an API key in " + " or ".join(google_ocr.KEY_VARS))
    heb = "heb"
    if version >= 2:
        TESSDATA, heb = models.hebrew_setup(hebrew_model, tessdata)
        if keep_lang == "heb":
            keep_lang = heb
    pages_dir = work / "pages"
    layout_dir = work / "layout"
    layout_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)
    workers = default_workers() if workers is None else max(1, int(workers))
    single = bool(single_pages)
    jobs: list[tuple] = []
    names = _page_names(inputs)
    pages: list[tuple[Path, str]] = []
    for src in inputs:
        if src.suffix.lower() == ".pdf":
            imgs = render_pdf(src, pages_dir, dpi, prefix=names[src])
        else:
            # page photos are copied into the work folder (they are turned
            # and straightened in place, and render/translate look there);
            # a page image already there (the desktop app's own) is read where it is
            dst = pages_dir / (names[src] + ".png")
            if not dst.exists():
                try:
                    save_png(Image.open(src).convert("RGB"), dst)
                except Exception as e:   # not an image, or a broken one: _read_page notes the page as not read
                    print(f"ERROR: {src} could not be opened ({type(e).__name__}: {e})", flush=True)
                    dst.unlink(missing_ok=True)
            imgs = [dst]
        pages += [(img, src.name) for img in imgs]
    if version >= 2 and source.strip().lower() == "auto":
        source = _detect_source(work, [p for p, _ in pages])
    if version >= 2 and langs == "eng+heb" and alphabets.handles(source):
        # a book in French, Russian, Greek, Arabic...: its language's model (alphabets.py)
        got = alphabets.setup(source, TESSDATA)
        if got:
            TESSDATA, langs = got
            # (only when the book's other languages are not given: a book set to its one
            # language reads that language alone)
            if flow.script_of(source) is not flow.SCRIPTS["rtl_hebrew"] and also is None \
                    and _hebrew_too(work, pages, langs, heb):
                langs = f"{langs}+{heb}"     # Latin and Hebrew side by side: each read in its own letters
            print(f"reading the book as {source} with tesseract's '{langs}' model", flush=True)
        else:
            print(f"no model for {source} could be had; reading the book as before (eng+heb)", flush=True)
    mix = None
    if version >= 2 and mixed.normalize(source, also):
        mix = mixed.plan(source, also, langs, heb, TESSDATA)
        for note in mix.pop("notes"):
            print(f"note: {note}", flush=True)
        TESSDATA, langs, heb = mix.pop("tessdata"), mix.pop("langs"), mix.pop("heb")
        print(f"the book's other languages: {', '.join(mix['also'])} (reading with "
              f"'{heb if flow.script_of(source) is flow.SCRIPTS['rtl_hebrew'] else langs}')", flush=True)
    hebrew = flow.script_of(source) is flow.SCRIPTS["rtl_hebrew"]
    _retry_offline(layout_dir, [img for img, _ in pages], hebrew and rashi_mode != "off", bool(gkey))
    jobs += [(img, name, layout_dir, version, langs, dewarp, keep_lang, source, target,
              rashi_mode, heb, gkey, None, single, mix) for img, name in pages]
    if workers > 1 and version == 3 and hebrew and rashi_mode != "off":
        rashi.model_or_none(TESSDATA)   # downloaded once here, not by every worker at once
    out = _read_pages(jobs, workers, progress)
    if version == 3 and hebrew and rashi_mode != "off" and adapt != "off":
        lays = {lp: json.loads(lp.read_text(encoding="utf-8")) for lp in out}
        if not all(x.get("adapted") for x in lays.values()):
            base = rashi.model_or_none(TESSDATA)
            # tuned on an earlier run (some pages were read with it): the
            # same reader goes on; else the book is judged, and tuned if it needs it
            tuned = _adapt.tuned_model(work) if any(x.get("adapted") for x in lays.values()) else None
            if base is None:     # offline: no Rashi reader to tune
                tuned = None
            elif tuned:
                print("reading the new pages with the reader tuned to this book", flush=True)
            else:
                tuned = _adapt.tune(work, out, base, force=adapt == "on", library=library)
            if tuned:
                # read the pages again with the tuned model
                TESSDATA = str(models.combined([tuned.parent, Path(TESSDATA) if TESSDATA else None, base]))
                again = []
                for lp, job in zip(out, jobs):
                    old = lays[lp]
                    if old.get("adapted") or old.get("error"):
                        continue
                    again.append((*job[:1], old.get("source", job[0].name), *job[2:12],
                                  {"gutter": old.get("gutter"), "curl": old.get("curl")}, single, mix))
                _read_pages(again, workers, progress)
                # text the person typed for a spot, or other readers settled, stays
                from . import rescan as _rescan
                kept = sum(_rescan.carry_fixes(old, lp) for lp, old in lays.items()
                           if not (old.get("adapted") or old.get("error")))
                if kept:
                    print(f"{kept} spots settled before keep their text", flush=True)
    if second != "off" and version == 3 and hebrew:
        from . import second as _second
        _second.apply_layouts(out, second)
    finish(work, out, source=source, version=version, known_text=known_text, library=library)
    return out
