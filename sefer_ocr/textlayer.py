"""Use a PDF's own text layer (vFlat and other scanner apps write one) as a
second reading of each page, and keep the better reading word by word.

Scanner apps' OCR is often good for English but weak for Hebrew: it drops or
mangles vowel points, and some write Hebrew in visual (reversed) order. So
the text layer is never trusted on its own. Our OCR decides where the text
blocks are; each of our lines is matched to the text-layer line that reads
most alike (by text, so it works even after we turned or straightened the
page), and where the two disagree on a word the more plausible word wins:

* Hebrew: final letters (ך ם ן ף ץ) only at the end of a word, no Latin
  letters or digits inside a Hebrew word; our Hebrew reading wins ties.
* English: no digits or symbols inside a word, has a vowel; the text layer
  wins ties when our OCR was unsure of the line (confidence < 85).

The original readings stay in the layout (`text_ocr`, `text_layer`) so a
page can be checked by hand.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

from .layout import join_lines
from . import fileio

HEB = re.compile(r"[א-ת]")
LAT = re.compile(r"[A-Za-z]")
POINTS = re.compile(r"[֑-ׇ]")  # vowel points and cantillation
FINALS = set("ךםןףץ")
EDGE_PUNCT = "()[]{},.;:!?\"'“”‘’«»-–—״׳"


# --- reading the text layer -------------------------------------------------

def pdf_lines(pdf: Path, boxes: bool = False) -> list[list]:
    """The text-layer lines of every page (empty list for a page without
    text). boxes=True: (text, box) pairs, the box as shares of the page's
    width and height [x0, y0, x1, y1], whatever size the page is rendered at."""
    import pymupdf
    pages = []
    with pymupdf.open(pdf) as doc:
        for page in doc:
            lines = []
            w, h = max(1e-6, page.rect.width), max(1e-6, page.rect.height)
            for b in page.get_text("dict").get("blocks", []):
                for ln in b.get("lines", []):
                    t = "".join(sp.get("text", "") for sp in ln.get("spans", []))
                    t = re.sub(r"\s+", " ", unicodedata.normalize("NFC", t)).strip()
                    if t:
                        x0, y0, x1, y1 = ln.get("bbox", (0, 0, 0, 0))
                        lines.append((t, [x0 / w, y0 / h, x1 / w, y1 / h]) if boxes else t)
            pages.append(lines)
    return pages


def has_text_layer(pdf: Path, min_chars: int = 40) -> bool:
    return sum(len(t) for pg in pdf_lines(pdf) for t in pg) >= min_chars


def logical_order(line: str) -> str:
    """Hebrew stored in visual order (reversed) back into reading order:
    reverse the line, then turn Latin words and numbers back around."""
    rev = line[::-1]
    return re.sub(r"[A-Za-z0-9][A-Za-z0-9.,:/'\-]*[A-Za-z0-9]|[A-Za-z0-9]", lambda m: m.group(0)[::-1], rev)


# --- judging words ----------------------------------------------------------

def norm(tok: str) -> str:
    return POINTS.sub("", tok.strip(EDGE_PUNCT)).lower()


def plausible(tok: str) -> float:
    """How much a word looks like a real word (higher is better)."""
    core = tok.strip(EDGE_PUNCT)
    if not core:
        return 0.0
    letters = POINTS.sub("", core)
    heb, lat = len(HEB.findall(letters)), len(LAT.findall(letters))
    digits = sum(c.isdigit() for c in letters)
    odd = sum(1 for c in letters if not (c.isalnum() or c in "'\"’-״׳.,:"))
    s = 1.0 - 0.5 * odd
    if heb and lat:
        s -= 1.0  # one word in two scripts is an OCR error
    if heb:
        if any(c in FINALS for c in letters[:-1].rstrip("'\"׳״")):
            s -= 0.8  # a final letter inside the word: reversed or misread
        if letters[-1] in "כמנפצ" and heb >= 2:
            s -= 0.3  # word ends in a non-final form (sometimes right, mostly not)
        if digits:
            s -= 0.6
    elif lat:
        if digits:
            s -= 0.6
        if lat >= 4 and not re.search(r"[aeiouyAEIOUY]", letters):
            s -= 0.6
        if re.search(r"[a-z][A-Z]", letters):
            s -= 0.4
    return s


def _better_line_order(layer: str, ours: str) -> str:
    """The text-layer line in reading order: as stored, or reversed if it was visual."""
    if not HEB.search(layer):
        return layer
    flipped = logical_order(layer)
    def score(t):
        toks = t.split()
        return (SequenceMatcher(None, [norm(x) for x in toks], [norm(x) for x in ours.split()]).ratio()
                + 0.1 * sum(plausible(x) for x in toks if HEB.search(x)) / max(1, len(toks)))
    return flipped if score(flipped) > score(layer) else layer


def merge_line(ours: str, conf: float, layer: str) -> tuple[str, int]:
    """Our line and the text-layer line, merged word by word. Returns (text, words changed)."""
    a, b = ours.split(), layer.split()
    sm = SequenceMatcher(None, [norm(x) for x in a], [norm(x) for x in b], autojunk=False)
    out, changed = [], 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        A, B = a[i1:i2], b[j1:j2]
        if op == "equal":
            # same letters: keep whichever has the vowel points and punctuation
            for x, y in zip(A, B):
                out.append(y if len(POINTS.findall(y)) > len(POINTS.findall(x)) else x)
        elif op == "replace":
            pa = sum(plausible(x) for x in A) / len(A)
            pb = sum(plausible(y) for y in B) / len(B)
            hebrew = any(HEB.search(x) for x in A + B)
            take_layer = pb > pa + 0.05 or (abs(pb - pa) <= 0.05 and not hebrew and conf < 85)
            out += B if take_layer else A
            changed += len(B) if take_layer else 0
        elif op == "delete":  # we read words the text layer lacks
            out += A
        elif op == "insert":  # the text layer has words we missed
            if conf < 80 and all(plausible(y) >= 0.9 for y in B):
                out += B
                changed += len(B)
    return " ".join(out), changed


def similarity(x: str, y: str) -> float:
    return SequenceMatcher(None, [norm(t) for t in x.split()], [norm(t) for t in y.split()]).ratio()


# --- a whole page -----------------------------------------------------------

def _nearest(ln: dict, size, ties: list[int], layer_boxes: list) -> int:
    """Of text-layer lines that match a line equally well (the same words
    printed more than once on the page), the one printed where our line is."""
    bb = ln.get("bbox")
    W, H = (size or [0, 0])[:2]
    if not bb or not W or not H:
        return ties[0]
    cx, cy = (bb[0] + bb[2]) / 2 / W, (bb[1] + bb[3]) / 2 / H

    def dist(j: int) -> float:
        x0, y0, x1, y1 = layer_boxes[j]
        # the height on the page tells repeated lines apart; side by side, the column
        return abs((y0 + y1) / 2 - cy) + 0.25 * abs((x0 + x1) / 2 - cx)
    return min(ties, key=lambda j: (dist(j), j))


def reconcile(layout: dict, layer_lines: list[str], min_sim: float = 0.45,
              layer_boxes: list | None = None) -> dict:
    """Improves layout line and segment texts in place with the page's
    text-layer lines. A line whose words changed keeps what OCR read as
    "text_ocr", and the segment's text is built again from its lines, so
    passes that rebuild it later (and readers of the lines: the rebuilt
    page, the rescan check) have the corrections too. layer_boxes
    (pdf_lines(boxes=True)): where each text-layer line is on the page; used
    only to choose between text-layer lines that match equally well."""
    stats = {"layer_lines": len(layer_lines), "matched": 0, "words_changed": 0}
    if not layer_lines:
        layout["text_layer"] = stats
        return stats
    if layer_boxes is not None and len(layer_boxes) != len(layer_lines):
        layer_boxes = None
    used: set[int] = set()
    for seg in layout["segments"]:
        if seg["kind"] != "text":  # kept Hebrew is re-read by our Hebrew OCR and not translated
            continue
        layer_texts = []
        for ln in seg.get("lines", []):
            ours = ln["text"]
            best, ties = 0.0, []
            for j, cand in enumerate(layer_lines):
                if j in used:
                    continue
                s = similarity(ours, _better_line_order(cand, ours) if HEB.search(cand) else cand)
                if s > best:
                    best, ties = s, [j]
                elif s == best and ties:
                    ties.append(j)
            if not ties or best < min_sim:
                continue
            best_j = _nearest(ln, layout.get("size"), ties, layer_boxes) if len(ties) > 1 and layer_boxes else ties[0]
            used.add(best_j)
            stats["matched"] += 1
            layer = _better_line_order(layer_lines[best_j], ours)
            layer_texts.append(layer)
            merged, n = merge_line(ours, float(ln.get("conf", 0)), layer)
            stats["words_changed"] += n
            if merged != ours:
                ln["text_ocr"], ln["text"] = ours, merged
        if layer_texts:
            seg["text_ocr"] = seg["text"]
            seg["text_layer"] = " ".join(layer_texts)
            seg["text"] = join_lines(ln["text"] for ln in seg.get("lines", []))
    layout["text_layer"] = stats
    return stats


def apply_to_work(pdf: Path, work: Path) -> dict:
    """Reconciles every layout made from this PDF that has not been reconciled yet."""
    import json
    prefix = re.sub(r"\W+", "_", pdf.stem.strip()).strip("_").lower()
    pages = None
    total = {"pages": 0, "matched": 0, "words_changed": 0}
    for lp in sorted((work / "layout").glob(f"{prefix}_*.json")):
        m = re.fullmatch(re.escape(prefix) + r"_(\d+)", lp.stem)
        if not m:
            continue
        layout = json.loads(lp.read_text(encoding="utf-8"))
        if "text_layer" in layout:
            continue
        if pages is None:
            pages = pdf_lines(pdf, boxes=True)
        i = int(m.group(1)) - 1
        page = pages[i] if i < len(pages) else []
        st = reconcile(layout, [t for t, _ in page], layer_boxes=[b for _, b in page])
        fileio.write_json(lp, layout)
        total["pages"] += 1
        total["matched"] += st["matched"]
        total["words_changed"] += st["words_changed"]
    return total
