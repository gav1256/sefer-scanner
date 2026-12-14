"""Raised and lowered small text: superscripts (footnote and note markers
such as the ק"נד after a word in Pninei Simcha, or a ¹) and subscripts.

The page reader reads a raised marker as part of its line, and at its small
size gets it wrong (`?י"`, `797`). Here each text line is looked at on its
own: its letter band (the rows where the letter bodies are) is found from
the row profile of the ink, and a group of small blobs that sits wholly in
the upper half of that band, with no letter under it, is a superscript
(wholly below the middle of the band, with nothing over it: a subscript).
Each group is read on its own, enlarged, and kept only if it reads as a
short marker (a Hebrew numeral, digits, a letter or two, an asterisk).

The line keeps its text, with the marker's reading in place of what the
page reader made of it, and gets `marks`: [{kind: sup|sub, text, bbox,
word}], `word` being the index (0-based, in the line's text split on
spaces) of the token that is the marker.
"""
from __future__ import annotations

import re
from typing import Callable

import cv2
import numpy as np

from .layout import join_lines
from . import lexicon

from .lexicon import gematria

# what a marker may read as: a Hebrew numeral (with or without geresh or a
# full stop), digits, one or two Latin letters, an asterisk or dagger
MARK = re.compile(r"^[\(\[]?(?:[א-ת]{1,4}|\d{1,3}|[a-z]{1,2}|[*†‡])[\)\]]?$")
_PUNCT = "'\"׳״.,:;־-"


def band(ink: np.ndarray) -> tuple[int, int] | None:
    """(top, bottom) rows of the letter band of a one-line crop: where the
    row profile is at least a fifth of its peak. Hebrew letters have a heavy
    top stroke and base stroke, so the band is well marked."""
    prof = ink.astype(bool).sum(1)
    if prof.max() < 3:
        return None
    rows = np.nonzero(prof >= 0.2 * prof.max())[0]
    # the longest run of such rows (a quote mark row above is not the band)
    runs = np.split(rows, np.nonzero(np.diff(rows) > 1)[0] + 1)
    best = max(runs, key=len)
    return int(best[0]), int(best[-1]) + 1


def find(ink: np.ndarray, bbox: list[int], body: float) -> list[dict]:
    """Superscript and subscript groups of one line. ink: the page's binary
    ink (nonzero = ink), bbox: the line box in page pixels."""
    x0, y0, x1, y1 = bbox
    h = y1 - y0
    pad = int(round(0.5 * h))
    Y0, Y1 = max(0, y0 - pad), min(ink.shape[0], y1 + pad)
    crop = (ink[Y0:Y1, x0:x1] > 0).astype(np.uint8)
    if crop.size == 0 or crop.shape[1] < 3 * h:
        return []
    b = band(crop[y0 - Y0:y1 - Y0])
    if b is None:
        return []
    top, bot = b[0] + y0 - Y0, b[1] + y0 - Y0
    bh = bot - top
    if bh < 6:
        return []
    n, lab, st, _ = cv2.connectedComponentsWithStats(crop, 8)
    # letter-sized blobs in the band: what a raised group must not sit over
    body_cols = np.zeros(crop.shape[1], bool)
    cand = {"sup": [], "sub": []}
    short: list[tuple] = []
    for i in range(1, n):
        cx, cy, cw, ch, area = st[i]
        c0, c1 = cy, cy + ch
        if c0 <= top + 0.35 * bh and c1 >= bot - 0.15 * bh:
            # a letter of the line, top to base; a short one hanging from
            # the top could be a small ק or ר of a raised group
            if c0 <= top + 0.15 * bh and c0 >= top - 0.6 * bh and cw < 0.8 * bh and ch < 1.2 * bh \
                    and c1 <= bot + 0.05 * bh:
                short.append((cx, cy, cw, ch))
            else:
                body_cols[cx:cx + cw] = True
            continue
        if ch < 0.25 * bh or area < 0.02 * bh * bh:
            continue  # specks, vowel points
        if c0 <= top + 0.25 * bh and c1 < bot - 0.2 * bh and c0 >= top - 0.6 * bh:
            cand["sup"].append((cx, cy, cw, ch))
        elif c0 >= top + 0.35 * bh and c1 >= bot + 0.15 * bh and c1 <= bot + 0.9 * bh:
            cand["sub"].append((cx, cy, cw, ch))
    # short letters next to a raised group belong to it; the others are
    # letters of the line
    grown_in: list[tuple] = []
    grown = True
    while grown and cand["sup"]:
        grown = False
        for c in short[:]:
            if any(abs(c[0] - (o[0] + o[2])) < 0.3 * bh or abs(o[0] - (c[0] + c[2])) < 0.3 * bh
                   for o in cand["sup"]):
                cand["sup"].append(c)
                grown_in.append(c)
                short.remove(c)
                grown = True
    for c in short:
        body_cols[c[0]:c[0] + c[2]] = True
    strict = set(cand["sup"]) - set(grown_in)
    out = []
    for kind, cs in cand.items():
        cs.sort()
        groups: list[list[tuple]] = []
        for c in cs:
            if groups and c[0] - max(g[0] + g[2] for g in groups[-1]) < 0.45 * bh:
                groups[-1].append(c)
            else:
                groups.append([c])
        for g in groups:
            gx0 = min(c[0] for c in g)
            gx1 = max(c[0] + c[2] for c in g)
            gy0 = min(c[1] for c in g)
            gy1 = max(c[1] + c[3] for c in g)
            w = gx1 - gx0
            # a letter or more: one blob wider than a quote stroke, and
            # taller than a geresh
            if not any(c[2] >= 0.28 * bh and c[3] >= 0.38 * bh for c in g):
                continue
            if w < 0.35 * bh or w > 3.5 * bh or gy1 - gy0 > 1.5 * bh:
                continue
            if kind == "sup" and gy1 > bot + 0.05 * bh or kind == "sub" and gy0 < top + 0.1 * bh:
                continue
            # most of it small letters wholly above the base line (a word
            # with a yod in it is not)
            if kind == "sup" and 2 * sum(1 for c in g if c in strict) < len(g):
                continue
            # a group of small letters, or one small letter bigger than a
            # yod (which sits at the top of the band inside a word)
            if w < 0.8 * bh and not any(c[3] >= 0.5 * bh and c[2] >= 0.45 * bh for c in g):
                continue
            # nothing of the line's letters under (over) it
            if body_cols[gx0 + 1:gx1 - 1].mean() > 0.15 if gx1 - gx0 > 2 else True:
                continue
            # set off from the letters on both sides by more than the
            # space between letters (a yod or geresh at the end of a word,
            # ע' or י', touches its letter)
            gap = int(round(0.15 * bh))
            if body_cols[max(0, gx0 - gap):gx0].any() or body_cols[gx1:gx1 + gap].any():
                continue
            out.append({"kind": kind, "bbox": [int(x0 + gx0), int(Y0 + gy0), int(x0 + gx1), int(Y0 + gy1)],
                        "band": [int(Y0 + top), int(Y0 + bot)]})
    return out


def _token_spans(n_tokens: int, boxes: list | None, bbox: list[int], direction: str) -> list[tuple[float, float]]:
    """x-range of each token of the line: from the OCR word boxes when they
    match the tokens, else spread over the line's width by order."""
    if boxes and len(boxes) == n_tokens:
        return [(b[0], b[2]) for b in boxes]
    x0, x1 = bbox[0], bbox[2]
    step = (x1 - x0) / max(n_tokens, 1)
    spans = [(x0 + i * step, x0 + (i + 1) * step) for i in range(n_tokens)]
    return spans[::-1] if direction == "rtl" else spans


def place(line: dict, found: list[dict], readings: list[str | None], direction: str) -> None:
    """Put the read markers into the line: the token that covers a marker
    is replaced by the marker's reading (punctuation after it kept), or the
    reading is added as a token of its own beside the word it follows."""
    toks = line["text"].split()
    spans = _token_spans(len(toks), line.get("_wb"), line["bbox"], direction)
    marks = []
    for f, txt in sorted(zip(found, readings), key=lambda p: -p[0]["bbox"][0] if direction == "rtl"
                         else p[0]["bbox"][0]):
        if not txt:
            continue
        gx0, gx1 = f["bbox"][0], f["bbox"][2]
        gw = gx1 - gx0
        best, best_ov = None, 0.0
        for i, (a, b) in enumerate(spans):
            ov = min(b, gx1) - max(a, gx0)
            if ov > best_ov:
                best, best_ov = i, ov
        if best is not None and best_ov > 0.5 * gw:
            a, b = spans[best]
            core = toks[best].strip(_PUNCT + "()[]?")
            known = _known(core)
            if not known and (b - a <= 1.8 * gw + 4 or len(core) <= 4 and not re.search(r"[א-ת]{5,}", toks[best])):
                # the token is the marker (misread): keep its trailing
                # punctuation, which belongs to the sentence
                trail = re.search(r"[,.:;)\]]*$", toks[best]).group(0)
                toks[best] = txt + trail
                marks.append({"kind": f["kind"], "text": txt, "bbox": f["bbox"], "word": best})
                continue
        # read into a word or not read at all: add it after the word before
        # it (in reading order)
        if direction == "rtl":
            prev = [i for i, (a, b) in enumerate(spans) if a >= gx1 - 2]
        else:
            prev = [i for i, (a, b) in enumerate(spans) if b <= gx0 + 2]
        at = (max(prev) + 1) if prev else 0
        toks.insert(at, txt)
        spans.insert(at, (gx0, gx1))
        for m in marks:
            if m["word"] >= at:
                m["word"] += 1
        marks.append({"kind": f["kind"], "text": txt, "bbox": f["bbox"], "word": at})
    if marks:
        line["text"] = " ".join(toks)
        line["marks"] = sorted(marks, key=lambda m: m["word"])


def _known(word: str) -> bool:
    """A word of the word list (מן, חוץ): the marker was not read into it,
    it was missed, and the word stays."""
    if len(word) < 2 or not re.fullmatch(r"[א-ת\"'״׳]+", word):
        return False
    lex = lexicon.load()
    return bool(lex) and lex.get(word, 0) > 0 and value(word) is None


def clean(txt: str) -> str | None:
    """A marker's reading, or None when it does not read as one."""
    t = re.sub(r"\s+", "", txt or "")
    t = t.strip(_PUNCT)
    if not t or not MARK.match(t) or t in ("י", "ו"):
        return None  # a lone yod or vav is the tail of a word, not a marker
    return t


_FINALS = str.maketrans("ךםןףץ", "כמנפצ")
_NUMERAL = re.compile(r"^ת*[קרש]?(?:טו|טז|[יכלמנסעפצ]?[א-ט]?)$")
_UNITS = "אבגדהוזחט"
_TENS = "יכלמנסעפצ"
_HUNDREDS = "קרש"


def value(t: str) -> int | None:
    """The number a marker reads as: digits, or a Hebrew numeral written
    properly (hundreds, tens, units, each at most once: not יי or לר)."""
    if t.isdigit():
        return int(t)
    h = t.translate(_FINALS)
    if not h or not _NUMERAL.match(h) or h.endswith(("יה", "יו")):   # 15, 16 are טו, טז
        return None
    return gematria(h)


def numeral(n: int) -> str:
    """n in Hebrew letters (1-999; 15 and 16 as טו, טז)."""
    out = "ת" * (n // 400)
    n %= 400
    if n >= 100:
        out += _HUNDREDS[n // 100 - 1]
        n %= 100
    if n in (15, 16):
        return out + ("טו" if n == 15 else "טז")
    if n >= 10:
        out += _TENS[n // 10 - 1]
        n %= 10
    if n:
        out += _UNITS[n - 1]
    return out


def _dist(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def sequence(readings: list[str]) -> list[str | None]:
    """Note markers on a page run in sequence (קפד, קפה, קפו...). Keep the
    longest run of readings that rise by 1-3 in reading order; a reading
    that misses the run is corrected to the number it should be when it is
    one letter away from it (פז for קפז, ולח for קלח), else dropped. A lone
    marker (no run of two) is kept when it is the only reading on the page
    that is a number of two letters or more, or of digits."""
    vals = [value(r) if r else None for r in readings]
    kind = [r.isdigit() if r else None for r in readings]
    n = len(readings)
    best = [1 if v is not None else 0 for v in vals]
    prev = [-1] * n
    for j in range(n):
        if vals[j] is None:
            continue
        for i in range(j):
            # a run is all digits or all letters
            if vals[i] is not None and kind[i] == kind[j] and 1 <= vals[j] - vals[i] <= 3 \
                    and best[i] + 1 > best[j]:
                best[j], prev[j] = best[i] + 1, i
    out: list[str | None] = [None] * n
    chain = []
    if n and max(best) >= 2:
        j = max(range(n), key=lambda k: best[k])
        while j >= 0:
            chain.append(j)
            j = prev[j]
        chain.reverse()
        # a run of one-letter or one-digit readings is believed only when
        # it is a good share of what was read: small raised letters of a
        # Rashi-script page read as single letters and digits make chance runs
        read = sum(1 for r in readings if r)
        if sum(1 for c in chain if len(readings[c]) >= 2) < 2 and len(chain) < 0.3 * read:
            chain = []
        # markers mostly go up by one (a step of two or three is a missed one)
        elif sum(1 for a, b in zip(chain, chain[1:]) if vals[b] - vals[a] == 1) < (len(chain) - 1) / 2:
            chain = []
    if not chain:
        # no run: one marker alone on the page is believed; two or more
        # that do not run in sequence are letters of the text
        ok = [i for i, r in enumerate(readings) if vals[i] is not None and (len(r) >= 2 or r.isdigit())]
        if len(ok) == 1:
            out[ok[0]] = readings[ok[0]]
        return out
    for i in chain:
        out[i] = readings[i]
    digits = readings[chain[0]].isdigit()
    for i in range(n):
        if out[i] is not None or not readings[i]:
            continue
        before = [c for c in chain if c < i]
        after = [c for c in chain if c > i]
        lo = vals[before[-1]] if before else None
        hi = vals[after[0]] if after else None
        k = sum(1 for x in range(before[-1] + 1 if before else 0, i) if out[x] is not None) if before else 0
        v = vals[i]
        last = lo + k if lo is not None else None
        placed = [vals[x] if out[x] == readings[x] else value(out[x]) for x in range(i) if out[x] is not None]
        if lo is None and placed:
            last = placed[-1]
        if v is not None and (last is None or 1 <= v - last <= 4) and (hi is None or v < hi) \
                and (lo is not None or hi - v <= 4):
            out[i] = readings[i]  # fits between its neighbours as read
            continue
        if len(chain) < 3 and sum(1 for c in chain if len(readings[c]) >= 2) < 2:
            continue    # too short a run to correct readings by
        exp = lo + 1 + k if lo is not None else (hi - (after[0] - i) if hi is not None else None)
        if exp is None or exp < 1 or (hi is not None and exp >= hi):
            continue
        want = str(exp) if digits else numeral(exp)
        r = readings[i].translate(_FINALS)
        if r == want or _dist(r, want) <= 1 or _dist(r, want.lstrip(_HUNDREDS + "ת")) <= 1 and len(r) >= 2:
            out[i] = want
    return out


def apply(ink: np.ndarray, segments: list[dict], read: Callable[[list[list[int]]], list[str]],
          direction: str = "rtl") -> int:
    """Find, read and place the superscripts and subscripts of every text
    line. read(boxes) reads each box (page pixels) on its own and returns
    the texts. Returns how many markers were placed."""
    todo = []
    for sg in segments:
        if sg.get("kind") == "skip":
            continue
        for ln in sg.get("lines", []):
            fs = find(ink, ln["bbox"], ln.get("body") or ln["height"])
            fs.sort(key=lambda f: -f["bbox"][2] if direction == "rtl" else f["bbox"][0])
            if fs:
                todo.append((sg, ln, fs))
    boxes = [f["bbox"] for _, _, fs in todo for f in fs]
    if not boxes:
        return 0
    texts = sequence([clean(t) or "" for t in read(boxes)])
    k = 0
    n = 0
    for sg, ln, fs in todo:
        rd = texts[k:k + len(fs)]
        k += len(fs)
        place(ln, fs, rd, direction)
        n += len(ln.get("marks", []))
    for sg in segments:
        if any("marks" in ln for ln in sg.get("lines", [])):
            sg["text"] = join_lines(ln["text"] for ln in sg["lines"] if ln["text"])
    return n
