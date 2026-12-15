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


def find(ink: np.ndarray, bbox: list[int], body: float, loose: bool = False) -> list[dict]:
    """Superscript and subscript groups of one line. ink: the page's binary
    ink (nonzero = ink), bbox: the line box in page pixels. loose: a group
    need not be set off from the letters beside it (a marker set tight
    against its word): for the second look, where the page's notes say a
    marker must be (second_look)."""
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
            if not loose and (body_cols[max(0, gx0 - gap):gx0].any() or body_cols[gx1:gx1 + gap].any()):
                continue
            out.append({"kind": kind, "bbox": [int(x0 + gx0), int(Y0 + gy0), int(x0 + gx1), int(Y0 + gy1)],
                        "band": [int(Y0 + top), int(Y0 + bot)]})
    return out


def find_raised(ink: np.ndarray, bbox: list[int], body: float) -> list[dict]:
    """Raised groups of one line by where their ink stands, not by white
    space round them: a marker set tight against its word joins the word's
    ink (one blob), so find() never sees it. Looked at column by column, a
    marker is a run of columns whose ink ends well above the base line
    (letters go down to it; a yod does not, but a yod hangs from the top
    of the letter band) and begins above the band, over more columns
    than the neck of a lamed. Each run: {"kind":
    "sup", "bbox", "band"}, as find() gives. For the second look only
    (second_look), where the page's notes say which numbers to expect."""
    if ink is None:
        return []
    x0, y0, x1, y1 = bbox
    h = y1 - y0
    pad = int(round(0.5 * h))
    Y0, Y1 = max(0, y0 - pad), min(ink.shape[0], y1 + pad)
    crop = ink[Y0:Y1, x0:x1] > 0
    if crop.size == 0 or crop.shape[1] < 3 * h:
        return []
    b = band(crop[y0 - Y0:y1 - Y0])
    if b is None:
        return []
    top, bot = b[0] + y0 - Y0, b[1] + y0 - Y0
    bh = bot - top
    if bh < 6:
        return []
    r0 = max(0, int(top - 0.6 * bh))       # (higher up are the tails of the line above)
    part = crop[r0:bot + 1]
    has = part.any(0)
    first = np.where(has, part.argmax(0), 0) + r0                           # top ink row of each column
    last = np.where(has, part.shape[0] - 1 - part[::-1].argmax(0), 0) + r0  # bottom ink row
    floating = has & (last <= top + 0.68 * bh)
    out = []
    cols = np.nonzero(floating)[0]
    if not len(cols):
        return []
    gap = max(1, int(round(0.12 * bh)))
    runs = np.split(cols, np.nonzero(np.diff(cols) > gap)[0] + 1)
    for run in runs:
        c0, c1 = int(run[0]), int(run[-1]) + 1
        if has[c0:c1].mean() < 0.6 or not floating[c0:c1][has[c0:c1]].all():
            continue        # a letter stands inside the run
        t, bt = int(first[run].min()), int(last[run].max()) + 1
        w, hh = c1 - c0, bt - t
        if t <= r0 or part[0, c0:c1].any():
            continue        # cut by the top of the strip: it hangs down from the line above
        # most of it begins above the band, and that part is wider than the neck of a lamed
        # (a lamed and the yod after it make such a run too)
        up = int((first[c0:c1][has[c0:c1]] <= top - 0.12 * bh).sum())
        if up < 0.6 * int(has[c0:c1].sum()) or up < 0.27 * bh:
            continue
        if t > top - 0.12 * bh or hh < 0.42 * bh or hh > 1.2 * bh or w < 0.22 * bh or w > 3.5 * bh:
            continue
        out.append({"kind": "sup", "bbox": [int(x0 + c0), int(Y0 + t), int(x0 + c1), int(Y0 + bt)],
                    "band": [int(Y0 + top), int(Y0 + bot)], "raised": True})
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


_JUNK_END = re.compile(r"[\"'׳״“”*?°^]+$")
_JUNK_START = re.compile(r"^[\"'׳״“”*?°^]+")


def _without_marker(tok: str, at_end: bool) -> tuple[str, str] | None:
    """A token that holds a word and what the page reader made of the
    raised marker beside it (הזמן", הלביי, כלוםי",): (the word, the stops
    after it), or None when the token does not read as a word with a
    marker's leavings. at_end: the marker stands after the word."""
    lex = lexicon.load()
    m = re.match(r"^([(\[]*)(.*?)([,.:;!?)\]]*)$", tok)
    lead, core, trail = m.groups()
    if not at_end:
        junk = _JUNK_START.search(core)
        word = core[junk.end():] if junk else core
        if lex and word and lex.get(word, 0) < lexicon.MIN_COUNT and not junk:
            for k in (1, 2):
                if len(word) - k >= 2 and set(word[:k]) <= set("יו") and lex.get(word[k:], 0) >= lexicon.MIN_COUNT:
                    word, junk = word[k:], True
                    break
        ok = bool(word) and (bool(junk) or bool(lex) and lex.get(_bare(word), 0) >= lexicon.MIN_COUNT)
        return (lead + word, trail) if ok else None
    junk = _JUNK_END.search(core)
    word = core[:junk.start()] if junk else core
    if lex and word and lex.get(_bare(word), 0) < lexicon.MIN_COUNT:
        # the marker's small letters read as a yod or vav or two on the end of the word
        for k in (1, 2):
            if len(word) - k >= 2 and set(word[-k:]) <= set("יו") and lex.get(_bare(word[:-k]), 0) >= lexicon.MIN_COUNT:
                word, junk = word[:-k], True
                break
    ok = bool(word) and len(_bare(word)) >= 2 and (bool(junk) or bool(lex) and lex.get(_bare(word), 0) >= lexicon.MIN_COUNT)
    return (lead + word, trail) if ok else None


def _bare(word: str) -> str:
    return re.sub(r"[^א-ת]", "", word)


def place(line: dict, found: list[dict], readings: list[str | None], direction: str) -> None:
    """Put the read markers into the line: the token that covers a marker
    is replaced by the marker's reading (punctuation after it kept), or the
    reading is added as a token of its own after the word it follows. A
    token that holds the word and the marker (the page reader took the
    marker for a quote mark on the word, or left it out of the text but
    inside the word's box) keeps the word, and the marker goes on the side
    of it where it stands in print. Marks the line already has stay.
    Each mark notes how to take it out again ("was": [the token it was
    read from, where that token stands: 0 the marker's own place, -1 the
    word before, 1 the word after], or None for a marker put in as a token
    of its own): see unplace."""
    toks = line["text"].split()
    boxes = line.get("_wb")
    real = bool(boxes) and len(boxes) == len(toks)      # spans are the reader's own word boxes
    spans = _token_spans(len(toks), boxes, line["bbox"], direction)
    old = [dict(m) for m in line.get("marks", [])]
    marks = []

    def insert(at, txt, f, was=None, beside=0):
        toks.insert(at, txt)
        spans.insert(at, (f["bbox"][0], f["bbox"][2]))
        if real:
            boxes.insert(at, list(f["bbox"]))
        for m in marks + old:
            if m["word"] >= at:
                m["word"] += 1
        m = {"kind": f["kind"], "text": txt.rstrip(",.:;!?)]"), "bbox": f["bbox"], "word": at}
        # how to take the marker out again (unplace): the token it was cut from, and where that stands
        m["was"] = [was, beside] if was is not None else None
        marks.append(m)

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
        if best is not None and best_ov > 0.5 * gw and not any(m["word"] == best for m in marks + old):
            a, b = spans[best]
            wide = b - a > 1.8 * gw + 4
            if real and wide:
                # the word's box takes in the marker: on which side of the word does it stand?
                after = ((gx0 + gx1) / 2 < (a + b) / 2) == (direction == "rtl")
                kept = _without_marker(toks[best], after)
                if kept:
                    word, trail = kept
                    was = toks[best]
                    if after:
                        toks[best] = word
                        insert(best + 1, txt + trail, f, was, -1)
                    else:
                        toks[best] = word + trail
                        insert(best, txt, f, was, 1)
                    continue
            core = toks[best].strip(_PUNCT + "()[]?")
            known = _known(core)
            if not known and (not wide or len(core) <= 4 and not re.search(r"[א-ת]{5,}", toks[best])):
                # the token is the marker (misread): keep its trailing
                # punctuation, which belongs to the sentence
                trail = re.search(r"[,.:;)\]]*$", toks[best]).group(0)
                was = toks[best]
                toks[best] = txt + trail
                marks.append({"kind": f["kind"], "text": txt, "bbox": f["bbox"], "word": best, "was": [was, 0]})
                continue
        # read into a word or not read at all: add it after the word before
        # it (in reading order)
        if direction == "rtl":
            prev = [i for i, (a, b) in enumerate(spans) if a >= gx1 - 2]
        else:
            prev = [i for i, (a, b) in enumerate(spans) if b <= gx0 + 2]
        insert((max(prev) + 1) if prev else 0, txt, f)
    if marks:
        line["text"] = " ".join(toks)
        line["marks"] = sorted(old + marks, key=lambda m: m["word"])


def unplace(line: dict, mark: dict) -> bool:
    """Take a marker out of its line again (it was no marker: stray): the
    line's text is put back as the page reader had it at that spot, the
    mark is dropped, and the word numbers of the other marks and of the
    quote marks put back ("quotes") follow. False when the mark does not
    say how (a layout made before "was" was kept) or the text has changed
    since: the line is then left alone."""
    if "was" not in mark or mark not in line.get("marks", []):
        return False
    toks = (line.get("text") or "").split()
    w = mark["word"]
    if not 0 <= w < len(toks) or not toks[w].startswith(mark["text"]):
        return False
    was = mark["was"]
    if was is not None and was[1] and not 0 <= w + was[1] < len(toks):
        return False
    if was is None:
        del toks[w]
        gone = w
    elif was[1] == 0:
        toks[w] = was[0]
        gone = None
    else:
        toks[w + was[1]] = was[0]
        del toks[w]
        gone = w
    line["marks"] = [m for m in line["marks"] if m is not mark]
    if gone is not None:
        for m in line["marks"]:
            if m["word"] > gone:
                m["word"] -= 1
        for q in line.get("quotes", []):
            if q[0] > gone:
                q[0] -= 1
    if not line["marks"]:
        del line["marks"]
    line["text"] = " ".join(toks)
    return True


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


# ------------------------------------------------------------ notes and markers
# A note opens with its number and a stop (יב. / 12. / יב)); the marker in
# the text carries the same number. So the notes of a page say which
# markers its text must hold.
DEBUG = False
_NOTE = re.compile(r"^[(\[]?([א-ת]{1,4}|\d{1,3})[.)\]]$")


def _side(sg: dict) -> str:
    """The page of a spread a box is on (the first part of its stream id)."""
    return str(sg.get("stream") or "").split(":")[0]


def note_numbers(segments: list[dict]) -> list[dict]:
    """The notes that open on the page: lines whose first token is a number
    with a stop, in a run that rises (יב. יג. טו.), each {"n", "label",
    "seg", "line" (index in the box), "ln"}. One page of a spread at a
    time. A numbered list in the text gives a run too: the caller believes
    a run only when a marker of the page calls one of its numbers."""
    out = []
    sides: dict[str, list[dict]] = {}
    for sg in segments:
        if sg.get("kind") != "text" or sg.get("role") in ("head", "foot", "pageno"):
            continue
        for li, ln in enumerate(sg.get("lines", [])):
            t = (ln.get("text") or "").split()
            m = _NOTE.match(t[0]) if len(t) >= 2 else None
            v = value(m.group(1)) if m else None
            if v:
                sides.setdefault(_side(sg), []).append({"n": v, "label": m.group(1), "seg": sg, "line": li, "ln": ln,
                                                        "digits": m.group(1).isdigit()})
    for cands in sides.values():
        best = [1] * len(cands)
        prev = [-1] * len(cands)
        for j in range(len(cands)):
            for i in range(j):
                if cands[i]["digits"] == cands[j]["digits"] and 1 <= cands[j]["n"] - cands[i]["n"] <= 3 \
                        and best[i] + 1 > best[j]:
                    best[j], prev[j] = best[i] + 1, i
        if not cands or max(best) < 2:
            continue
        j = max(range(len(cands)), key=lambda k: best[k])
        chain = []
        while j >= 0:
            chain.append(cands[j])
            j = prev[j]
        out += chain[::-1]
    return out


def read_note_digits(segments: list[dict], read: Callable[[list[list[int]]], list[str]]) -> int:
    """Notes numbered in digits: the page reader, reading Hebrew, makes
    letters of the number a note opens with (56. read אצ.). On a page whose
    markers or notes are in digits, the first token of each footnote line
    that looks like a misread number (a few characters and a stop) is read
    again on its own, and taken when it then reads as digits. Returns the
    tokens changed."""
    digit_page = any(m["text"].isdigit() for sg in segments for ln in sg.get("lines", []) for m in ln.get("marks", [])) \
        or any(n["digits"] for n in note_numbers(segments))
    if not digit_page:
        return 0
    todo = []
    for sg in segments:
        if sg.get("kind") != "text" or sg.get("role") != "footnote":
            continue
        for ln in sg.get("lines", []):
            t = (ln.get("text") or "").split()
            wb = ln.get("_wb")
            if len(t) >= 2 and wb and len(wb) == len(t) and re.match(r"^[^\s\d]{1,3}[.)]$", t[0]) \
                    and not any(m["word"] == 0 for m in ln.get("marks", [])):
                todo.append((sg, ln, t))
    if not todo:
        return 0
    changed = 0
    for (sg, ln, t), r in zip(todo, read([ln["_wb"][0] for _, ln, _ in todo])):
        r = re.sub(r"\s+", "", r or "").rstrip(".,:)")
        if r.isdigit() and 1 <= len(r) <= 3 and int(r) > 0:
            ln["text"] = " ".join([r + t[0][-1]] + t[1:])
            changed += 1
    return changed


def _label(n: int, digits: bool) -> str:
    return str(n) if digits else numeral(n)


BY_COUNT = True      # second_look: numbers no group reads as, taken by count (_by_count)


def _by_count(cands: list, rd: list, took: dict[int, int], k: int, digits: bool) -> dict[int, int]:
    """Numbers of a run that no group read as, taken by their count: between
    two markers that are settled (read as their numbers, or the ends of the
    stretch searched) the notes call for m more numbers, and exactly m
    raised groups stand there that were found by the strict test or by
    where their ink stands (not by the looser test: a yod, the top of a
    lamed) and that the reader could make nothing of (a single small letter
    set tight against its word). They are those markers, in order. (Groups
    that read as other letters were taken too at first: 2 right, 2 wrong
    on the synthetic note books; unread ones alone: 2 right, 0 wrong.) cands: (position, line, found) in
    reading order; rd: their readings; took: candidate -> index in the
    run; k: the numbers of the run. Returns the pairs to add."""
    out: dict[int, int] = {}
    ends = sorted(took.items()) + [(len(cands), k)]
    i0, j0 = -1, -1
    for i1, j1 in ends:
        need = list(range(j0 + 1, j1))
        if need:
            groups: list[list[int]] = []        # one marker found twice (both tests) counts once
            for i in range(i0 + 1, i1):
                _, ln, f = cands[i]
                r = rd[i] or ""
                if not f.get("_strict") or (r and (r.isdigit() != digits or len(r) > 3)):
                    continue
                b = f["bbox"]
                if any(cands[t][1] is ln and min(cands[t][2]["bbox"][2], b[2]) - max(cands[t][2]["bbox"][0], b[0]) > 0
                       for t in took):
                    continue
                if groups and cands[groups[-1][-1]][1] is ln and any(
                        min(cands[g][2]["bbox"][2], b[2]) - max(cands[g][2]["bbox"][0], b[0]) > 0 for g in groups[-1]):
                    groups[-1].append(i)
                else:
                    groups.append([i])
            if DEBUG:
                print("by count", need, [[(rd[i], cands[i][2]["bbox"]) for i in g] for g in groups], flush=True)
            # (a group the reader made letters of is a letter of the text, or a marker
            # that would have been taken by its reading: only groups it could not read count)
            groups = [g for g in groups if any(not rd[i] for i in g)]
            if len(groups) == len(need):
                for g, j in zip(groups, need):
                    # (the group as its ink stands, when both tests found it)
                    out[max(g, key=lambda i: bool(cands[i][2].get("raised")))] = j
        i0, j0 = i1, j1
    return out


def second_look(ink: np.ndarray, segments: list[dict], read: Callable[[list[list[int]]], list[str]],
                direction: str = "rtl", notes: list[dict] | None = None,
                read_digits: Callable[[list[list[int]]], list[str]] | None = None) -> int:
    """Markers the first pass missed, where the page's notes say they must
    be: notes 12, 13, 14, 15 open on the page and the text has markers 12,
    13, 15, so a marker 14 stands between 13 and 15. That stretch of the
    text is searched again with the looser test (find(loose=True): a
    marker set tight against its word) and by where the ink stands
    (find_raised: one that joins its word's ink), and each small raised
    group is read (on a page numbered in digits, by read_digits);
    a group is the marker when it reads as the number expected, in order.
    Numbers no group reads as are then taken by count where exactly as
    many unread raised groups stand between two settled markers
    (_by_count; "how": "count"). (Tried and left out: one letter off,
    which is the next number, קיב for קיג; and the count over the groups of
    the looser test: 1 right, 3 wrong on the synthetic note books.) Only on a
    page where a marker already calls one of the notes, or whose notes
    the layout holds to be footnotes. Returns the markers added (each has
    "how": "notes", or "count")."""
    notes = note_numbers(segments) if notes is None else notes
    added = 0
    for side in sorted({_side(n["seg"]) for n in notes}):
        mine = [n for n in notes if _side(n["seg"]) == side]
        digits = mine[0]["digits"]
        first_note = min(n["ln"]["bbox"][1] for n in mine)
        note_segs = {id(n["seg"]) for n in mine}
        # the text the markers stand in: above the notes, in reading order
        lines = [ln for sg in segments if sg.get("kind") == "text" and _side(sg) == side
                 and id(sg) not in note_segs and sg.get("role") not in ("head", "foot", "pageno")
                 for ln in sg.get("lines", []) if ln["bbox"][3] <= first_note + 2]
        have = {}       # number -> (line index, x)
        for k, ln in enumerate(lines):
            for m in ln.get("marks", []):
                v = value(m["text"])
                if m["kind"] == "sup" and v is not None and m["text"].isdigit() == digits:
                    have.setdefault(v, (k, (m["bbox"][0] + m["bbox"][2]) / 2))
        want = [n["n"] for n in mine]
        if not any(v in have for v in want) and not all(n["seg"].get("role") == "footnote" for n in mine):
            continue        # nothing ties these numbers to markers: a numbered list
        missing = [v for v in want if v not in have]
        anchored = any(v in have for v in want)

        def pos(k, x):      # reading order: line, then along the line
            return (k, -x if direction == "rtl" else x)

        def below(v):       # the nearest marker found with a smaller number
            return max((h for h in have if h < v), default=None)
        # runs of missing numbers between two markers that were found
        runs: list[list[int]] = []
        for v in missing:
            if runs and below(runs[-1][0]) == below(v):
                runs[-1].append(v)
            else:
                runs.append([v])
        for run in runs:
            lo = below(run[0])
            his = [h for h in have if h > run[-1]]
            # (before the page's first marker: a note may also be called from the page before)
            start = pos(*have[lo]) if lo is not None else (-1, 0)
            end = pos(*have[min(his)]) if his else (len(lines), 0)
            if end <= start:
                continue
            cands = []
            for k in range(max(0, start[0]), min(len(lines), end[0] + 1)):
                ln = lines[k]
                held = [m["bbox"] for m in ln.get("marks", [])]
                strict = find(ink, ln["bbox"], ln.get("body") or ln["height"])
                for f in find(ink, ln["bbox"], ln.get("body") or ln["height"], loose=True):
                    x = (f["bbox"][0] + f["bbox"][2]) / 2
                    if f["kind"] != "sup" or not start < pos(k, x) < end:
                        continue
                    if any(min(b[2], f["bbox"][2]) - max(b[0], f["bbox"][0]) > 0 for b in held):
                        continue
                    f["_strict"] = any(g["bbox"] == f["bbox"] for g in strict)
                    cands.append((pos(k, x), ln, f))
                # ... and those set so tight that they join the word's ink (by where the ink stands)
                for f in find_raised(ink, ln["bbox"], ln.get("body") or ln["height"]):
                    x = (f["bbox"][0] + f["bbox"][2]) / 2
                    if not start < pos(k, x) < end:
                        continue
                    if any(min(b[2], f["bbox"][2]) - max(b[0], f["bbox"][0]) > 0 for b in held):
                        continue
                    f["_strict"] = True
                    cands.append((pos(k, x), ln, f))
            if not cands or len(cands) > 90:
                continue
            cands.sort(key=lambda c: c[0])
            raw = (read_digits if digits and read_digits else read)([f["bbox"] for _, _, f in cands])
            rd = [clean(t) for t in raw]
            if DEBUG:
                print("second look", run, [(r, f["_strict"], f["bbox"]) for r, (_, _, f) in zip(rd, cands)], flush=True)
            labels = [_label(v, digits) for v in run]

            def fits(i, lab):
                # it reads as the number. A group found only by the looser test (a yod,
                # the top of a lamed beside a word) must be a number of two letters or more
                r = rd[i]
                if not r or r.isdigit() != digits:
                    return False
                r = r.translate(_FINALS)
                if not cands[i][2]["_strict"]:
                    return r == lab and len(lab) >= 2
                return r == lab     # (one letter off is the next number: קיב, קיג)
            # the most numbers of the run matched, in order
            n, k = len(cands), len(run)
            T = [[0] * (k + 1) for _ in range(n + 1)]
            for i in range(n - 1, -1, -1):
                for j in range(k - 1, -1, -1):
                    T[i][j] = max(T[i + 1][j], T[i][j + 1], T[i + 1][j + 1] + 1 if fits(i, labels[j]) else 0)
            took: dict[int, int] = {}      # candidate -> index in run
            i = j = 0
            while i < n and j < k:
                if fits(i, labels[j]) and T[i][j] == T[i + 1][j + 1] + 1:
                    took[i] = j
                    i, j = i + 1, j + 1
                elif T[i + 1][j] >= T[i][j + 1]:
                    i += 1
                else:
                    j += 1
            if not anchored and len(took) < 2:
                continue    # footnotes that no marker calls yet: one reading alone is not believed
            anchored = True
            if BY_COUNT:
                counted = _by_count(cands, rd, took, k, digits)
                for i in counted:
                    cands[i][2]["_count"] = True
                took.update(counted)
            by_line: dict[int, list] = {}
            counted_boxes = [cands[i][2]["bbox"] for i in took if cands[i][2].pop("_count", False)]
            for i, j in took.items():
                _, ln, f = cands[i]
                f.pop("_strict", None)
                f.pop("raised", None)
                by_line.setdefault(id(ln), [ln, [], []])
                by_line[id(ln)][1].append(f)
                by_line[id(ln)][2].append(labels[j])
            for ln, fs, labs in by_line.values():
                before = {tuple(m["bbox"]) for m in ln.get("marks", [])}
                place(ln, fs, labs, direction)
                for m in ln.get("marks", []):
                    if tuple(m["bbox"]) not in before:
                        # "count": taken by the count of the notes, not read (_by_count)
                        m["how"] = "count" if m["bbox"] in counted_boxes else "notes"
                        added += 1
            # the markers just placed bound the next run
            for i, j in took.items():
                _, ln, f = cands[i]
                have[run[j]] = (lines.index(ln), (f["bbox"][0] + f["bbox"][2]) / 2)
    return added


def link(segments: list[dict], notes: list[dict] | None = None) -> int:
    """Join markers and notes of one page by their number: the line a note
    opens on gets "note": n, and a marker whose number has its note on the
    page gets "note": n too. (A note on the next page, a note that runs
    over the page: the book-level pass of the app joins those.) Only on a
    page where a marker calls one of the notes, or whose notes the layout
    holds to be footnotes. Returns the markers joined."""
    notes = note_numbers(segments) if notes is None else notes
    n = 0
    for side in sorted({_side(x["seg"]) for x in notes}):
        mine = {x["n"]: x for x in notes if _side(x["seg"]) == side}
        digits = next(iter(mine.values()))["digits"]
        # (a raised number that opens a note's own line is that note's number, not a call)
        ms = [m for sg in segments if _side(sg) == side for ln in sg.get("lines", []) for m in ln.get("marks", [])
              if m["kind"] == "sup" and m["text"].isdigit() == digits and value(m["text"]) in mine
              and not (m["word"] == 0 and mine[value(m["text"])]["ln"] is ln)]
        if not ms and not all(x["seg"].get("role") == "footnote" for x in mine.values()):
            continue
        for x in mine.values():
            x["ln"]["note"] = x["n"]
        for m in ms:
            m["note"] = value(m["text"])
            n += 1
    return n


def apply(ink: np.ndarray, segments: list[dict], read: Callable[[list[list[int]]], list[str]],
          direction: str = "rtl") -> int:
    """Find, read and place the superscripts and subscripts of every text
    line. read(boxes) reads each box (page pixels) on its own and returns
    the texts. Returns how many markers were placed. (notes_pass() looks
    again once the page's footnotes are known.)"""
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
    n = 0
    if boxes:
        texts = sequence([clean(t) or "" for t in read(boxes)])
        k = 0
        for sg, ln, fs in todo:
            rd = texts[k:k + len(fs)]
            k += len(fs)
            place(ln, fs, rd, direction)
            n += len(ln.get("marks", []))
    for sg in segments:
        if any("marks" in ln for ln in sg.get("lines", [])):
            sg["text"] = join_lines(ln["text"] for ln in sg["lines"] if ln["text"])
    return n


def notes_pass(ink: np.ndarray, segments: list[dict], read: Callable[[list[list[int]]], list[str]],
               direction: str = "rtl", read_digits: Callable[[list[list[int]]], list[str]] | None = None) -> int:
    """After the page's furniture is known (elements.analyse: which boxes
    are footnotes): note numbers in digits read again (read_note_digits),
    markers the first pass missed looked for where the notes say they are
    (second_look), markers and notes joined by number (link). read_digits:
    a reader of digits for the note numbers (default: read). Returns the
    markers added."""
    before = {id(ln): ln.get("text") for sg in segments for ln in sg.get("lines", [])}
    read_note_digits(segments, read_digits or read)
    notes = note_numbers(segments)
    n = 0
    if notes:
        n = second_look(ink, segments, read, direction, notes, read_digits)
        link(segments, notes)
    for sg in segments:
        if any(before[id(ln)] != ln.get("text") for ln in sg.get("lines", [])):
            sg["text"] = join_lines(ln["text"] for ln in sg["lines"] if ln["text"])
    return n


# ------------------------------------------------------------ stray markers
# A word or a seif letter read as a raised marker (רי after והרי, של, a 7)
# stands alone: the page has no run of markers, no note of the page or the
# next opens with its number, and the book's markers do not pass through
# it. Known only once the whole book is read.
CHAIN_PAGES = 20     # a book's lone markers run on within this many pages of each other
CHAIN_MIN = 4        # ... and at least this many of them make a run


def _page_marks(segments: list[dict]) -> list[tuple[dict, dict, dict]]:
    return [(sg, ln, m) for sg in segments for ln in sg.get("lines", []) for m in ln.get("marks", [])
            if m.get("kind") == "sup"]


def stray(pages: list[list[dict]]) -> list[list[dict]]:
    """Which raised markers of a book are not markers. pages: the segments
    of each page in order. Returns, per page, the marks (the dicts of the
    layout) to drop. A marker stays when
    * it is joined to a note ("note"), or a note of its page or of the next
      page opens with its number;
    * another marker of the page is within three of it (a run);
    * it was found by the notes ("how": "notes" or "count");
    * it is on the last page given (its notes may be on a page not read yet);
    * a marker of the page before or after is within four of it; or
    * it stands in a run of lone markers through the book: at least
      CHAIN_MIN of them, each within CHAIN_PAGES pages of the last and
      higher by no more than the pages between allow (endnotes: one
      marker every few pages, their notes elsewhere)."""
    info = []       # (page, mark, value, digits, kept)
    notes = [{(x["n"], x["digits"]) for x in note_numbers(segs)} for segs in pages]
    for i, segs in enumerate(pages):
        ms = [m for _, _, m in _page_marks(segs)]
        vals = [(value(m["text"]), m["text"].isdigit()) for m in ms]
        for j, m in enumerate(ms):
            v, d = vals[j]
            if v is None:
                info.append((i, m, None, d, True))      # an asterisk, a letter: not judged here
                continue
            kept = bool(m.get("note")) or m.get("how") in ("notes", "count") or (v, d) in notes[i] or i == len(pages) - 1 \
                or (i + 1 < len(pages) and (v, d) in notes[i + 1]) \
                or any(k != j and u is not None and e == d and 1 <= abs(u - v) <= 3 for k, (u, e) in enumerate(vals))
            info.append((i, m, v, d, kept))
    kept_at: dict[int, list[tuple[int, bool]]] = {}
    for i, m, v, d, kept in info:
        if kept and v is not None:
            kept_at.setdefault(i, []).append((v, d))
    loose = []
    for k, (i, m, v, d, kept) in enumerate(info):
        if kept:
            continue
        if any(e == d and 1 <= abs(u - v) <= 4 for p in (i - 1, i + 1) for u, e in kept_at.get(p, [])):
            continue
        loose.append(k)
    # runs of lone markers through the book (longest rising chain, page by page)
    best = [1] * len(loose)
    prev = [-1] * len(loose)
    for b in range(len(loose)):
        ib, _, vb, db, _ = info[loose[b]]
        for a in range(b):
            ia, _, va, da, _ = info[loose[a]]
            gap = ib - ia
            if da == db and 0 < gap <= CHAIN_PAGES and 1 <= vb - va <= 3 + 2 * gap and best[a] + 1 > best[b]:
                best[b], prev[b] = best[a] + 1, a
    in_chain: set[int] = set()
    order = sorted(range(len(loose)), key=lambda b: -best[b])
    for b in order:
        if best[b] < CHAIN_MIN or b in in_chain:
            continue
        chain, x = [], b
        while x >= 0:
            chain.append(x)
            x = prev[x]
        if len(chain) >= CHAIN_MIN:
            in_chain.update(chain)
    out: list[list[dict]] = [[] for _ in pages]
    for b, k in enumerate(loose):
        if b not in in_chain:
            out[info[k][0]].append(info[k][1])
    return out


def unmark(line: dict, mark: dict) -> bool:
    """A stray marker of a layout made before "was" was kept: how the page
    reader had the line is not known, so the text stays as it is and the
    token is only no longer a marker (the mark is dropped and noted in
    the line's "unmarked": [[word index, text]]). False for a mark that
    says how to undo it (unplace is for those)."""
    if "was" in mark or mark not in line.get("marks", []):
        return False
    line["marks"] = [m for m in line["marks"] if m is not mark]
    if not line["marks"]:
        del line["marks"]
    line.setdefault("unmarked", []).append([mark.get("word"), mark.get("text")])
    return True


# Hebrew words that are also written as numbers (לא is 31): a stray marker
# that reads so was a word all along and is not listed as a leftover
_NUMBER_WORDS = set("טו טז יד כד כה כל לא לב לה לו לח מה מו מח נא נח סב סד עב עד עז פה צו קב קל רב רך רע שב שד שח "
                    "שי של שם שמו שלח שמח שנה שעה שכל שלו שלי".split())


def not_a_word(tok: str, hebrew: bool = True) -> bool:
    """A token left where a stray marker stood that is no word of the
    sentence: a lone number of one or two digits among Hebrew words, or one
    to three Hebrew letters that are a number (רי, יז) and not also a
    common word (לא, של)."""
    core = tok.strip(_PUNCT + "()[]?\"'׳״")
    if not core:
        return False
    if core.isdigit():
        return hebrew and len(core) <= 2
    return bool(re.fullmatch("[א-ת]{1,3}", core)) and value(core) is not None and core not in _NUMBER_WORDS


def flag_leftovers(segments: list[dict]) -> int:
    """Tokens that were stray markers and are not words ("leftover":
    [[word index, token]] on the line), for a person to look at: nothing
    is taken out of the text. They are the line's "unmarked" tokens
    (unmark) and "restored" ones (unplace gave the reader's own token back) that
    still stand at their place and that not_a_word holds to be none.
    Worked out anew each time; boxes a person typed, lines with a word
    fix, running heads and page numbers are not listed. Returns how many are flagged on the page."""
    n = 0
    for sg in segments:
        heb = bool(re.search("[א-ת]", sg.get("text") or ""))
        for ln in sg.get("lines", []):
            toks = (ln.get("text") or "").split()
            out = []
            if not sg.get("fixed_by") and not ln.get("word_fixes") and sg.get("kind") != "keep" \
                    and sg.get("role") not in ("head", "foot", "pageno"):
                for w, t in ln.get("unmarked", []) + ln.get("restored", []):
                    if isinstance(w, int) and 0 <= w < len(toks) and t and toks[w].startswith(t) \
                            and len(toks) > 1 and not_a_word(toks[w], heb) and [w, toks[w]] not in out:
                        out.append([w, toks[w]])
            if out:
                ln["leftover"] = out
                n += len(out)
            else:
                ln.pop("leftover", None)
    return n


def drop_stray(pages: list[list[dict]], old: bool = False) -> list[int]:
    """Take the stray markers (stray) of a book out of its lines (unplace)
    and put the boxes' text together again. pages: the segments of each
    page in order, changed in place. old: markers of layouts made before
    "was" was kept are unmarked (unmark: the text is not touched); without
    it they are left alone. A token that stays in the text and is no word
    (a lone 7, רי) is flagged on its line ("leftover": flag_leftovers).
    Returns how many were dropped per page."""
    out = []
    for segs, ms in zip(pages, stray(pages)):
        ids = {id(m) for m in ms}
        n = 0
        for sg in segs:
            hit = False
            if sg.get("fixed_by"):
                continue        # a person typed this box: it stays as typed
            for ln in sg.get("lines", []):
                if ln.get("word_fixes"):
                    continue
                for m in [m for m in ln.get("marks", []) if id(m) in ids]:
                    own = m.get("was") and m["was"][1] == 0     # the reader's own token comes back
                    w = m.get("word")
                    if unplace(ln, m):
                        hit = True
                        n += 1
                        if own and not_a_word(ln["text"].split()[w]):
                            # it was read as a token of its own and is no word: kept, and
                            # noted for flag_leftovers
                            ln.setdefault("restored", []).append([w, ln["text"].split()[w]])
                    elif old and unmark(ln, m):
                        n += 1
            if hit:
                sg["text"] = join_lines(ln["text"] for ln in sg["lines"] if ln["text"])
        if n or any("unmarked" in ln or "restored" in ln or "leftover" in ln for sg in segs for ln in sg.get("lines", [])):
            flag_leftovers(segs)
        out.append(n)
    return out


def drop_stray_layouts(layouts: list) -> int:
    """drop_stray over the layout files of a book, in order; the files
    whose text changed are written again. Returns the markers dropped."""
    import json
    from pathlib import Path
    from . import fileio
    lays = []
    for lp in sorted(Path(p) for p in layouts):
        try:
            lay = json.loads(lp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if lay.get("extractor") == 3 and isinstance(lay.get("segments"), list):
            lays.append((lp, lay))
    total = 0
    for (lp, lay), n in zip(lays, drop_stray([lay["segments"] for _, lay in lays])):
        if n:
            lay["marks"] = sum(len(ln.get("marks", [])) for sg in lay["segments"] for ln in sg.get("lines", []))
            fileio.write_json(lp, lay)
            total += n
    return total
