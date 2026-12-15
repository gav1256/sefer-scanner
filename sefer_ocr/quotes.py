"""Quote marks, geresh and gershayim the page reader lost.

The page reader drops small marks at the top of the line more often than it
misreads letters: an opening quote set tight against its word ('שהשמחה read
שהשמחה), the gershayim of an abbreviation (הרע"ב read הרעב, a word of its
own: the word list cannot tell). The ink is there, and the layout knows
where each word stands, so the marks are looked for directly:

1. top_marks(): the small blobs that hang at the top of a line's letter
   band and are joined to no letter. In square type these are yods, quote
   strokes and nothing else.
2. Each blob is a yod, a quote stroke, or a pair of strokes (gershayim, a
   double quote): by its height and how far down it reaches, against the
   page's own yods (words whose yods all show as blobs), and by its width.
3. A word that has more blobs than its text has yods and marks, and whose
   extra blob is a quote stroke, gets the mark: at its start, at its end, or
   (a pair) before its last letter, where the blob stands.

Only square-type lines the page reader read, without vowel points (points
and accents hang there too), are looked at. Each change is noted in the
line's "quotes": [[word index, the token as read]].

4. Gershayim read as a maqaf (וברש־י, כמ־ש, קכ־ט: the strokes join the
   letters' ink, so no blob shows them) are put right from the text alone
   (maqaf_marks): Hebrew has no word of one letter, so a maqaf before a
   token's last letter is no maqaf. This needs no ink, and so old layouts
   gain by it too (refresh.py).
5. A maqaf beside gershayim before a token's last letter (ס״־ק, תקנ״־א,
   ברמ־"א): the reader gave the one mark twice. The maqaf is dropped
   (maqaf_marks as well).
"""
from __future__ import annotations

import os
import re

import cv2
import numpy as np

from . import layout as L
from . import marks

ON = os.environ.get("SEFER_OCR_QUOTES", "1") != "0"
_POINTS = re.compile("[֑-ֽֿ-ׇ]")
_Q = "\"'׳״“”‘’`"
_QUOTE = re.compile(f"[{_Q}]")
_TOKEN = re.compile(rf"^([(\[]*)([א-ת{_Q}־\-]+?)([.,:;!?)\]]*)$")
# a yod and a quote stroke of ordinary square type, in letter-band heights:
# (height, how far below the band's top it ends); the page's own yods
# replace the first when enough are seen
YOD = (0.58, 0.56)
QUOTE_OF_YOD = (0.80, 0.76)   # a quote stroke against the yod of the same type
MIN_YODS = 8


def top_marks(ink: np.ndarray, bbox: list[int]) -> tuple[list[dict], float]:
    """(blobs, band height) of one line: blobs hanging at the top of the
    letter band, joined to no letter, left to right. Each {"x0", "x1" (page
    pixels), "h", "w", "bottom" (in band heights; bottom from the band's
    top), "pair": two strokes side by side}."""
    x0, y0, x1, y1 = bbox
    h = y1 - y0
    pad = int(round(0.35 * h))
    Y0 = max(0, y0 - pad)
    crop = (ink[Y0:y1, x0:x1] > 0).astype(np.uint8)
    if crop.size == 0 or crop.shape[1] < 2 * h:
        return [], 0.0
    b = marks.band(crop[y0 - Y0:])
    if b is None:
        return [], 0.0
    top, bot = b[0] + y0 - Y0, b[1] + y0 - Y0
    bh = float(bot - top)
    if bh < 10:
        return [], 0.0
    n, _, st, _ = cv2.connectedComponentsWithStats(crop, 8)
    out = []
    for i in range(1, n):
        cx, cy, cw, ch, area = (int(v) for v in st[i])
        if not (0.14 * bh <= ch <= 0.72 * bh) or cw > 0.75 * bh or area < 0.015 * bh * bh:
            continue
        if cy < top - 0.45 * bh or cy > top + 0.15 * bh or cy + ch > top + 0.68 * bh:
            continue
        out.append({"x0": x0 + cx, "x1": x0 + cx + cw, "h": ch / bh, "w": cw / bh,
                    "bottom": (cy + ch - top) / bh, "pair": False})
    out.sort(key=lambda c: c["x0"])
    # two thin strokes side by side are one mark (gershayim)
    merged: list[dict] = []
    for c in out:
        p = merged[-1] if merged else None
        if p and not p["pair"] and c["x0"] - p["x1"] <= 0.2 * bh and p["w"] < 0.3 and c["w"] < 0.3 \
                and p["h"] < 0.52 and c["h"] < 0.52:
            merged[-1] = {"x0": p["x0"], "x1": c["x1"], "h": max(p["h"], c["h"]), "w": (c["x1"] - p["x0"]) / bh,
                          "bottom": max(p["bottom"], c["bottom"]), "pair": True}
        else:
            merged.append(c)
    for c in merged:
        # strokes run together by the scan: wider than tall, and short
        if not c["pair"] and c["w"] >= 0.36 and c["w"] >= 1.1 * c["h"] and c["h"] <= 0.5:
            c["pair"] = True
    return merged, bh


def _kind(c: dict, yod: tuple[float, float]) -> str:
    """'pair', 'quote' or 'yod'."""
    if c["pair"]:
        return "pair"
    qh, qb = yod[0] * QUOTE_OF_YOD[0], yod[1] * QUOTE_OF_YOD[1]
    return "quote" if c["h"] <= (yod[0] + qh) / 2 and c["bottom"] <= (yod[1] + qb) / 2 else "yod"


def _eligible(ln: dict) -> bool:
    return bool(ln.get("_w0") or ln.get("words")) and not ln.get("ocr") and not _POINTS.search(ln.get("text") or "")


def _line_words(ln: dict, ink: np.ndarray) -> tuple[list[dict], float]:
    """The line's words (layout.line_words) with the blobs of each
    ("tops"); blobs inside a raised note marker are not the word's."""
    ws = L.line_words({"text": ln.get("text"), "words": ln.get("_w0") or ln.get("words")})
    if not ws:
        return [], 0.0
    tops, bh = top_marks(ink, ln["bbox"])
    if not bh:
        return [], 0.0
    held = [m["bbox"] for m in ln.get("marks", [])]
    tops = [c for c in tops if not any(b[0] - 2 <= (c["x0"] + c["x1"]) / 2 <= b[2] + 2 for b in held)]
    boxed = [w for w in ws if w["x0"] is not None]
    for w in ws:
        w["tops"] = []
    for c in tops:
        cx = (c["x0"] + c["x1"]) / 2
        near = min(boxed, key=lambda w: max(w["x0"] - cx, cx - w["x1"], 0), default=None)
        if near is not None and max(near["x0"] - cx, cx - near["x1"], 0) <= 0.2 * bh:
            near["tops"].append(c)
    return ws, bh


def _mend(tok: str, w: dict, bh: float, yod: tuple[float, float]) -> str | None:
    """The token with its lost mark, or None when nothing is clearly lost."""
    m = _TOKEN.match(tok)
    if not m or w["x0"] is None:
        return None
    lead, core, trail = m.groups()
    letters = re.sub(f"[{_Q}־\\-]", "", core)
    nq = len(_QUOTE.findall(core))
    if len(letters) < 2 or len(w["tops"]) <= core.count("י") + nq:
        return None
    x0, x1 = w["x0"], w["x1"]
    # the word's own ink: trailing stops and brackets stand to its left, leading brackets to its right
    stop = 0.3 * bh
    x0 += stop * len(trail)
    x1 -= stop * len(lead)
    cand = [(c, _kind(c, yod)) for c in w["tops"]]
    cand = [(c, k) for c, k in cand if k != "yod"]
    if not cand:
        return None

    def at_start(c):
        return x1 - (c["x0"] + c["x1"]) / 2 < 0.3 * bh

    def at_end(c):
        # (the upper dot of a colon hangs there too, left of the word's own ink)
        return -0.1 * bh <= (c["x0"] + c["x1"]) / 2 - x0 < 0.3 * bh
    opens = bool(_QUOTE.match(core))
    closes = bool(_QUOTE.search(core[-1]))
    inner = len(_QUOTE.findall(core[1:-1]))
    new = core
    for c, k in cand:
        mark = '"' if k == "pair" else "'"
        if at_start(c):
            if not opens:
                new, opens = mark + new, True
        elif at_end(c):
            if not closes:
                new, closes = new + mark, True
        elif k == "pair" and not inner and not opens and not closes and "־" not in core and "-" not in core:
            # gershayim stand before the last letter of an abbreviation
            n = len(letters)
            f = (x1 - (c["x0"] + c["x1"]) / 2) / max(1.0, x1 - x0)
            if n <= 6 and abs(f * n - (n - 1)) <= 0.8 and new == core:
                new, inner = core[:-1] + '"' + core[-1], 1
    # no more marks than the blobs the word shows beyond its yods
    if new == core or len(_QUOTE.findall(new)) - nq > len(w["tops"]) - core.count("י") - nq:
        return None
    return lead + new + trail


def apply(ink: np.ndarray, segments: list[dict]) -> int:
    """Put back the quote marks the reader lost, in every line that can be
    judged. ink: the page's binary ink. Returns the number of words changed."""
    if not ON:
        return 0
    todo = []
    for sg in segments:
        if sg.get("kind") != "text" or sg.get("fixed_by"):
            continue        # (a box a person typed: only met when an old folder is refreshed)
        for ln in sg.get("lines", []):
            if _eligible(ln) and not ln.get("word_fixes"):
                ws, bh = _line_words(ln, ink)
                if ws:
                    todo.append((sg, ln, ws, bh))
    # the page's own yods: words that show exactly their yods and have no marks
    ys = [c for _, _, ws, _ in todo for w in ws
          if not _QUOTE.search(w["text"]) and w["tops"] and len(w["tops"]) == w["text"].count("י")
          for c in w["tops"] if not c["pair"]]
    yod = (float(np.median([c["h"] for c in ys])), float(np.median([c["bottom"] for c in ys]))) \
        if len(ys) >= MIN_YODS else YOD
    changed = 0
    for sg, ln, ws, bh in todo:
        toks = ln["text"].split()
        fixes = []
        for i, w in enumerate(ws):
            new = _mend(toks[i], w, bh, yod) if w["tops"] else None
            if new and new != toks[i]:
                fixes.append([i, toks[i]])
                toks[i] = new
        if fixes:
            ln["text"] = " ".join(toks)
            ln["quotes"] = sorted(ln.get("quotes", []) + fixes)
            changed += len(fixes)
            sg["_quotes"] = True
    for sg in segments:
        if sg.pop("_quotes", False):
            sg["text"] = L.join_lines(ln["text"] for ln in sg["lines"] if ln["text"])
    return changed


# gershayim the reader took for a maqaf: letters, a maqaf (the Hebrew one, at
# the top of the line; a hyphen at mid-height is a range, ג-ט), one last letter
_MAQAF = re.compile(r"^([(\[]*)([א-ת]{1,7})־([א-ת])([.,:;!?)\]]*)$")
# two letters that rise in value could be a range of verses set with a
# maqaf (א־ג); only abbreviations too common to doubt are taken among those
_PAIRS = {"זל", "סק", "עש", "עפ", "כק"}


# ... and the same mark given twice: gershayim and a maqaf side by side before
# the one last letter (ס״־ק, ברמ־"א). Only there: בית־"המדרש" opens a quotation.
_G = "\"״“”"
_DOUBLED = re.compile(rf"^([(\[]*)([א-ת]{{1,7}})(?:־([{_G}])|([{_G}])־)([א-ת])([.,:;!?)\]]*)$")


def _maqaf_token(tok: str) -> str | None:
    m = _DOUBLED.match(tok)
    if m:
        lead, a, q1, q2, b, trail = m.groups()
        return f"{lead}{a}{q1 or q2}{b}{trail}"
    m = _MAQAF.match(tok)
    if not m:
        return None
    lead, a, b, trail = m.groups()
    if len(a) == 1 and a + b not in _PAIRS:
        va, vb = marks.value(a), marks.value(b)
        if va is None or vb is None or va < vb:
            return None         # א־ג: it may be a range
    return f'{lead}{a}"{b}{trail}'


def maqaf_marks(segments: list[dict]) -> int:
    """Gershayim read as a maqaf, from the text alone (module text, 4): a
    token of letters, a maqaf and ONE last letter becomes the abbreviation
    or number it is (וברש־י: וברש"י, קכ־ט: קכ"ט); a maqaf beside gershayim
    there is dropped (ס״־ק: ס״ק; module text, 5). Lines with vowel points,
    boxes a person typed and lines with a word a person fixed are left.
    Noted in the line's "quotes" like the marks put back from their ink.
    Returns the words changed."""
    if not ON:
        return 0
    changed = 0
    for sg in segments:
        if sg.get("kind") != "text" or sg.get("fixed_by"):
            continue
        hit = False
        for ln in sg.get("lines", []):
            t = ln.get("text") or ""
            if "־" not in t or _POINTS.search(t) or ln.get("word_fixes"):
                continue
            toks = t.split()
            fixes = []
            for i, tok in enumerate(toks):
                new = _maqaf_token(tok)
                if new:
                    fixes.append([i, tok])
                    toks[i] = new
            if fixes:
                ln["text"] = " ".join(toks)
                ln["quotes"] = sorted(ln.get("quotes", []) + fixes)
                changed += len(fixes)
                hit = True
        if hit:
            sg["text"] = L.join_lines(ln["text"] for ln in sg["lines"] if ln["text"])
    return changed
