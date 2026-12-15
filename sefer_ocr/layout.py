"""Page-structure helpers for extract: gutters, column changes, type size,
running heads/feet and headings.

The measuring ideas are adapted from gav's Hebrew scan reader (the `rh`
repository, rh/scans/layout.py and rh/scans/generic.py): a gutter is a white
channel that runs down many printed lines, while word spaces line up for a
few rows only; type size is the height of the band that holds the middle 80%
of a line's ink; the running head and page foot sit beyond the first clearly
larger gap between rows. Here they are applied to OCR lines of photographed
two-page spreads, before the lines are grouped into segments.
"""
from __future__ import annotations

import cv2
import numpy as np


def binarize(gray: np.ndarray) -> np.ndarray:
    """Ink = 255. The adaptive threshold copes with uneven light on photos."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    b = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV, 51, 15)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 6  # drop specks
    return (keep[lab] * 255).astype(np.uint8)


def gutter_mask(ink: np.ndarray, xh: float, run: float = 7.0) -> np.ndarray:
    """White pixels in a horizontal white run at least 0.75 letter heights
    wide and a vertical white run at least `run` letter heights tall."""
    min_w = max(10, int(0.75 * xh))
    min_run = int(run * xh)
    white = (ink == 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (min_w, 1))
    wide = cv2.dilate(cv2.erode(white, k), k)
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_run))
    return cv2.dilate(cv2.erode(wide, kv), kv).astype(bool)


def is_gutter(gut: np.ndarray, y0: int, y1: int, a: int, b: int) -> bool:
    """Is the white between x=a and x=b on rows y0..y1 a column gutter?"""
    if b <= a:
        return False
    band = gut[max(0, y0):y1, a:b]
    return band.size > 0 and bool(band.all(axis=0).any())


def body_height(ink: np.ndarray, box) -> float:
    """Height of the band holding the middle 80% of the ink in box: a
    steadier type size than word boxes, which mix in ascenders/descenders."""
    x0, y0, x1, y1 = box
    prof = (ink[y0:y1, x0:x1] > 0).sum(1)
    if prof.sum() == 0:
        return float(y1 - y0)
    c = np.cumsum(prof) / prof.sum()
    return float(max(1, np.searchsorted(c, 0.9) - np.searchsorted(c, 0.1)))


def main_size(sizes: list[float], widths: list[float]) -> float:
    """Body type size of a page: the peak of the width-weighted histogram
    of log size (captions and headings are smaller or larger peaks)."""
    if not sizes:
        return 0.0
    h = np.log(np.maximum(1.0, np.array(sizes, float)))
    w = np.array(widths, float)
    step = np.log(1.04)
    edges = np.arange(h.min() - step, h.max() + 2 * step, step)
    hist, _ = np.histogram(h, edges, weights=w)
    # (np.convolve "same" returns the longer input: keep short histograms as they are)
    sm = np.convolve(hist, [0.25, 0.5, 1, 0.5, 0.25], "same") if len(hist) >= 5 else hist
    i = int(np.argmax(sm))
    return float(np.exp((edges[i] + edges[i + 1]) / 2))


def column_break(prev, cur, nxt, h: float) -> bool:
    """Does the text column change between two consecutive lines (text that
    wraps round a picture)? Boxes are [x0, y0, x1, y1] of left-to-right text.
    A moved left edge always counts. A right edge that comes in counts only
    when the next line keeps it there: a single short line is just the end
    of a paragraph. A right edge that goes out after a full-width line counts."""
    tol = 2.0 * h
    if abs(cur[0] - prev[0]) > tol:
        return True
    if prev[2] - cur[2] > tol:  # narrower
        return nxt is not None and abs(nxt[2] - cur[2]) < h and abs(nxt[0] - cur[0]) < tol
    if cur[2] - prev[2] > tol:  # wider again
        return True
    return False


def mark_head_foot(segs: list[dict], page_h: int) -> None:
    """role 'head' / 'foot' for the rows above the first and below the last
    clearly larger gap between rows, in the top 12% / bottom 12% of the page."""
    rows = sorted(segs, key=lambda s: s["bbox"][1])
    if len(rows) < 5:
        return
    gaps = [rows[k + 1]["bbox"][1] - rows[k]["bbox"][3] for k in range(len(rows) - 1)]
    big = 1.8 * float(np.median([g for g in gaps if g > 0] or [1]))
    if gaps[0] > big and rows[0]["bbox"][3] < 0.12 * page_h and len(rows[0]["lines"]) == 1:
        rows[0]["role"] = "head"
    for s in rows:
        if s["bbox"][1] > 0.88 * page_h and len(s["lines"]) == 1:
            s["role"] = "foot"


def mark_headings(segs: list[dict]) -> None:
    """Short centred one-line segments inside a column are headings."""
    texts = [s for s in segs if s["kind"] == "text" and not s.get("role")]
    for s in texts:
        if len(s["lines"]) != 1:
            continue
        x0, y0, x1, y1 = s["bbox"]
        h = s["lines"][0]["height"]
        near = [o["bbox"] for o in texts if o is not s and abs(o["bbox"][1] - y0) < 15 * h
                and min(o["bbox"][2], x1) - max(o["bbox"][0], x0) > 0.5 * (x1 - x0)]
        if len(near) < 2:
            continue
        cx0, cx1 = np.median([b[0] for b in near]), np.median([b[2] for b in near])
        cw = cx1 - cx0
        if cw > 0 and x1 - x0 < 0.6 * cw and abs((x0 + x1) / 2 - (cx0 + cx1) / 2) < 0.12 * cw:
            s["role"] = "heading"


def join_lines(texts) -> str:
    """The text of a segment from the texts of its lines, in order: joined
    with spaces, except that a word hyphenated at the end of a line is put
    back together ("exam-" + "ple" -> "example"). Only then: the line must
    end with a letter and a hyphen and the next one start with a small
    letter. A dash with spaces round it inside a sentence ("הלכה - ואין",
    "the Temple - as we said") is part of the text and stays, and Hebrew,
    which has no small letters and is not hyphenated, is never changed.
    (Every caller used to delete each "- " anywhere in the joined text.)"""
    out = None
    for t in texts:
        if out is None:
            out = t
        elif (len(out) >= 2 and out[-1] == "-" and out[-2].isalpha() and not "֐" <= out[-2] <= "׿"
              and t[:1].islower()):
            out = out[:-1] + t
        else:
            out += " " + t
    return out or ""


# ----------------------------------------------------------- words of a line
# A line of the layout may carry "words": the words as tesseract read them,
# in reading order, each [text, x0, x1, confidence, doubt] (x in page pixels,
# the line's own top and bottom are the word's; confidence 0-100; doubt
# 0-100, the chance the word is wrong as doubt.py judges it, absent in
# layouts made before it: read rows by index, not by length). A line read
# again by a line reader (DictaRashi, the book's tuned reader, the square
# model on a Talmud page: rashi.py) carries that reader's words, boxes and
# confidences; None stands where a reader's confidences are not known
# (layouts written before this was kept). The field is optional: older layouts, lines found by other
# means and lines of a retake do not have it. Later passes change a line's
# "text" (the word list's fixes, a known text, a second reader, note
# markers) and leave "words" alone, so "words" is evidence about the first
# reading, never the text itself: line_words() pairs the two.

def _letters_of(tok: str) -> str:
    return "".join(c for c in tok if c.isalnum())


def keep_words(ln: dict) -> None:
    """End of the page analysis: the private word list of a line ("_w0")
    becomes its "words". Words that left the line since (a running head
    split into its pieces) are dropped. A line read again by another
    model has that model's words (rashi._own_words); if it could not give
    them, the boxes stay without the first reader's confidences."""
    w0 = ln.pop("_w0", None)
    own = ln.pop("_wr", False)   # the words are the line reader's own (rashi._own_words)
    if not w0:
        return
    x0, _, x1, _ = ln["bbox"]
    ws = [w for w in w0 if x0 - 2 <= (w[1] + w[2]) / 2 <= x1 + 2]
    if ln.get("ocr") and not own:
        ws = [[w[0], w[1], w[2], None] for w in ws]
    if ws:
        ln["words"] = ws


def line_words(ln: dict) -> list[dict] | None:
    """The words of the line's text as it stands, each {"text", "x0", "x1",
    "conf", "doubt", "other"}; None when the line has no stored words.
    "doubt" is the word's doubt as stored when the page was read (doubt.py,
    0-100; None in layouts made before it). "other": the line was read once
    more on its own (reread.py) and has the word otherwise (1) or the same
    (0); None when it was not. A word of the text
    that is not (by its letters) a word OCR read has conf None: it was put
    there later by something surer. Its place (x0, x1) is known when it
    stands for one OCR word, else None."""
    from difflib import SequenceMatcher
    stored = ln.get("words")
    toks = (ln.get("text") or "").split()
    if not stored or not toks:
        return None
    a = [_letters_of(w[0]) for w in stored]
    b = [_letters_of(t) for t in toks]
    out = [{"text": t, "x0": None, "x1": None, "conf": None, "doubt": None, "other": None} for t in toks]
    if a == b:
        ops = [("equal", 0, len(a), 0, len(b))]
    else:
        ops = SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    for op, i1, i2, j1, j2 in ops:
        if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
            for i, j in zip(range(i1, i2), range(j1, j2)):
                out[j]["x0"], out[j]["x1"] = stored[i][1], stored[i][2]
                if op == "equal":
                    out[j]["conf"] = stored[i][3]
                    out[j]["doubt"] = stored[i][4] if len(stored[i]) > 4 else None
                    out[j]["other"] = stored[i][5] if len(stored[i]) > 5 else None
    return out


def word_box(ln: dict, w: dict) -> list[int] | None:
    """[x0, y0, x1, y1] of a word from line_words()."""
    if w.get("x0") is None:
        return None
    return [w["x0"], ln["bbox"][1], w["x1"], ln["bbox"][3]]
