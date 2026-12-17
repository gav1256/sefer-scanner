"""What on a page is not running text, told apart (layout "schema": 2).

The line finder and OCR treat everything inked as text, so a decorated
border reads as "יו יו יו", a page number in an ornament cartouche is lost,
a ~יג~ section letter between two fleurons reads as "_יג תת", and the
footnotes under an ornament run on as if they were main text. After a page
is read, this pass looks at the page again and sorts it out:

* `elements`: [{type, bbox, holds: [segment ids]}] for what is not text:
  ornament (a fleuron or decorated divider), band (an ornamental strip
  across the top or foot of the page), rule (a plain line), frame (a
  decorated border round a title), box (a plain rectangle round a card),
  shade (a grey ground behind a heading bar), picture, and initial (a
  decorated section letter or drop cap; `text`: its letters).
* segment `role`: head, foot, pageno (a page number, also one in a
  cartouche), heading, title (inside a frame), footnote (under the
  separator at the foot), index (a contents entry, with `page_ref`).
* segments inside a box or frame get `box`: the element's index.
* lines read badly are kept with `junk`: true; a line that is only an
  ornament read as letters becomes an element and leaves the text.

Book-specific numbers are avoided: sizes are in letter heights of the
page, and ink lightness is measured against the page's own text ink.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .layout import join_lines
from . import fileio
from . import lexicon
from . import marks as _marks

SCHEMA = 2
_HEB = re.compile(r"[א-ת]")
# letters of the other alphabets a book can be in (alphabets.py): Cyrillic,
# Greek, Arabic, accented Latin. Joined Arabic letters are long strokes for
# few letters; uncounted, a line of Arabic read unsurely looked like a fleuron
_OTHER = re.compile(r"[À-ÖØ-öø-ɏͰ-Ͽἀ-῾Ѐ-ӿء-يٱ-ۓ]")
_DIGITS = re.compile(r"^\d{1,4}$")


def _ov(a0, a1, b0, b1) -> float:
    return min(a1, b1) - max(a0, b0)


def _inside(b, box, slack: float = 0.0) -> bool:
    return (b[0] >= box[0] - slack and b[1] >= box[1] - slack and b[2] <= box[2] + slack
            and b[3] <= box[3] + slack)


def _union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _page_number(text: str) -> str | None:
    """The page number a short text reads as (digits, or a Hebrew numeral
    with or without geresh), else None."""
    t = re.sub(r"[\s\-–—.,'\"׳״()\[\]]", "", text or "")
    if _DIGITS.match(t):
        return t
    if 1 <= len(t) <= 4 and _marks.value(t) is not None:
        return t
    return None


class Page:
    """The page's grey image and ink, and what is known of its type."""

    def __init__(self, gray: np.ndarray, ink: np.ndarray, segs: list[dict]):
        self.gray = gray
        self.ink = ink > 0
        self.H, self.W = gray.shape
        good = [l for s in segs for l in s.get("lines", []) if l.get("conf", 0) >= 80 and len(l.get("text", "")) >= 8]
        vals = [self.gray[l["bbox"][1]:l["bbox"][3], l["bbox"][0]:l["bbox"][2]][
            self.ink[l["bbox"][1]:l["bbox"][3], l["bbox"][0]:l["bbox"][2]]] for l in good[:40]]
        vals = [v for v in vals if v.size]
        self.text_ink = float(np.median(np.concatenate(vals))) if vals else 90.0
        hs = [l["height"] for l in good] or [l["height"] for s in segs for l in s.get("lines", [])] or [30]
        self.lh = float(np.median(hs))            # a text line's height
        self.body = float(np.median([l.get("body", 0.6 * l["height"]) for l in good] or [0.6 * self.lh]))
        # where the text block is: page bands are measured against it
        body_lines = [l for s in segs if s.get("role") not in ("head", "foot") for l in s.get("lines", [])
                      if l.get("conf", 0) >= 80 and len(l.get("text", "")) >= 8]
        good = body_lines or good
        if good:
            self.text_box = [int(np.percentile([l["bbox"][0] for l in good], 5)),
                             min(l["bbox"][1] for l in good),
                             int(np.percentile([l["bbox"][2] for l in good], 95)),
                             max(l["bbox"][3] for l in good)]
        else:
            self.text_box = [0, 0, self.W, self.H]

    def ink_gray(self, b) -> float:
        x0, y0, x1, y1 = b
        sub = self.ink[y0:y1, x0:x1]
        return float(np.median(self.gray[y0:y1, x0:x1][sub])) if sub.any() else 255.0

    def dark(self) -> np.ndarray:
        """Ink as dark as the text (ornaments printed in grey drop out)."""
        cut = self.text_ink + 0.45 * (min(235.0, float(np.percentile(self.gray, 90))) - self.text_ink)
        return self.ink & (self.gray < cut)


def line_kind(pg: Page, ln: dict) -> str:
    """'text', 'junk' (badly read, kept) or 'ornament' (a decoration read
    as letters)."""
    text = ln.get("text") or ""
    conf = float(ln.get("conf", 0))
    x0, y0, x1, y1 = ln["bbox"]
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    toks = text.split()
    letters = len(_HEB.findall(text)) + len(re.findall(r"[A-Za-z0-9]", text)) + len(_OTHER.findall(text))
    # letters for the width: a decoration read as text yields few, short
    # tokens for a lot of ink
    lpw = letters * h / w
    short = sum(1 for t in toks if len(re.sub(r"[^\wא-ת]", "", t)) <= 1) / max(1, len(toks))
    light = pg.ink_gray(ln["bbox"]) > pg.text_ink + 0.35 * (230 - pg.text_ink)
    narrow = w < 2.5 * pg.lh   # an item letter (כ.) or a short word: not a fleuron unless grey
    if conf < 55 and (light or not narrow and (lpw < 0.6 or (short >= 0.5 and lpw < 1.0)) or not toks):
        return "ornament"
    # a letter between two fleurons (~יג~): a short, unsure line whose ink
    # is lighter overall than the text's
    greyish = pg.ink_gray(ln["bbox"]) > pg.text_ink + 0.12 * (230 - pg.text_ink)
    if conf < 65 and greyish and not narrow and w < 0.4 * (pg.text_box[2] - pg.text_box[0]) and len(toks) <= 3:
        return "flanked?"   # an ornament only if a letter is found between fleurons
    if conf < 45 or (conf < 65 and short >= 0.6 and len(toks) >= 3):
        return "junk"
    return "text"


def _letter_runs(pg: Page, b, max_runs: int = 4) -> list[list[int]]:
    """Boxes of short runs of text-dark letters inside a decoration (a page
    number in a cartouche, the letter between two fleurons): 1-4 blobs of
    like height on one base line, close together, with clear paper round
    the run. Best first (darkest, most regular)."""
    x0, y0, x1, y1 = [int(v) for v in b]
    d = pg.dark()[y0:y1, x0:x1].astype(np.uint8)
    if not d.any():
        return []
    n, _, st, _ = cv2.connectedComponentsWithStats(d, 8)
    cs = [tuple(int(v) for v in st[i]) for i in range(1, n)
          if 0.6 * pg.body <= st[i][3] <= 2.6 * pg.lh and 0.12 * st[i][3] <= st[i][2] <= 1.3 * st[i][3]
          and st[i][4] >= 0.15 * st[i][2] * st[i][3]]
    cs.sort()
    runs = []
    for i, c in enumerate(cs):
        run = [c]
        for o in cs[i + 1:]:
            last = run[-1]
            h = max(c[3], o[3])
            if o[0] - (last[0] + last[2]) > 0.7 * h:
                break
            if abs(o[3] - c[3]) <= 0.3 * h and abs((o[1] + o[3]) - (c[1] + c[3])) <= 0.25 * h:
                run.append(o)
            if len(run) == 4:
                break
        rx0, ry0 = min(r[0] for r in run), min(r[1] for r in run)
        rx1, ry1 = max(r[0] + r[2] for r in run), max(r[1] + r[3] for r in run)
        h = ry1 - ry0
        # paper round it: no other dark blob touching the run's box
        pad = int(0.25 * h)
        ring = d[max(0, ry0 - pad):ry1 + pad, max(0, rx0 - pad):rx1 + pad].copy()
        inner = d[ry0:ry1, rx0:rx1]
        clear = ring.sum() - inner.sum() <= 0.15 * max(1, inner.sum())
        runs.append((not clear, -len(run), [x0 + rx0, y0 + ry0, x0 + rx1, y0 + ry1]))
    runs.sort(key=lambda r: (r[0], r[1]))
    out = []
    for _, _, rb in runs:
        if not any(_ov(rb[0], rb[2], o[0], o[2]) > 0 for o in out):
            out.append(rb)
    return out[:max_runs]


def _flanked(pg: Page, b, core) -> bool:
    """A letter between two fleurons: ink on both sides of the letter run,
    each side at least as wide as the letters are tall, and lighter (or
    finer) than the letters."""
    if not core:
        return False
    h = core[3] - core[1]
    sides = [[b[0], b[1], core[0], b[3]], [core[2], b[1], b[2], b[3]]]
    for sb in sides:
        sub = pg.ink[sb[1]:sb[3], sb[0]:sb[2]]
        cols = np.nonzero(sub.any(0))[0]
        if len(cols) == 0 or cols[-1] - cols[0] < 0.8 * h:
            return False
    core_gray = pg.ink_gray(core)
    flank = min(pg.ink_gray(sb) for sb in sides)
    return flank > core_gray + 12 or core[2] - core[0] < 0.4 * (b[2] - b[0])


def _read_runs(pg: Page, b, read, what: str = "number") -> tuple[str | None, list[int] | None]:
    """The first letter run inside box b that reads as a number (a page
    number: digits or Hebrew; what='letters': a section letter, Hebrew)."""
    runs = _letter_runs(pg, b)
    if not runs:
        return None, None
    for rb, t in zip(runs, read(runs, what)):
        num = _page_number(t)
        if num:
            return num, rb
    return None, None


def rest_ink(pg: Page, segs: list[dict]) -> np.ndarray:
    """Ink no text line holds."""
    covered = np.zeros_like(pg.ink)
    for s in segs:
        for ln in s.get("lines", []):
            x0, y0, x1, y1 = ln["bbox"]
            covered[y0:y1, x0:x1] = True
    return (pg.ink & ~covered).astype(np.uint8)


def residual(pg: Page, rest: np.ndarray) -> list[list[int]]:
    """Boxes of ink no text line holds (rules, borders, fleurons, frames,
    pictures), close pieces joined."""
    n, _, st, _ = cv2.connectedComponentsWithStats(rest, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if max(w, h) < 0.8 * pg.lh or a < 0.05 * pg.lh * pg.lh:
            continue  # specks, stray letters
        mx, my = 0.03 * pg.W, 0.01 * pg.H
        near_side = x <= mx or x + w >= pg.W - mx
        near_end = y <= my or y + h >= pg.H - my
        if (w < 0.08 * pg.lh and h > 0.5 * pg.H) or (near_side and h > 4 * pg.lh and w < 3 * pg.lh) \
                or ((near_side or near_end) and (w > 0.25 * pg.W or h > 0.25 * pg.H)):
            continue  # page edges, the next page's edge, the book's edge
        boxes.append([int(x), int(y), int(x + w), int(y + h)])
    # join pieces of one decoration: overlapping rows and a small gap
    gap = 0.8 * pg.lh
    changed = True
    while changed:
        changed = False
        out = []
        for b in boxes:
            for o in out:
                if _ov(b[1], b[3], o[1], o[3]) > -0.25 * pg.lh and _ov(b[0], b[2], o[0], o[2]) > -gap:
                    o[:] = _union([o, b])
                    changed = True
                    break
            else:
                out.append(list(b))
        boxes = out
    return boxes


def _letter_rows(pg: Page, rest: np.ndarray) -> list[list[int]]:
    """Rows of letters in ink no line holds: text the line finder missed (a
    title in a frame on a grey ground, a running head set over an
    ornament). Three or more letter-sized blobs side by side, no wider
    apart than a couple of word spaces."""
    n, _, st, _ = cv2.connectedComponentsWithStats(rest, 8)
    cs = [st[i] for i in range(1, n) if 0.4 * pg.lh <= st[i][3] <= 2.2 * pg.lh and st[i][2] <= 2.0 * pg.lh
          and st[i][4] >= 0.1 * st[i][2] * st[i][3] and st[i][2] >= 0.08 * st[i][3]]
    rows: list[list] = []
    for c in sorted(cs, key=lambda c: c[0]):
        for r in rows:
            if _ov(c[1], c[1] + c[3], r[1], r[3]) > 0.5 * min(c[3], r[3] - r[1]) and c[0] - r[2] < 1.6 * pg.lh:
                r[0], r[2] = min(r[0], c[0]), max(r[2], c[0] + c[2])
                r[1], r[3] = min(r[1], c[1]), max(r[3], c[1] + c[3])
                r[4] += 1
                break
        else:
            rows.append([c[0], c[1], c[0] + c[2], c[1] + c[3], 1])
    return [[int(r[0]), int(r[1]), int(r[2]), int(r[3])] for r in rows if r[4] >= 3]


def _wordish(text: str) -> bool:
    """Reads as words: tokens of letters, most of them (Hebrew) in the word
    list when there is one."""
    raw = (text or "").split()
    toks = [re.sub(r"[^א-תA-Za-zÀ-ÖØ-öø-ɏͰ-Ͽἀ-῾Ѐ-ӿء-يٱ-ۓ]", "", t) for t in raw]
    toks = [t for t in toks if t]
    if sum(len(t) for t in toks) < 4 or len(toks) < 0.7 * len(raw):
        return False
    if sum(1 for t in toks if len(t) >= 2) < 0.6 * len(toks):
        return False
    lex = lexicon.load()
    heb = [t for t in toks if _HEB.match(t) and len(t) >= 2]
    if lex and heb:
        return sum(1 for t in heb if t in lex) >= 0.5 * len(heb)
    return True


def _frame_kind(pg: Page, b) -> str | None:
    """'box' for a plain rectangle, 'frame' for a decorated border, round
    text; None when the ink is not a border (ink near the edges only)."""
    x0, y0, x1, y1 = b
    sub = pg.ink[y0:y1, x0:x1]
    h, w = sub.shape
    if h < 1.5 * pg.lh or w < 4 * pg.lh:
        return None
    m = max(2, int(0.6 * pg.lh))
    inner = sub[m:h - m, m:w - m]
    edge_share = 1 - inner.sum() / max(1, sub.sum())
    if edge_share < 0.6:
        return None
    rows = sub.any(1)
    cols = sub.any(0)
    if rows.mean() < 0.9 or cols.mean() < 0.9:
        # not closed round: ink across the top and bottom and down both sides
        sides = sub[:, :m].any(1).mean() > 0.7 and sub[:, w - m:].any(1).mean() > 0.7
        if not sides:
            return None
    # a plain rectangle: its top and bottom are thin straight runs
    top_rows = sub[:m].sum(1)
    thin = (top_rows > 0.8 * w).sum() >= 1 and (sub[:m].any(0).mean() > 0.95)
    return "box" if thin and sub[:m].sum() < 4 * w else "frame"


def shades(gray_raw: np.ndarray, ink: np.ndarray, lh: float, text_box) -> list[list[int]]:
    """Grey grounds: bars where the paper under the letters is darker than
    the paper a few lines above and below (a heading bar, often a gradient),
    at least a line high and a few words wide, filling its box; not the
    shadow of the fold, which runs the page's height."""
    H, W = gray_raw.shape
    k = max(5, int(lh) | 1)
    bg = cv2.medianBlur(gray_raw, k)                      # the paper, letters gone
    around = cv2.dilate(bg, np.ones((int(4 * lh) | 1, 1), np.uint8))   # lightest paper above/below
    mask = ((around.astype(np.int16) - bg) >= 4).astype(np.uint8)
    mask[:, :max(1, text_box[0] - int(lh))] = 0
    mask[:, min(W, text_box[2] + int(lh)):] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((max(3, k // 2), max(3, k // 2)), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if h < 0.7 * lh or w < 5 * lh or h > 4 * lh or a < 0.6 * w * h:
            continue
        out.append([int(x), int(y), int(x + w), int(y + h)])
    return out


def photos(gray_raw: np.ndarray, lh: float) -> list[list[int]]:
    """Photographs and tinted pictures: large areas where the paper itself
    is dark (not letters on white), at least a few lines high and wide."""
    k = max(5, int(1.5 * lh) | 1)
    bg = cv2.medianBlur(gray_raw, min(k, 255))
    paper = float(np.percentile(bg, 90))
    # a grey title ground is some 50 levels under the paper; a photo far more
    mask = (bg < paper - 75).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if x <= 2 or y <= 2 or x + w >= gray_raw.shape[1] - 2 or y + h >= gray_raw.shape[0] - 2:
            continue  # the book's edge, the table under it
        if w >= 5 * lh and h >= 4 * lh and a >= 0.5 * w * h:
            out.append([int(x), int(y), int(x + w), int(y + h)])
    return out


def analyse(lay: dict, gray: np.ndarray, gray_raw: np.ndarray, ink: np.ndarray,
            read: Callable[[list[list[int]], str], list[str]], read_letter=None) -> dict:
    """Add elements, roles and junk marks to a page layout (extractor 3),
    in place. gray: the lighting-flattened page; gray_raw: as photographed
    (a grey ground survives there); ink: its binary ink. read(boxes, what)
    reads boxes on their own: what = 'number', 'letters' or 'line';
    read_letter(image) reads one letter from a black-on-white array."""
    segs = lay["segments"]
    pg = Page(gray, ink, segs)
    elements: list[dict] = []
    for s in segs:
        for ln in s.get("lines", []):
            ln["_kind"] = line_kind(pg, ln)

    def add(type_, bbox, holds=(), **kw):
        e = {"type": type_, "bbox": [int(v) for v in bbox], "holds": list(holds)}
        e.update(kw)
        elements.append(e)
        return len(elements) - 1

    top_zone = pg.text_box[1] + 0.5 * pg.lh
    foot_zone = pg.text_box[3] - 0.5 * pg.lh

    def at_edge(b):  # in the head or foot margin of the page
        return (b[3] <= top_zone and b[1] < 0.1 * pg.H) or (b[1] >= foot_zone and b[3] > 0.9 * pg.H)

    # 0. photographs: what the reader made of letters in them is dropped
    photo_boxes = photos(gray_raw, pg.lh)
    for pb in photo_boxes:
        inside = []
        for s in segs:
            for ln in s.get("lines", []):
                b = ln["bbox"]
                area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
                ov = max(0, _ov(b[0], b[2], pb[0], pb[2])) * max(0, _ov(b[1], b[3], pb[1], pb[3]))
                if ov >= 0.6 * area and (ln.get("conf", 0) < 70 or not _wordish(ln.get("text", ""))):
                    ln["_drop"] = True
                    ln["_kind"] = "photo"
                    inside.append(s["id"])
        if inside or (pb[2] - pb[0]) * (pb[3] - pb[1]) > 0.02 * pg.W * pg.H:
            add("picture", pb)
    # 0b. a contents or index page: entries with their page numbers
    n_index = contents(lay, pg, read, lay.get("direction", "rtl"))
    segs = lay["segments"]
    # 1. lines that are decorations: elements; a page number or a section
    #    letter printed in them becomes text of its own
    new_segs: list[dict] = []
    for s in segs:
        for ln in s.get("lines", []):
            if ln["_kind"] not in ("ornament", "flanked?"):
                continue
            b = ln["bbox"]
            wide = b[2] - b[0] > 0.45 * (pg.text_box[2] - pg.text_box[0])
            edge = at_edge(b)
            txt, core = _read_runs(pg, b, read, "number" if edge else "letters")
            flanked = bool(txt) and not txt.isdigit() and _flanked(pg, b, core)
            if not edge and not wide and not flanked and \
                    len(_HEB.findall(ln.get("text") or "")) + len(_OTHER.findall(ln.get("text") or "")) >= 3:
                ln["_kind"] = "junk"   # a short line of real (light or worn) text read badly: kept
                continue
            if ln["_kind"] == "flanked?":
                if not flanked:
                    ln["_kind"] = "junk"
                    continue
                ln["_kind"] = "ornament"
            if edge:
                ei = add("band" if wide else "ornament", b)
                if txt:
                    new_segs.append({"text": txt, "bbox": core, "role": "pageno", "element": ei, "conf": 90.0})
            elif flanked and not wide:
                add("initial", b, text=txt)
            else:
                add("ornament", b)
            ln["_drop"] = True
    # 2. text the reader missed: rows of letters in ink no line holds
    rest = rest_ink(pg, segs)
    rows = _letter_rows(pg, rest)
    found = [(rb, t.strip()) for rb, t in zip(rows, read(rows, "line") if rows else []) if _wordish(t)]
    for rb, _ in found:
        rest[rb[1]:rb[3], rb[0]:rb[2]] = 0
    # 3. the rest: frames round them, rules, fleurons, bands, boxes, pictures
    for b in residual(pg, rest):
        if any(_inside(b, pb, pg.lh) for pb in photo_boxes):
            continue   # part of a photograph
        w, h = b[2] - b[0], b[3] - b[1]
        sub = pg.ink[b[1]:b[3], b[0]:b[2]]
        inner = [f for f in found if _inside(f[0], b) and f[0][1] - b[1] > 0.5 * pg.lh
                 and b[3] - f[0][3] > 0.5 * pg.lh]
        if inner and not at_edge(b):
            ei = add("frame", b)
            for f in inner:
                new_segs.append({"text": f[1], "bbox": f[0], "role": "title", "element": ei, "conf": 80.0})
                found.remove(f)
            continue
        held = [s for s in segs if _inside(s["bbox"], b, 0.3 * pg.lh) and s["bbox"] != b]
        fk = _frame_kind(pg, b) if (held or h > 1.5 * pg.lh) and not at_edge(b) else None
        if fk:
            ei = add(fk, b, [s["id"] for s in held])
            for s in held:
                s["box"] = ei
            continue
        if h <= 0.35 * pg.lh and w >= 2.5 * pg.lh and sub.mean() > 0.5:
            add("rule", b)
        elif at_edge(b) and w >= 4 * pg.lh and h <= 4 * pg.lh:
            add("band", b)   # the strip across the head or foot, whatever its height
        elif h <= 2.2 * pg.lh and w >= 1.5 * pg.lh:
            wide = w > 0.45 * (pg.text_box[2] - pg.text_box[0])
            add("band" if wide and at_edge(b) else "ornament", b)
        elif h > 2.2 * pg.lh and w > 2.2 * pg.lh and sub.mean() > 0.04:
            add("picture", b)
    # decorated drop caps: a picture or a box read as a line or two of junk
    # at the start of a paragraph
    cand_boxes = [e["bbox"] for e in elements if e["type"] in ("picture", "box", "frame", "ornament")]
    cand_lines = {}
    for s in segs:
        if len(s.get("lines", [])) == 1 and len(re.sub(r"\W", "", s.get("text", ""))) <= 3:
            cand_boxes.append(s["bbox"])
            cand_lines[tuple(s["bbox"])] = s
    if read_letter is not None:
        for e in drop_caps(lay, pg, read_letter, cand_boxes, lay.get("direction", "rtl")):
            for k in range(len(elements) - 1, -1, -1):
                if elements[k]["bbox"] == e["bbox"] and elements[k]["type"] != "initial":
                    elements.pop(k)
            s = cand_lines.get(tuple(e["bbox"]))
            if s is not None:
                for ln in s["lines"]:
                    ln["_drop"] = True
            elements.append(e)
    for rb, t in found:
        role = "head" if at_edge(rb) and rb[3] <= top_zone else "foot" if at_edge(rb) else "heading"
        new_segs.append({"text": t, "bbox": rb, "role": role, "element": None, "conf": 80.0})
    # a band at the foot that holds a page number nobody read: read it
    for i, e in enumerate(elements):
        if e["type"] != "band" or any(n.get("element") == i for n in new_segs):
            continue
        if any(s.get("role") == "foot" and _page_number(s.get("text", "")) and
               _ov(s["bbox"][0], s["bbox"][2], e["bbox"][0], e["bbox"][2]) > 0 and
               abs(s["bbox"][1] - e["bbox"][1]) < 2 * pg.lh for s in segs if not _all_dropped(s)):
            continue
        t, core = _read_runs(pg, e["bbox"], read)
        if t:
            new_segs.append({"text": t, "bbox": core, "role": "pageno", "element": i, "conf": 90.0})
    # 4. grey grounds behind headings
    for b in shades(gray_raw, ink, pg.lh, pg.text_box):
        if at_edge(b):
            continue
        held = [s for s in segs if _ov(s["bbox"][1], s["bbox"][3], b[1], b[3]) > 0.5 * (s["bbox"][3] - s["bbox"][1])
                and _ov(s["bbox"][0], s["bbox"][2], b[0], b[2]) > 0.5 * (s["bbox"][2] - s["bbox"][0])]
        if held:
            add("shade", b, [s["id"] for s in held])
            for s in held:
                if len(s.get("lines", [])) <= 2 and s.get("role") in ("", None):
                    s["role"] = "heading"
    # a heading between two rules of its width, one just above and one just
    # below: a bar (printed grey; the grey is often lost in a scan)
    rules = [e for e in elements if e["type"] == "rule"]
    for s in segs:
        if len(s.get("lines", [])) > 2 or any(s["id"] in e["holds"] for e in elements if e["type"] == "shade"):
            continue
        b = s["bbox"]
        up = [r for r in rules if 0 <= b[1] - r["bbox"][3] <= 1.2 * pg.lh and _ov(r["bbox"][0], r["bbox"][2], b[0], b[2]) >= 0.8 * (b[2] - b[0])]
        down = [r for r in rules if 0 <= r["bbox"][1] - b[3] <= 1.2 * pg.lh and _ov(r["bbox"][0], r["bbox"][2], b[0], b[2]) >= 0.8 * (b[2] - b[0])]
        if up and down:
            u, d = up[0]["bbox"], down[0]["bbox"]
            add("shade", [min(u[0], d[0]), u[1], max(u[2], d[2]), d[3]], [s["id"]], ruled=True)
            if s.get("role") in ("", None):
                s["role"] = "heading"
    _split_heads(lay, pg, new_segs, read)
    head_nums = any(n.get("head_number") for n in new_segs)
    # 4. roles
    for s in segs:
        if s.get("role") in ("head", "foot") and len(s.get("lines", [])) == 1:
            num = _page_number(s.get("text", ""))
            ln0 = s["lines"][0]
            if num and not num.isdigit() and not re.search(r"[\"'׳״]", s["text"]) and \
                    (ln0.get("conf", 0) < 70 or s["bbox"][2] - s["bbox"][0] > (len(num) + 1.5) * 1.5 * pg.lh):
                num = None   # letters read from an ornament, not a number
            if num:
                s["role"] = "pageno"
            elif s["lines"][0].get("_kind") != "text" or s["lines"][0].get("conf", 0) < 60:
                # a number read amid an ornament's junk: "438 66ב 5", or a
                # Hebrew-letter number written as one (קמ"ח, ט')
                digits = [t for t in s["text"].split() if re.fullmatch(r"\d{2,4}", t)
                          or re.fullmatch(r"\d", t) and len(s["text"].split()) <= 2] or \
                    [_page_number(t) for t in s["text"].split()
                     if re.search(r"[\"'׳״]", t) and _page_number(t) and not _page_number(t).isdigit()]
                if digits and not head_nums and not any(x.get("role") == "pageno" for x in segs):
                    num = max(digits, key=len)
                    s["role"], s["text"] = "pageno", num
                    s["lines"][0]["text"] = num
                    s["lines"][0]["_kind"] = "text"
        if "box" in s and elements[s["box"]]["type"] == "frame" and s.get("role") in ("", None, "heading"):
            s["role"] = "title"
    # a page number set beside the text, in a side margin or a corner, not
    # only in a running head or foot: alone on its line, outside the text
    # block, the only such number on the page (a margin of chapter letters
    # or references has many)
    if not head_nums and not any(x.get("role") == "pageno" for x in segs):
        tb = pg.text_box
        out = []
        for s in segs:
            if s.get("role") not in ("", None) or len(s.get("lines", [])) != 1:
                continue
            num = _page_number(s.get("text", ""))
            if not num or len(s["text"].strip()) > 7:
                continue
            if not num.isdigit() and len(num) < 2 and not re.search(r"['׳]", s["text"]):
                continue    # a lone letter is also a seif or chapter mark
            b = s["bbox"]
            beside = b[2] < tb[0] - 0.3 * pg.lh or b[0] > tb[2] + 0.3 * pg.lh
            if beside or b[3] <= tb[1] or b[1] >= tb[3]:
                out.append((s, num))
        if len(out) == 1:
            s, num = out[0]
            s["role"] = "pageno"
    _footnotes(lay, pg, elements)
    # 5. lines that were decorations leave the text; badly read ones stay
    _drop_lines(lay)
    for s in lay["segments"]:
        for ln in s.get("lines", []):
            if ln.pop("_kind", "text") == "junk":
                ln["junk"] = True
    # 6. page numbers read in bands: segments of their own (one a page:
    #    none when the page already has one)
    if any(n.get("head_number") for n in new_segs):
        # numbers read on their own at the end of a running head (digits
        # and a Hebrew numeral side by side are both kept)
        new_segs = [n for n in new_segs if n["role"] != "pageno" or n.get("head_number")]
    elif any(s.get("role") == "pageno" for s in lay["segments"]):
        for n in new_segs:
            if n.get("split") and n["role"] == "pageno":
                n["role"] = "head"
        new_segs = [n for n in new_segs if n["role"] != "pageno"]
    nums = [n for n in new_segs if n["role"] == "pageno"]
    if len(nums) > 1 and not any(n.get("head_number") for n in nums):
        best = max(nums, key=lambda n: (n["text"].isdigit(), len(n["text"])))
        new_segs = [n for n in new_segs if n["role"] != "pageno" or n is best]
    if new_segs:
        _add_segments(lay, new_segs, elements)
    # a page number the page's reader could not read (digits in a Hebrew
    # book are often read as letters, "28" as אב): a short, badly read piece
    # in a corner or at the head or foot of the page is read as a number
    if not any(s.get("role") == "pageno" for s in lay["segments"]):
        cands = []
        for s in lay["segments"]:
            b, lns = s["bbox"], s.get("lines", [])
            if len(lns) != 1 or len(s.get("text", "").split()) > 3 or b[2] - b[0] > 5 * pg.lh:
                continue
            if not (b[3] < 0.1 * pg.H or b[1] > 0.9 * pg.H or at_edge(b)):
                continue
            if lns[0].get("conf", 0) < 60 or lns[0].get("junk") or s.get("role") in ("head", "foot"):
                cands.append(s)
        got = read([c["bbox"] for c in cands], "number") if cands else []
        nums = []
        for c, t in zip(cands, got):
            num = _page_number(t or "")
            if num and (num.isdigit() or len(num) >= 2):
                nums.append((c, num))
        if len(nums) == 1:
            c, num = nums[0]
            c["role"], c["text"] = "pageno", num
            c["lines"][0].update(text=num, conf=max(c["lines"][0].get("conf", 0), 70.0))
            c["lines"][0].pop("junk", None)
    # a Hebrew-letter page number must look like one: read surely, or with
    # a geresh, and no wider than its letters (ornament scrolls read as מא)
    for s in lay["segments"]:
        if s.get("role") != "pageno":
            continue
        t = s.get("text", "")
        num = _page_number(t)
        conf = min([l.get("conf", 0) for l in s.get("lines", [])] or [s.get("conf", 0)])
        if num and not num.isdigit() and not re.search(r"[\"'׳״]", t) and \
                (conf < 70 or s["bbox"][2] - s["bbox"][0] > (len(num) + 1.5) * 1.5 * pg.lh):
            s["role"] = "head"
    for e in elements:
        e["holds"] = [h for h in e["holds"] if any(s["id"] == h for s in lay["segments"])]
    lay["elements"] = elements
    lay["schema"] = SCHEMA
    return lay


def letter_image(pg: Page, b) -> np.ndarray:
    """The big letter of a decorated initial, cleaned of its pattern: the
    thick strokes (an opening wide for the pattern's thin lines) of the
    largest blob, black on white with a margin."""
    x0, y0, x1, y1 = b
    sub = pg.ink[y0:y1, x0:x1].astype(np.uint8)
    w = x1 - x0
    best = None
    n0, lab0, st0, _ = cv2.connectedComponentsWithStats(sub, 8)
    for frac in (0.12, 0.09, 0.15):
        k = max(3, int(frac * w))
        o = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(o, 8)
        if n < 2:
            continue
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[i, cv2.CC_STAT_AREA] < 0.015 * w * (y1 - y0):
            continue
        seed = lab == i
        # the letter is often set off from the pattern by a white outline:
        # then the ink blob holding the thick strokes is the whole letter
        ids = np.unique(lab0[seed & (sub > 0)])
        ids = ids[ids > 0]
        blob = np.isin(lab0, ids)
        if blob.sum() < 0.5 * sub.sum() and st0[ids, cv2.CC_STAT_HEIGHT].max() >= 0.35 * (y1 - y0):
            best = blob.astype(np.uint8)
        else:
            # grow back what the opening ate off the letter's edges
            best = cv2.dilate(seed.astype(np.uint8), np.ones((k // 2 + 1, k // 2 + 1), np.uint8)) & sub
        break
    if best is None:
        return np.zeros((0, 0), np.uint8)
    ys, xs = np.nonzero(best)
    best = best[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h = best.shape[0]
    out = np.full((h * 2, best.shape[1] + h), 255, np.uint8)
    out[h // 2:h // 2 + h, h // 2:h // 2 + best.shape[1]][best > 0] = 0
    return out


_LETTERS = "אבגדהוזחטיכלמנסעפצקרשת"


def join_initial(letter: str | None, word: str) -> tuple[str, str, bool]:
    """(letter, word with it, guessed) for a drop cap before `word` (the
    rest of the word, ום for יום): the letter read, if it makes a known
    word; else the letter that makes the commonest known word (guessed:
    a decorated letter on a patterned ground often cannot be read)."""
    core = re.match(r"^([^א-ת]*)([א-ת]*)(.*)$", word)
    pre, w, post = core.groups() if core else ("", word, "")
    lex = lexicon.load()
    if letter and letter in _LETTERS and (not lex or letter + w in lex):
        return letter, pre + letter + w + post, False
    if lex and w:
        cands = [(lex.get(c + w, 0), c) for c in _LETTERS]
        f, c = max(cands)
        if f > 0:
            return c, pre + c + w + post, True
    if letter and letter in _LETTERS:
        return letter, pre + letter + w + post, False
    return letter or "", word, True


def drop_caps(lay: dict, pg: Page, read_letter, cands: list[list[int]], direction: str = "rtl") -> list[dict]:
    """Decorated initials: a box two or more lines high, not wider than a
    few letters, set at the start of a paragraph's first line (on its right
    in a right-to-left book). Its letter is read from the cleaned image,
    joined to the first word (ום -> יום), and an 'initial' element is
    returned for each."""
    rtl = direction == "rtl"
    out = []
    for b in cands:
        bh, bw = b[3] - b[1], b[2] - b[0]
        if bh < 1.6 * pg.lh or bh > 6 * pg.lh or bw > 4 * pg.lh or bw < 0.8 * pg.lh:
            continue
        best = None
        for s in lay["segments"]:
            if s.get("role") in ("head", "foot", "pageno") or not s.get("lines"):
                continue
            ln = s["lines"][0]
            lb = ln["bbox"]
            if abs(lb[1] - b[1]) > 0.8 * pg.lh or _ov(lb[0], lb[2], b[0], b[2]) > 0.2 * bw:
                continue
            gap = b[0] - lb[2] if rtl else lb[0] - b[2]
            if -0.2 * pg.lh <= gap <= 1.5 * pg.lh and (best is None or gap < best[0]):
                best = (gap, s, ln)
        if best is None:
            continue
        _, s, ln = best
        lb = ln["bbox"]
        toks = ln["text"].split()
        if not toks:
            continue
        img = letter_image(pg, b)
        letter = read_letter(img) if img.size else None
        letter = (re.sub(r"[^א-ת]", "", letter or "") or None)
        letter = letter[0] if letter else None
        rest = toks[0]
        letter, toks[0], guessed = join_initial(letter, rest)
        if not letter:
            continue
        ln["text"] = " ".join(toks)
        s["text"] = join_lines(l["text"] for l in s["lines"] if l["text"])
        e = {"type": "initial", "bbox": [int(v) for v in b], "holds": [s["id"]], "text": letter, "drop_cap": True,
             "rest": rest, "word": toks[0], "line": [int(v) for v in lb]}
        if guessed:
            e["guessed"] = True   # chosen by the word list, not read
        out.append(e)
    return out


def leaders(pg: Page) -> list[list[int]]:
    """Dot leaders (a contents or index page: title . . . . . page): rows of
    eight or more small dots, evenly spaced."""
    n, _, st, _ = cv2.connectedComponentsWithStats(pg.ink.astype(np.uint8), 8)
    d = 0.35 * pg.lh
    dots = [st[i] for i in range(1, n) if st[i][2] <= d and st[i][3] <= d and st[i][2] >= 2 and st[i][3] >= 2
            and 0.4 <= st[i][2] / st[i][3] <= 2.5]
    dots.sort(key=lambda c: (c[1] + c[3] / 2))
    rows: list[list] = []
    for c in dots:
        cy = c[1] + c[3] / 2
        if rows and abs(cy - rows[-1][0]) < 0.25 * pg.lh:
            rows[-1][1].append(c)
        else:
            rows.append([cy, [c]])
    out = []
    for cy, cs in rows:
        cs.sort(key=lambda c: c[0])
        run = [cs[0]]
        for c in cs[1:] + [None]:
            if c is not None and c[0] - (run[-1][0] + run[-1][2]) < 1.2 * pg.lh:
                run.append(c)
                continue
            if len(run) >= 8:
                gaps = np.diff([r[0] for r in run])
                sizes = np.array([r[2] * r[3] for r in run], float)
                if gaps.std() < 0.3 * gaps.mean() and sizes.std() < 0.5 * sizes.mean():
                    out.append([int(run[0][0]), int(min(r[1] for r in run)), int(run[-1][0] + run[-1][2]),
                                int(max(r[1] + r[3] for r in run))])
            if c is not None:
                run = [c]
    # pieces of one leader (a gap in the dots) are one
    out.sort(key=lambda b: ((b[1] + b[3]) / 2, b[0]))
    merged: list[list[int]] = []
    for b in out:
        m = merged[-1] if merged else None
        if m and abs((b[1] + b[3]) / 2 - (m[1] + m[3]) / 2) < 0.3 * pg.lh:
            m[:] = _union([m, b])
        else:
            merged.append(list(b))
    return merged


def contents(lay: dict, pg: Page, read, direction: str = "rtl") -> int:
    """A contents or index page: one segment per entry (role 'index', the
    page number it gives in 'page_ref'), its title gathered from the line
    pieces on the title side of the dot leader, its number read on its own
    on the other side. Lines the leaders were read as are dropped.
    Returns the entries made."""
    rtl = direction == "rtl"
    lds = [ld for ld in leaders(pg) if ld[2] - ld[0] >= 4 * pg.lh]
    if len(lds) < 3:
        return 0
    # the leaders of a contents page end at one column, where the numbers are
    end = [ld[0] if rtl else ld[2] for ld in lds]
    med = float(np.median(end))
    lds = [ld for ld, e in zip(lds, end) if abs(e - med) <= 1.5 * pg.lh]
    if len(lds) < 3:
        return 0
    entries = []
    taken = set()
    for ld in lds:
        cy = (ld[1] + ld[3]) / 2
        y0, y1 = cy - 0.75 * pg.lh, cy + 0.75 * pg.lh
        title, num_side = [], []
        for s in lay["segments"]:
            if s.get("role") in ("head", "foot", "pageno"):
                continue
            for k, ln in enumerate(s["lines"]):
                b = ln["bbox"]
                if not (y0 <= (b[1] + b[3]) / 2 <= y1):
                    continue
                mid = (b[0] + b[2]) / 2
                if (rtl and mid > ld[2]) or (not rtl and mid < ld[0]):
                    title.append(ln)
                else:
                    num_side.append(ln)   # the number, misread, or the leader read as letters
                taken.add(id(ln))
        # the number: letters (not dots) beyond the leader's far end, on
        # its row, the group nearest the leader
        if rtl:
            nx0, nx1 = max(0, int(ld[0] - 6 * pg.lh)), ld[0]
        else:
            nx0, nx1 = ld[2], min(pg.W, int(ld[2] + 6 * pg.lh))
        sub = pg.ink[max(0, int(y0)):int(y1), nx0:nx1].astype(np.uint8)
        if sub.size == 0:
            sub = np.zeros((1, 1), np.uint8)
        n_, _, st_, _ = cv2.connectedComponentsWithStats(sub, 8)
        cs = sorted([st_[i] for i in range(1, n_) if st_[i][3] >= 0.4 * pg.lh],
                    key=lambda c: -(c[0] + c[2]) if rtl else c[0])
        nb = None
        if cs:
            grp = [cs[0]]
            for c in cs[1:]:
                prev = grp[-1]
                gap = prev[0] - (c[0] + c[2]) if rtl else c[0] - (prev[0] + prev[2])
                if gap > 0.8 * pg.lh:
                    break
                grp.append(c)
            oy = max(0, int(y0))
            nb = [nx0 + int(min(c[0] for c in grp)), oy + int(min(c[1] for c in grp)),
                  nx0 + int(max(c[0] + c[2] for c in grp)), oy + int(max(c[1] + c[3] for c in grp))]
        title.sort(key=lambda ln: -ln["bbox"][2] if rtl else ln["bbox"][0])
        entries.append({"title": title, "nb": nb, "leader": ld})
    nums = read([e["nb"] for e in entries if e["nb"]], "number") if any(e["nb"] for e in entries) else []
    k = 0
    for e in entries:
        if e["nb"]:
            e["num"] = _page_number(nums[k]) if k < len(nums) else None
            k += 1
    if sum(1 for e in entries if e["title"] and (e.get("num") or "")) < 3:
        return 0   # not a contents page (a row of dots or two elsewhere)
    # take the entry lines out of their segments
    for s in lay["segments"]:
        for ln in s["lines"]:
            if id(ln) in taken:
                ln["_drop"] = True
    _drop_lines(lay)
    new = []
    for e in entries:
        if not e["title"]:
            continue
        text = " ".join(ln["text"] for ln in e["title"] if ln["text"]).strip()
        if not text:
            continue
        bb = _union([ln["bbox"] for ln in e["title"]] + [e["leader"]] + ([e["nb"]] if e["nb"] else []))
        new.append({"text": text, "bbox": bb, "role": "index", "element": None,
                    "conf": float(np.mean([ln["conf"] for ln in e["title"]])), "page_ref": e.get("num"),
                    "lines": e["title"]})
    if new:
        _add_segments(lay, new, [])
    return len(new)


def _all_dropped(s: dict) -> bool:
    return all(ln.get("_drop") for ln in s.get("lines", []))


def _head_groups(wb: list, lh: float) -> list[list[int]]:
    """Word indices of a running head in groups set apart: a gap of more
    than a line's height (of the text, or of the head's own type when it is
    bigger: big type is spaced wider) between words, or a change of type
    size with a smaller gap. Left to right."""
    lh = max(lh, 1.1 * float(np.median([b[3] - b[1] for b in wb])))
    order = sorted(range(len(wb)), key=lambda i: wb[i][0])
    groups = [[order[0]]]
    for a, b in zip(order, order[1:]):
        gap = wb[b][0] - wb[a][2]
        ha, hb = wb[a][3] - wb[a][1], wb[b][3] - wb[b][1]
        # type of another size: taller and not hanging from the same top
        # line (a letter with a tail, ף or ק, is taller too)
        size_change = max(ha, hb) > 1.35 * min(ha, hb) and abs(wb[a][1] - wb[b][1]) > 0.15 * max(ha, hb)
        if gap > 1.0 * lh or (size_change and gap > 0.4 * lh):
            groups.append([b])
        else:
            groups[-1].append(b)
    return groups


def _known_words(text: str) -> bool:
    """Every word of the text (two letters or more, Hebrew) is in the word
    list, and the text does not read as a number itself."""
    if re.search(r"\d", text or ""):
        return False
    toks = [re.sub(r"[^א-ת]", "", t) for t in (text or "").split()]
    toks = [t for t in toks if t]
    if not toks or any(len(t) < 2 for t in toks) or _page_number(text):
        return False
    lex = lexicon.load()
    return bool(lex) and all(t in lex for t in toks)


def _outermost(lay: dict, pg: Page, s: dict, gb) -> bool:
    """Does box gb (a piece of head s) stand at the page's outer edge, in
    its outer quarter, with nothing of the head row further out?"""
    if not (gb[2] < 0.25 * pg.W or gb[0] > 0.75 * pg.W):
        return False
    left_end = gb[2] < 0.5 * pg.W
    return not any(o is not s and o.get("role") in ("head", "pageno") and
                   _ov(o["bbox"][1], o["bbox"][3], gb[1], gb[3]) > 0 and
                   (o["bbox"][2] <= gb[0] if left_end else o["bbox"][0] >= gb[2])
                   for o in lay["segments"])


def _numeral_ok(num: str, box, lh: float) -> bool:
    """A Hebrew-letter page number no wider than its letters (an ornament
    scroll or a word read as letters is wider)."""
    return num.isdigit() or box[2] - box[0] <= (len(num) + 1.5) * 1.5 * lh


# letters a numeral's letters are read as in small or worn type
_NUMERAL_LOOKS = {"ח": "תהד", "ת": "חה", "ה": "חת", "ו": "זי", "ז": "ו", "י": "ו", "ב": "כ", "כ": "ב",
                  "ד": "רח", "ר": "ד", "ס": "ם", "ט": "מ", "מ": "ט", "ע": "צ", "צ": "ע"}


def _numeral_beside(num: str, box, n: int, read) -> str:
    """The Hebrew numeral printed beside page number n: n itself, or its
    leaf (a Hebrew folio number over two printed pages, as in many older
    books). Read again in other ways, and one letter swapped for a look-
    alike, until one reading gives that number; else the first reading."""
    want = {n, (n + 1) // 2}
    tries = [num] + [t for what in ("letters", "line") for t in read([box], what)]
    seen = []
    for t in tries:
        v = re.sub(r"[^א-ת]", "", t or "")
        if 1 <= len(v) <= 4 and v not in seen:
            seen.append(v)
    for v in seen:
        if _marks.value(v) in want:
            return v
    for v in seen:
        for i, c in enumerate(v):
            for alt in _NUMERAL_LOOKS.get(c, ""):
                w = v[:i] + alt + v[i + 1:]
                if _marks.value(w) in want:
                    return w
    return num


def _split_heads(lay: dict, pg: Page, new_segs: list[dict], read=None) -> None:
    """A running head is often several items set apart (the book's title in
    big type, the section's name small, the page number in a corner, often
    as digits and as Hebrew letters side by side), read as one line: split
    it at gaps of more than a line's height between words, or where the type
    size changes, into heads of their own. When the line was read badly
    (its words do not match the word boxes, or it is unsure), each piece is
    read again on its own. A short piece at either end of the head whose
    words each read as a number is the page number: digits and a Hebrew
    numeral beside them are both kept, each as a page number."""
    rtl = lay.get("direction", "rtl") == "rtl"
    for s in list(lay["segments"]):
        if s.get("role") != "head" or len(s.get("lines", [])) != 1:
            continue
        ln = s["lines"][0]
        wb = ln.get("_wb")
        toks = ln["text"].split()
        if not wb or len(wb) < 2:
            continue
        groups = _head_groups(wb, pg.lh)
        if len(groups) < 2:
            continue
        boxes = [_union([wb[i] for i in g]) for g in groups]
        sure = len(wb) == len(toks) and ln.get("conf", 0) >= 60
        if sure:
            texts = [" ".join(toks[i] for i in sorted(g, key=lambda i: -wb[i][0] if rtl else wb[i][0]))
                     for g in groups]
        elif read is not None:
            texts = [t.strip() for t in read(boxes, "line")]
        else:
            continue
        # a page number at either end of the head: each word read as a number
        nums: dict[int, list] = {}
        if read is not None:
            for gi in {0, len(groups) - 1}:
                g = groups[gi]
                if len(g) > 3 or boxes[gi][2] - boxes[gi][0] > 6 * pg.lh:
                    continue
                # a word the line reads as a known word (רשי) is no number,
                # though the digit reader makes one of it ("34")
                if _known_words(texts[gi]):
                    continue
                # word boxes of one number found twice, overlapping: one box
                wbs = []
                for i in sorted(g, key=lambda i: wb[i][0]):
                    b = wb[i]
                    if wbs and _ov(wbs[-1][0], wbs[-1][2], b[0], b[2]) > 0.3 * min(b[2] - b[0], wbs[-1][2] - wbs[-1][0]):
                        wbs[-1] = _union([wbs[-1], b])
                    else:
                        wbs.append(list(b))
                got = read(wbs, "number")
                vals = [_page_number(t or "") for t in got]
                if not all(vals):
                    continue
                if not all(_numeral_ok(v, b, pg.lh) for v, b in zip(vals, wbs)):
                    continue
                if not any(v.isdigit() for v in vals):
                    # Hebrew letters alone: the line's own reading must agree,
                    # and they must stand at the page's outer edge, nothing of
                    # the head row further out (else a chapter or siman mark)
                    if re.sub(r"[^א-ת]", "", texts[gi]) != "".join(v for v in (vals[::-1] if rtl else vals)):
                        if len(vals) != 1 or re.sub(r"[^א-ת]", "", texts[gi]) != vals[0]:
                            continue
                    if not _outermost(lay, pg, s, boxes[gi]):
                        continue
                if any(v.isdigit() for v in vals):
                    # digits read three ways (the number reader, the line's
                    # own reading, digits only): two must agree. A word read
                    # as digits by the Latin reader (רשי as "34") does not
                    # pass, nor a stray digit added to light type ("2268")
                    line_d = re.sub(r"\D", "", texts[gi])
                    ok = True
                    for k, (v, b) in enumerate(zip(vals, wbs)):
                        if not v.isdigit():
                            continue
                        alone = re.sub(r"\D", "", (read([b], "digits") or [""])[0])
                        votes = [v, alone] + ([line_d] if line_d and sum(x.isdigit() for x in vals) == 1 else [])
                        best = max(set(votes), key=votes.count) if votes else ""
                        if not best or votes.count(best) < 2:
                            ok = False
                            break
                        vals[k] = best
                    if not ok:
                        continue
                digits = [int(v) for v in vals if v.isdigit()]
                if digits:
                    # a Hebrew numeral beside the digits counts the same page
                    # or its leaf: read it again until it does
                    for k, (v, b) in enumerate(zip(vals, wbs)):
                        if not v.isdigit():
                            vals[k] = _numeral_beside(v, b, digits[0], read)
                nums[gi] = list(zip(vals, wbs))
        # the segment keeps the first piece in reading order that is not a
        # page number; the others become segments of their own
        order = list(range(len(groups)))[::-1] if rtl else list(range(len(groups)))
        keep = next((gi for gi in order if gi not in nums and texts[gi]), None)
        if keep is None:
            continue
        ln["text"] = texts[keep]
        ln["bbox"] = boxes[keep]
        ln["_wb"] = [wb[i] for i in sorted(groups[keep], key=lambda i: -wb[i][0] if rtl else wb[i][0])]
        if len(wb) != len(toks) or ln.get("conf", 0) < 60:
            ln["conf"] = max(ln.get("conf", 0), 60.0)   # read again on its own
        s["text"], s["bbox"] = ln["text"], ln["bbox"]
        for gi in order:
            if gi == keep:
                continue
            pieces = nums.get(gi)
            if pieces is None:
                if not texts[gi]:
                    continue
                pieces = [(texts[gi], boxes[gi])]
                # (a piece read again that only reads as a number is not
                # trusted: the number test above did not pass it)
                num = _page_number(texts[gi]) if sure else None
                if num and not num.isdigit() and not re.search(r"[\"'׳״]", texts[gi]) and \
                        not _outermost(lay, pg, s, boxes[gi]):
                    num = None   # a chapter or siman letter inside the head row
                role = "pageno" if num and _numeral_ok(num, boxes[gi], pg.lh) else "head"
            else:
                role = "pageno"
            for t, mb in pieces:
                mb = [int(v) for v in mb]
                new_segs.append({"text": t, "bbox": mb, "role": role, "split": True, "element": None,
                                 "conf": ln.get("conf", 80.0), "head_number": role == "pageno" and gi in nums,
                                 "lines": [{"bbox": mb, "text": t, "conf": max(ln.get("conf", 0), 70.0) if role == "pageno" else ln.get("conf", 80.0),
                                            "height": mb[3] - mb[1], "body": ln.get("body", 0)}]})


def _footnotes(lay: dict, pg: Page, elements: list[dict]) -> None:
    """Text under a separator (a rule or fleuron across the text, in the
    lower part of the page) in smaller type than the main text: footnotes,
    in a stream of their own.

    On a Talmud page (flow found the central text with commentaries round
    it, lay["page_kinds"]) the Gemara often ends above the foot of the page
    with a rule under it, and the commentaries run on below it: the page's
    own text, not notes. There only boxes in type clearly smaller than the
    commentaries' (FOOT_TALMUD_SIZE: Hagahot HaBach and the like, set across
    the foot of the page) can be footnotes."""
    segs = [s for s in lay["segments"] if s.get("role") in ("", None) and s.get("kind") != "skip"]
    if not segs:
        return
    com: dict = {}
    small = [s for s in segs if not (FOOT_TALMUD and _talmud_text(lay, s, com))]
    sizes = [ln.get("body", 0) for s in segs for ln in s["lines"] if not ln.get("_drop")]
    if not sizes:
        return
    main = float(np.percentile(sizes, 75))
    seps = [e for e in elements if e["type"] in ("rule", "ornament") and e["bbox"][1] > 0.4 * pg.H
            and not at_foot_band(e, pg)]
    # the highest separator with only smaller type under it
    def box(s):   # without the lines that are decorations (the separator itself)
        kept = [ln["bbox"] for ln in s["lines"] if not ln.get("_drop")]
        return _union(kept) if kept else s["bbox"]

    for e in sorted(seps, key=lambda e: e["bbox"][1]):
        y = e["bbox"][3]
        below = [s for s in small if box(s)[1] >= y - 2 and not _all_dropped(s)]
        above = [s for s in segs if box(s)[3] <= e["bbox"][1] + 2 and not _all_dropped(s)]
        if not below or not above:
            continue
        bs = [ln.get("body", 0) for s in below for ln in s["lines"] if not ln.get("_drop")]
        as_ = [ln.get("body", 0) for s in above for ln in s["lines"] if not ln.get("_drop")]
        if not bs or not as_:
            continue
        big = max(float(np.median(as_)), main)
        if np.median(bs) > 0.95 * big or np.percentile(bs, 80) > big:
            continue
        _move_to_stream(lay, below, "footnote", "n", "footnotes")
        return


# 0: the separator rule takes footnotes on Talmud pages by the main text's size alone (as before round 14)
FOOT_TALMUD = os.environ.get("SEFER_OCR_FOOT_TALMUD", "1") != "0"
FOOT_TALMUD_SIZE = 0.86    # of the commentaries' type size (as flow.MARGIN_SIZE for margin notes)


def _talmud_text(lay: dict, s: dict, cache: dict) -> bool:
    """Is box S on a Talmud page and NOT in type clearly smaller than the
    page's commentaries (level 1)? CACHE keeps their size by page."""
    kinds = lay.get("page_kinds") or []
    page = (s.get("stream") or "0:").split(":")[0]
    if not page.isdigit() or int(page) >= len(kinds) or kinds[int(page)] != "talmud":
        return False
    if page not in cache:
        level = {st["id"]: st.get("level") for st in lay.get("streams", [])}
        bodies = [ln.get("body", 0) for x in lay["segments"] if level.get(x.get("stream")) == 1
                  and (x.get("stream") or "").split(":")[0] == page for ln in x.get("lines", [])]
        cache[page] = float(np.median(bodies)) if bodies else 0.0
    com = cache[page]
    mine = [ln.get("body", 0) for ln in s.get("lines", []) if not ln.get("_drop")]
    return not com or not mine or float(np.median(mine)) >= FOOT_TALMUD_SIZE * com


def at_foot_band(e: dict, pg: Page) -> bool:
    return e["bbox"][1] > 0.9 * pg.H


def _move_to_stream(lay: dict, segs: list[dict], role: str, suffix: str, label: str) -> None:
    ids = {s["id"] for s in segs}
    page = segs[0]["stream"].split(":")[0] if segs and ":" in segs[0].get("stream", "") else "0"
    sid = f"{page}:{suffix}"
    for s in segs:
        s["role"] = role
        s["stream"] = sid
    moved = [p for p in lay.get("paragraphs", []) if p["segs"] and set(p["segs"]) <= ids]
    pids = {p["id"] for p in moved}
    for p in moved:
        p["stream"] = sid
    for st in lay.get("streams", []):
        st["paragraphs"] = [x for x in st["paragraphs"] if x not in pids]
    # a paragraph split between the text and the notes: its note part
    # becomes a paragraph of its own
    for p in lay.get("paragraphs", []):
        if p["id"] in pids:
            continue
        rest = [x for x in p["segs"] if x in ids]
        if rest and len(rest) < len(p["segs"]):
            p["segs"] = [x for x in p["segs"] if x not in ids]
            np_ = {"id": _new_pid(lay), "stream": sid, "segs": rest, "heading": False, "starts_fresh": False,
                   "open_end": p.get("open_end", False)}
            p["open_end"] = True
            lay["paragraphs"].append(np_)
            for s in lay["segments"]:
                if s["id"] in rest:
                    s["para"] = np_["id"]
            moved.append(np_)
    if not moved:
        return
    lay.setdefault("streams", []).append({"id": sid, "page": 0, "level": 9, "lane": "", "band": 0,
                                          "label": label, "size": 0.0, "pitch": 0.0,
                                          "paragraphs": [p["id"] for p in moved]})


def note_roles(lay: dict, direction: str = "rtl") -> int:
    """Notes the layout filed in the main text, put with the footnotes by
    their numbers. After marks.link: a line that opens a note ("note": n)
    which a marker of the page calls is a footnote wherever it was filed
    (a page with no separator above its notes, or with a note box taken
    for a heading). Its box goes to the footnote stream, and with it the
    main-text boxes of the notes' part of the page: those below the top of
    the notes; and, where the notes are set in columns narrower than the
    text above them, every such narrow box under the last full-width one
    (the end of a note that began on the page before stands there with no
    number). Only when two notes of the page are called by markers, or
    the page has footnotes already; and the notes are in smaller type than
    the lines their markers stand in, or lie among the footnotes already
    found (a numbered list in the text, seif by seif, is not notes).
    Returns the boxes moved."""
    segs = [s for s in lay["segments"] if s.get("kind") == "text"]
    moved_all = 0
    for side in sorted({_marks._side(s) for s in segs}):
        mine = [s for s in segs if _marks._side(s) == side and s.get("lines")]
        called = {m.get("note") for s in mine for ln in s["lines"] for m in ln.get("marks", []) if m.get("note")}
        if not called:
            continue
        feet = [s for s in mine if s.get("role") == "footnote"]
        free = [s for s in mine if s.get("role") in ("", None, "heading")]
        # (a lone number under everything else is the page number, whatever it was filed as)
        low = max(s["bbox"][3] for s in free + feet)
        free = [s for s in free if not (len(s["lines"]) == 1 and _page_number((s.get("text") or "").strip())
                                        and s["bbox"][3] >= low and len(free) > 1)]
        seeds = [s for s in free if any(ln.get("note") in called for ln in s["lines"])]
        if not seeds:
            continue
        opened = {ln["note"] for s in mine for ln in s["lines"] if ln.get("note") in called}
        if len(opened) < 2 and not feet:
            continue
        # the markers stand in the text, in larger type than the notes they call
        calls = [ln for s in mine if s not in seeds for ln in s["lines"]
                 if any(m.get("note") for m in ln.get("marks", []))]
        size = lambda lns: float(np.median([ln.get("body") or ln.get("height", 20) for ln in lns]))
        among = bool(feet) and min(s["bbox"][1] for s in seeds) >= min(s["bbox"][1] for s in feet)
        if not calls or (not among and size([ln for s in seeds for ln in s["lines"]]) > 0.93 * size(calls)):
            continue        # (a box among the footnotes already found needs no such proof)
        lh = float(np.median([ln.get("height", 20) for s in seeds for ln in s["lines"]]))
        first = min(s["bbox"][1] for s in seeds)
        top = min([first] + [s["bbox"][1] for s in feet])
        # notes in columns under full-width text: the notes begin under the last full-width box
        width = lambda s: s["bbox"][2] - s["bbox"][0]
        col = float(np.median([width(s) for s in seeds]))
        wide = [s for s in free if s not in seeds and width(s) > 1.4 * col and s["bbox"][3] <= first + lh]
        if wide and not feet:
            top = min(top, max(s["bbox"][3] for s in wide))
            move = [s for s in free if s["bbox"][1] >= top - 0.5 * lh and (s in seeds or width(s) < 1.25 * col)]
        else:
            move = [s for s in free if s["bbox"][1] >= top - 0.5 * lh]
        if not move:
            continue
        _join_stream(lay, move, "footnote", "n", "footnotes", direction)
        moved_all += len(move)
    return moved_all


def _join_stream(lay: dict, segs: list[dict], role: str, suffix: str, label: str, direction: str = "rtl") -> None:
    """_move_to_stream when the stream may be there already: its paragraphs
    and the new ones are put in reading order (columns from the outer
    side in, each from the top)."""
    page = segs[0]["stream"].split(":")[0] if ":" in (segs[0].get("stream") or "") else "0"
    sid = f"{page}:{suffix}"
    old = next((st for st in lay.get("streams", []) if st["id"] == sid), None)
    had = list(old["paragraphs"]) if old else []
    if old:
        lay["streams"].remove(old)
    _move_to_stream(lay, segs, role, suffix, label)
    st = next((x for x in lay.get("streams", []) if x["id"] == sid), None)
    if st is None:
        if old:
            lay["streams"].append(old)
        return
    byid = {s["id"]: s for s in lay["segments"]}
    paras = {p["id"]: p for p in lay["paragraphs"]}
    ids = [x for x in dict.fromkeys(had + st["paragraphs"]) if x in paras and paras[x]["segs"]]
    boxes = {x: byid[paras[x]["segs"][0]]["bbox"] for x in ids}       # where each paragraph begins
    x0, x1 = min(b[0] for b in boxes.values()), max(b[2] for b in boxes.values())
    mid = (x0 + x1) / 2
    two = sum(1 for b in boxes.values() if b[2] <= mid + 0.05 * (x1 - x0) or b[0] >= mid - 0.05 * (x1 - x0)) >= 0.8 * len(boxes) \
        and any(b[2] <= mid + 0.05 * (x1 - x0) for b in boxes.values()) and any(b[0] >= mid - 0.05 * (x1 - x0) for b in boxes.values())

    def key(x):
        b = boxes[x]
        if not two:
            return (0, b[1])
        right = (b[0] + b[2]) / 2 > mid
        return (0 if right == (direction == "rtl") else 1, b[1])
    st["paragraphs"] = sorted(ids, key=key)
    if old:
        for k in ("page", "level", "lane", "band", "label", "size", "pitch"):
            if k in old:
                st[k] = old[k]


def _new_pid(lay: dict) -> str:
    n = 1 + max([int(p["id"][1:]) for p in lay.get("paragraphs", []) if p["id"][1:].isdigit()] or [0])
    return f"p{n}"


def _drop_lines(lay: dict) -> None:
    """Take out the lines marked as decorations; segments left empty go,
    with their paragraphs."""
    gone = set()
    for s in lay["segments"]:
        ls = s.get("lines", [])
        if not any(ln.get("_drop") for ln in ls):
            continue
        keep = [ln for ln in ls if not ln.get("_drop")]
        if not keep:
            gone.add(s["id"])
            continue
        s["lines"] = keep
        s["text"] = join_lines(ln["text"] for ln in keep if ln["text"])
        s["bbox"] = _union([ln["bbox"] for ln in keep])
    if not gone:
        return
    lay["segments"] = [s for s in lay["segments"] if s["id"] not in gone]
    for p in lay.get("paragraphs", []):
        p["segs"] = [x for x in p["segs"] if x not in gone]
    empty = {p["id"] for p in lay.get("paragraphs", []) if not p["segs"]}
    lay["paragraphs"] = [p for p in lay.get("paragraphs", []) if p["id"] not in empty]
    for st in lay.get("streams", []):
        st["paragraphs"] = [x for x in st["paragraphs"] if x not in empty]
    lay["streams"] = [st for st in lay.get("streams", []) if st["paragraphs"]]


def _add_segments(lay: dict, new: list[dict], elements: list[dict]) -> None:
    """Text found in decorations (page numbers): segments in the page's
    running head / page number stream."""
    n = 1 + max([int(s["id"][1:]) for s in lay["segments"] if s["id"][1:].isdigit()] or [0])
    for ns in sorted(new, key=lambda ns: (ns["bbox"][1], -ns["bbox"][2])):
        hf = ns["role"] in ("head", "foot", "pageno")
        suffix = ":h" if hf else ":i" if ns["role"] == "index" else ":t"
        sid = next((st["id"] for st in lay.get("streams", []) if st["id"].endswith(suffix)), "0" + suffix)
        st = next((st for st in lay.get("streams", []) if st["id"] == sid), None)
        if st is None:
            st = {"id": sid, "page": 0, "level": -1 if hf else 0, "lane": "", "size": 0.0, "pitch": 0.0,
                  "label": {":h": "running head / page number", ":i": "contents / index"}.get(suffix, "titles"),
                  "paragraphs": []}
            if suffix == ":t":
                lay.setdefault("streams", []).insert(0, st)
            else:
                lay.setdefault("streams", []).append(st)
        pid = _new_pid(lay)
        b = ns["bbox"]
        seg = {"id": f"s{n}", "kind": "text", "bbox": b,
               "lines": ns.get("lines") or [{"bbox": b, "text": ns["text"], "conf": ns["conf"], "height": b[3] - b[1],
                                              "body": round(0.7 * (b[3] - b[1]), 1)}],
               "text": ns["text"], "he": None, "role": ns["role"], "para": pid, "stream": sid, "part": 0}
        if ns["role"] == "index":
            seg["page_ref"] = ns.get("page_ref")
            for ln in seg["lines"]:
                ln.pop("_drop", None)
        n += 1
        lay["segments"].append(seg)
        lay["paragraphs"].append({"id": pid, "stream": sid, "segs": [seg["id"]],
                                  "heading": ns["role"] in ("title", "heading"),
                                  "role": ns["role"], "starts_fresh": True, "open_end": False})
        st["paragraphs"].append(pid)
        if ns.get("element") is not None:
            elements[ns["element"]]["holds"].append(seg["id"])


# -- decorated initials read by someone else ---------------------------------
# A decorated letter on a patterned ground is often beyond tesseract. Until
# our own letter model reads them, the app may ask the person's connected AI
# model (opt-in) for the letter: only a small crop of the letter and the start
# of its line is sent, and the model answers with the letter alone.

INITIAL_PROMPT = ("This is a small crop of a printed Hebrew book page. It shows a large decorated "
                  "first letter (drop cap) and the start of the line it begins. Which Hebrew letter is "
                  "the decorated one? Reply with that one letter only, or ? if you cannot tell.")


def _page_gray(work: Path, lay: dict, stem: str):
    from PIL import Image
    img = Path(work) / "pages" / lay.get("image", stem + ".png")
    if not img.exists():
        return None
    with Image.open(img) as im:
        g = np.array(im.convert("L"))
    W, H = lay.get("size", [0, 0])
    if W and g.shape[1] != W:
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
    return g


def initials(work: Path, write: bool = True, only_guessed: bool = False) -> list[dict]:
    """Every drop cap of a read book: {key, index (in the page's elements),
    letter, word, guessed, crop}. With write, saves a crop of each (the
    letter and the start of its line) as work/rescan/initial_<page>_<n>.png;
    crop is its path inside the work folder."""
    work = Path(work)
    out = []
    for lp in sorted((work / "layout").glob("*.json")):
        lay = json.loads(lp.read_text(encoding="utf-8"))
        gray = None
        for i, e in enumerate(lay.get("elements") or []):
            if e.get("type") != "initial" or (only_guessed and not e.get("guessed")):
                continue
            item = {"key": lp.stem, "index": i, "letter": e.get("text", ""), "word": e.get("word", ""),
                    "guessed": bool(e.get("guessed")), "read_by": e.get("read_by", ""), "crop": ""}
            if write:
                if gray is None:
                    gray = _page_gray(work, lay, lp.stem)
                if gray is not None:
                    b = list(e["bbox"])
                    if e.get("line"):
                        b = _union([b, e["line"]])
                        h = e["bbox"][3] - e["bbox"][1]
                        # the letter and about two of its heights of the line
                        if lay.get("direction", "rtl") == "rtl":
                            b[0] = max(b[0], e["bbox"][0] - 2 * h)
                        else:
                            b[2] = min(b[2], e["bbox"][2] + 2 * h)
                    pad = max(4, (e["bbox"][3] - e["bbox"][1]) // 6)
                    H, W = gray.shape
                    crop = gray[max(0, b[1] - pad):min(H, b[3] + pad), max(0, b[0] - pad):min(W, b[2] + pad)]
                    (work / "rescan").mkdir(exist_ok=True)
                    rel = f"rescan/initial_{lp.stem}_{i}.png"
                    fileio.imwrite(work / rel, crop)
                    item["crop"] = rel
            out.append(item)
    return out


def set_initial(work: Path, key: str, index: int, letter: str, how: str = "ai") -> str:
    """Put the letter read by someone else (how: 'ai', 'model', 'typed') into
    drop cap `index` of page `key`, and join it to its word again. Returns
    the new word ('' if the answer is not a Hebrew letter: nothing changes).
    The page's translation is dropped, so it is translated again."""
    letter = re.sub(r"[^א-ת]", "", letter or "")
    if len(letter) != 1:
        return ""
    letter = {"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"}.get(letter, letter)
    work = Path(work)
    lp = work / "layout" / f"{key}.json"
    lay = json.loads(lp.read_text(encoding="utf-8"))
    e = (lay.get("elements") or [])[index]
    if e.get("type") != "initial":
        raise KeyError(f"element {index} of page {key!r} is not a drop cap")
    sg = next((s for s in lay["segments"] if s.get("id") in e.get("holds", [])), None)
    old = e.get("word", "")
    core = re.match(r"^([^א-ת]*)([א-ת]*)(.*)$", e.get("rest", ""))
    pre, w, post = core.groups() if core else ("", "", "")
    word = pre + letter + w + post
    if sg is not None and sg.get("lines"):
        ln = sg["lines"][0]
        toks = ln["text"].split()
        if toks and (toks[0] == old or not old):
            toks[0] = word
            ln["text"] = " ".join(toks)
            sg["text"] = join_lines(l["text"] for l in sg["lines"] if l["text"])
    e.setdefault("ocr_text", e.get("text", ""))
    e["text"], e["word"], e["read_by"] = letter, word, how
    e.pop("guessed", None)
    fileio.write_json(lp, lay)
    for f in (work / "translations" / f"{key}.json", work / "out" / f"{key}.jpg"):
        if f.exists():
            f.unlink()
    return word
