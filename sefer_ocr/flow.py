"""Reading order, paragraphs and continuity (extractor 3).

OCR engines hand back lines grouped in their own way, which on anything but a
plain one-column page does not say how the text is *read*: which column comes
first (right-to-left books start on the right), which small-type column is a
commentary that runs on its own beside the main text (Rashi and Tosafot round
the Gemara, margin notes, footnotes), where a paragraph really ends, and
whether the last paragraph of a page goes on over the page.

This module works from the ink, not from OCR, so it holds for scripts OCR
reads badly (Rashi script) as well:

1. find_lines(): text lines from the ink: letters smeared sideways into
   lines, never across a white channel that runs down several lines (a
   column gutter), lines that touch split at the emptiest row.
2. build_blocks(): lines stacked in one column with the same type size form a
   block (a piece of a column).
3. streams: blocks are grouped by type size; a size that sits on both sides
   of larger type (the commentaries round the Gemara) is split by side.
   Each stream is read on its own, block by block, in reading order
   (order_blocks: the column rules of Breuel, 2002, for either direction).
4. paragraphs(): within a stream, a new paragraph starts after a short last
   line, at an indented line, after extra space, or at a heading; a
   paragraph that reaches the foot of one column and goes on at the head of
   the next stays one paragraph.
5. link_pages(): the last paragraph of a stream that is still open at the end
   of a page (its last line is full and has no closing stop) joins the first
   paragraph of the matching stream on the next page when that one does not
   start fresh. Consecutive pages are on opposite sides of the spine, so a
   commentary on the right of one page continues on the left of the next.

Each paragraph becomes one or more segments (one per column piece), so the
renderer still fills one box at a time, while the translator gets whole
paragraphs in reading order (see translate.py).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from . import layout as L
from .preprocess import paper_mask  # noqa: F401  (used by extract)

RTL_LANGS = {"hebrew", "yiddish", "aramaic", "ladino", "judeo-arabic", "arabic", "persian", "farsi", "urdu"}
SCRIPTS = {
    "rtl_hebrew": re.compile(r"[֐-׿יִ-ﭏ]"),
    "arabic": re.compile(r"[؀-ۿ]"),
    "latin": re.compile(r"[A-Za-zÀ-ɏ]"),
    "cyrillic": re.compile(r"[Ѐ-ӿԀ-ԯ]"),
    "greek": re.compile(r"[Ͱ-Ͽἀ-῾]"),
}
CLOSING = (".", ":", "׃", "!", "?", ".\"", ".”", ":\"")


def closes(text: str, end_marks: tuple = ()) -> bool:
    """Does a paragraph's last line end its sentence? A stop, or a bracket
    left dangling at the very end with no partner on the line: OCR of
    small or Rashi-script type reads a closing ':' or '.' as '[' or ']'
    (glued to the last word), which real text never ends a line with."""
    t = text.strip().strip("\u200e\u200f ")
    if t.endswith(CLOSING + tuple(end_marks)):
        return True
    if t.endswith(("[", "(")):
        return True
    if t.endswith("]") and "[" not in t:
        return True
    # (two readings merged word by word, or a stop read as a bracket next to
    # a real one: '[]', ']]', a bracket with no partner on the line)
    if t.endswith(("]", ")")) and (t.endswith(("[]", "()")) or t.count("[") != t.count("]")
                                    or t.count("(") != t.count(")")):
        return True
    return False


def paragraph_open(last_text: str, short: bool, heading: bool, end_marks: tuple = ()) -> bool:
    """Can the paragraph run on past the end of its page or column: its last
    line runs the full width and does not end with a stop."""
    return bool(not short and not heading and not closes(last_text, end_marks))


def direction_of(lang: str) -> str:
    return "rtl" if lang.strip().lower() in RTL_LANGS else "ltr"


def script_of(lang: str) -> re.Pattern:
    l = lang.strip().lower()
    if l in {"arabic", "persian", "farsi", "urdu"}:
        return SCRIPTS["arabic"]
    if l in RTL_LANGS:
        return SCRIPTS["rtl_hebrew"]
    from . import alphabets      # Russian, Greek... (alphabets.LANGUAGES)
    other = alphabets.find(l)
    if other and other.script in ("Cyrillic", "Greek"):
        return SCRIPTS[other.script.lower()]
    return SCRIPTS["latin"]


# ---------------------------------------------------------------- lines

@dataclass
class Line:
    bbox: list[int]
    body: float          # type size: height of the middle 80% of the ink
    height: int          # box height
    text: str = ""
    conf: float = 0.0
    words: list = field(default_factory=list)


def letter_height(ink: np.ndarray) -> float:
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    hs = st[1:, cv2.CC_STAT_HEIGHT]
    ws = st[1:, cv2.CC_STAT_WIDTH]
    ok = (hs >= 5) & (hs < ink.shape[0] / 25) & (ws < 6 * hs) & (ws > 0.15 * hs)
    return float(np.median(hs[ok])) if ok.sum() > 20 else 20.0


def _split_tall(ink: np.ndarray, box, pitch: float) -> list[list[int]]:
    """Two lines that touch (an ascender meeting a descender) come out as one
    tall component: cut it at the emptiest rows, one cut per extra line."""
    x0, y0, x1, y1 = box
    h = y1 - y0
    if h < 1.25 * pitch:
        return [box]
    prof = (ink[y0:y1, x0:x1] > 0).sum(1).astype(float)
    prof = np.convolve(prof, np.ones(3) / 3, "same")
    p75 = np.percentile(prof, 75)
    narrow = x1 - x0 < 3 * pitch

    def cuts_for(n):
        cuts, ends = [], []
        for k in range(1, n):
            c = int(k * h / n)
            lo, hi = max(1, c - int(0.3 * pitch)), min(h - 1, c + int(0.3 * pitch))
            if hi <= lo:
                continue
            c = lo + int(np.argmin(prof[lo:hi]))
            # a real gap between two lines: few pixels of ink on that row (an
            # ascender or descender), against a full line's worth in the bodies
            # (a word or two at a line end: a descender meeting an ascender
            # is a large share of so narrow a piece, so judge the row by the
            # letter bodies on either side of it)
            thin = 0.25 * p75
            if narrow:
                thin = max(thin, 0.25 * min(prof[:c].max(), prof[c:].max()))
            if prof[c] >= thin:
                continue
            # the middle of the thin rows, so that a descender stays with its
            # own line and an ascender with its own; one cut for each white
            a, b = c, c
            while a > 0 and prof[a - 1] < thin:
                a -= 1
            while b < h - 1 and prof[b + 1] < thin:
                b += 1
            if not cuts or a > ends[-1]:
                cuts.append((a + b + 1) // 2)
                ends.append(b)
        # every slice must hold a line body, not just ascenders or descenders
        edges = [0] + cuts + [h]
        if any(prof[a:b].max(initial=0) < 0.5 * p75 for a, b in zip(edges, edges[1:])):
            return []
        return cuts

    # lines set tighter than the page's usual pitch (small type in a margin
    # note, a crowded line end) fit one line more than the height suggests
    n = max(2, int(round(h / pitch)))
    cuts = cuts_for(n)
    more = cuts_for(n + 1)
    if len(more) > len(cuts):
        cuts = more
    if not cuts:
        return [box]
    out, a = [], 0
    for c in cuts + [h]:
        sub = ink[y0 + a:y0 + c, x0:x1]
        cols = np.nonzero(sub.any(0))[0]
        rows = np.nonzero(sub.any(1))[0]
        if len(cols) and len(rows):
            out.append([x0 + int(cols[0]), y0 + a + int(rows[0]), x0 + int(cols[-1]) + 1, y0 + a + int(rows[-1]) + 1])
        a = c
    return out


def _absorb_inside(boxes: list[list[int]]) -> list[list[int]]:
    """A piece left on its own inside a line's box (a word whose ascender
    or descender reached into the line beside it, so it never joined its
    own) would be read twice: once in the line's crop, once on its own.
    Fold it into the line whose row it shares."""
    boxes = sorted((list(b) for b in boxes), key=lambda b: b[0] - b[2])  # widest first
    out: list[list[int]] = []
    for b in boxes:
        h = b[3] - b[1]
        # inside, or mostly inside (a piece can reach a few pixels past the
        # line's end, or hold the line's first word, which the line's own
        # box lost: Dicta 004_p2, 002_p6)
        home = next((o for o in out if min(o[2], b[2]) - max(o[0], b[0]) >= 0.3 * (b[2] - b[0])
                     and min(o[3], b[3]) - max(o[1], b[1]) >= 0.6 * min(h, o[3] - o[1])), None)
        if home is None:
            out.append(b)
        else:
            home[0], home[2] = min(home[0], b[0]), max(home[2], b[2])
            home[1], home[3] = min(home[1], b[1]), max(home[3], b[3])
    return out


def _attach_small(boxes: list[list[int]], small: list[list[int]], xh: float,
                  gap: float = 1.5) -> list[list[int]]:
    """A short word or a stop at the end (or start) of a line is smaller
    than the line finder's speck limit, so its line's box stopped a word
    space short of it and the word was never read (Dicta's Rashi pages:
    לי, חי, פ' צ', a final ':'). Grow the line's box over such a piece when
    it sits in the line's row, at most GAP letter heights beyond its end,
    with no other line nearer, and not past the edge the lines above and
    below keep: a speck in a gutter or a margin note stays out."""
    out = [list(b) for b in boxes]
    for s in sorted(small, key=lambda b: b[0]):
        sh = s[3] - s[1]
        if sh < 0.25 * xh:
            continue
        best = None
        for b in out:
            bh = b[3] - b[1]
            if min(b[3], s[3]) - max(b[1], s[1]) < 0.5 * sh or s[1] < b[1] - 0.3 * bh or s[3] > b[3] + 0.3 * bh:
                continue
            d = s[0] - b[2] if s[0] >= b[2] else b[0] - s[2] if s[2] <= b[0] else -1
            if d < 0:
                best = None   # inside or over a line already
                break
            if best is None or d < best[0]:
                best = (d, b)
        if best is not None and best[0] <= gap * xh:
            b = best[1]
            # not past the column's edge: most lines above and below end
            # there (median: a head row can be wider); beyond it is a margin note (Vilna: עי', ודף beside
            # the Gemara), not this line's last word
            bh = b[3] - b[1]
            near = [o for o in out if o is not b and abs((o[1] + o[3]) - (b[1] + b[3])) < 6 * bh
                    and min(o[2], b[2]) - max(o[0], b[0]) > 0.5 * min(o[2] - o[0], b[2] - b[0])]
            if not near:
                continue
            if s[0] >= b[2] and s[2] > float(np.median([o[2] for o in near])) + 0.5 * xh:
                continue
            if s[2] <= b[0] and s[0] < float(np.median([o[0] for o in near])) - 0.5 * xh:
                continue
            b[0], b[1], b[2], b[3] = min(b[0], s[0]), min(b[1], s[1]), max(b[2], s[2]), max(b[3], s[3])
    return out


def _split_gaps(ink: np.ndarray, box, gap: int) -> list[list[int]]:
    """Cut a box at every run of empty columns wider than gap."""
    x0, y0, x1, y1 = box
    col = ink[y0:y1, x0:x1].any(0)
    out, start, run = [], None, 0
    for i, c in enumerate(list(col) + [False] * (gap + 1)):
        if c:
            if start is None:
                start = i
            run, end = 0, i + 1
        elif start is not None:
            run += 1
            if run > gap:
                out.append([x0 + start, y0, x0 + end, y1])
                start = None
    return out or [list(box)]


def _is_column_gap(ink: np.ndarray, a: int, b: int, y0: int, y1: int, pitch: float,
                   reach: float = 5.0) -> bool:
    """Is the white between x=a and x=b on the row y0..y1 a column gutter?
    Take the rows a few lines above and below that have text on both sides
    of it; if, somewhere between a and b, (nearly) none of them has ink, the
    white runs down the page: a gutter. A wide word space has letters of
    the lines above and below in it."""
    H, W = ink.shape
    r0, r1 = max(0, int(y0 - reach * pitch)), min(H, int(y1 + reach * pitch))
    m = int(3 * pitch)
    left = ink[r0:r1, max(0, a - m):a].any(1)
    right = ink[r0:r1, b:min(W, b + m)].any(1)
    rows = left & right
    if rows.sum() < 1.5 * pitch:
        # rows with text on both sides within a quarter line: the lines of
        # two columns need not keep in step (after a heading or a blank
        # line in one of them they sit a little apart)
        d = max(1, int(0.5 * pitch)) | 1
        grow = np.ones(d)
        rows = (np.convolve(left, grow, "same") > 0) & (np.convolve(right, grow, "same") > 0) & (left | right)
    # a rule drawn across the columns (under a running head, over notes),
    # even a slanting one: a few rows whose ink runs unbroken through the
    # whole white and on past both sides of it (words leave spaces; a band
    # of letter height is a word, not a rule)
    e = max(1, int(0.5 * pitch))
    if a - e >= 0 and b + e <= W:
        full = (ink[r0:r1, a - e:b + e] > 0).all(1)
        any_ink = ink[r0:r1, max(0, a - m):min(W, b + m)].any(1)
        i = 0
        while i < len(full):
            if not full[i]:
                i += 1
                continue
            j = i
            while j < len(full) and full[j]:
                j += 1
            if j - i <= 0.35 * pitch:
                rows[i:j] = False
                # a row alone on its side of the rule (a running head over
                # two columns): the text beyond the rule (the columns under
                # it) says nothing about the white in this row
                # (the ends of a slanting rule reach a few rows past its
                # band: those are not text)
                # (y0..y1 is where the two pieces overlap: the row's own
                # letters reach a little further)
                sl = int(0.35 * pitch)
                ry0, ry1 = max(0, y0 - r0 - 2 * sl), max(0, y1 - r0 + 2 * sl)
                if r0 + j <= y0 and not any_ink[j + sl:ry0].any() and not any_ink[ry1:].any():
                    rows[:j] = False
                elif r0 + i >= y1 and not any_ink[:ry0].any() and not any_ink[ry1:max(ry1, i - sl)].any():
                    rows[i:] = False
            i = j
    if b - a < 2:
        return False
    if rows.sum() < 1.5 * pitch:
        # too few lines nearby with text on both sides (short last lines of
        # paragraphs leave one side bare): look further up and down before
        # calling it a word space
        if reach < 12:
            return _is_column_gap(ink, a, b, y0, y1, pitch, reach * 2.5)
        return False
    if _white_channel(ink[r0:r1, a:b], rows, a, b, pitch):
        return True
    # a title or heading set across both columns a few lines above (or
    # below) fills the gutter's rows there: the white may still run through
    # the lines on the other side of this row. Only when the lines right
    # next to the row on the title's side are clear of the gutter too: a
    # heading over two columns has text across the gutter just above it
    own = np.zeros_like(rows)
    own[max(0, y0 - r0):max(0, y1 - r0)] = True
    idx = np.arange(len(rows))
    near = int(2.5 * pitch)
    gap_ink = (ink[r0:r1, a:b] > 0).any(1)
    for side, beyond in ((idx < y0 - r0, (idx >= y1 - r0) & (idx < y1 - r0 + near)),
                         (idx >= y1 - r0, (idx < y0 - r0) & (idx >= y0 - r0 - near))):
        sel = rows & (side | own)
        if gap_ink[beyond].any() or sel.sum() - (rows & own).sum() < 1.5 * pitch:
            continue
        if _white_channel(ink[r0:r1, a:b], sel, a, b, pitch):
            return True
    return False


def _white_channel(gap: np.ndarray, rows: np.ndarray, a: int, b: int, pitch: float) -> bool:
    """Do the rows `rows` of the white between x=a and x=b (gap = its ink)
    leave a channel that no letter crosses, wide enough for a gutter?"""
    mid = gap[rows] > 0
    frac = mid.mean(0)
    # a few columns wide, to step over a stray speck
    k = max(1, int(0.15 * pitch))
    if len(frac) > k:
        frac = np.convolve(frac, np.ones(k) / k, "valid")
    white = frac < 0.04
    if not white.any():
        return False
    if b - a >= 1.2 * pitch:
        return True
    # a white no wider than a word space must also leave a wide channel:
    # word spaces that happen to line up over a few lines (a river) leave
    # one a few pixels wide; a gutter is white through (nearly) all of its
    # width, however narrow the book set it
    run = best = 0
    for w in white:
        run = run + 1 if w else 0
        best = max(best, run)
    need = 0.65 * pitch
    if rows.sum() >= 1.8 * pitch:
        # with lines enough to go by (over two, word spaces line up by
        # chance), white through most of the gap will do
        need = min(need, 0.8 * (b - a))
    return best + min(k, len(frac)) - 1 >= need


def _lines_run_through(boxes: list[list[int]], a: int, b: int, y0: int, y1: int,
                       pitch: float, reach: float = 8.0) -> bool:
    """Do the text lines above and below run through the white between x=a
    and x=b, rather than stop on either side of it? Then it is a wide word
    space (a heading set justified across its column), not a gutter, even
    if the ink test found a white channel: a column through letters meets
    ink on only a few rows of each line, so a few lines can leave one.
    Counted in whole lines (the pieces the smear made), each line of the two
    columns beside a gutter stops at it."""
    near = [o for o in boxes if o[3] > y0 - reach * pitch and o[1] < y1 + reach * pitch
            and not (o[1] < y1 and o[3] > y0)]
    cross, pairs = _cross_and_pairs(near, a, b, pitch)
    return cross >= 2 and cross > 2 * pairs


def _cross_and_pairs(near: list[list[int]], a: int, b: int, pitch: float,
                     in_step: bool = True) -> tuple[int, int]:
    """Of these lines: how many run through the white between x=a and x=b,
    and on how many rows one line stops and another starts with white
    between them that overlaps it (the two sides of a gutter). in_step:
    the two lines of a pair must share their row; else they may be up to
    about half a line apart (the lines of two columns need not keep in step)."""
    cross = sum(1 for o in near if o[0] <= a and o[2] >= b)
    return cross, len(_pair_edges(near, a, b, pitch, in_step))


def _pair_edges(near: list[list[int]], a: int, b: int, pitch: float,
                in_step: bool = True) -> list[tuple[int, int]]:
    """(start and end of the left line, start and end of the right line)
    for each row of _cross_and_pairs' pairs."""
    m = 3 * pitch
    out = []
    for l in near:
        if not a - m <= l[2] < b:
            continue
        rs = [r for r in near if r[0] > l[2] and r[0] <= b + m and _ov(l[2], r[0], a, b) > 0 and
              (min(l[3], r[3]) - max(l[1], r[1]) > 0.5 * min(l[3] - l[1], r[3] - r[1]) if in_step
               else abs((l[1] + l[3]) - (r[1] + r[3])) < 0.6 * max(l[3] - l[1], r[3] - r[1]))]
        if rs:
            r = min(rs, key=lambda r: r[0])
            out.append((l[0], l[2], r[0], r[2]))
    return out


def _columns_on_one_side(boxes: list[list[int]], a: int, b: int, y0: int, y1: int,
                         pitch: float, reach: float = 8.0) -> bool:
    """Do the lines just under (or just over) this row stand in two columns
    either side of the white between x=a and x=b, none running through it?
    Then the row is the first (or last) line of those columns, though text
    set across the whole width on its other side hid the gutter from the
    ink test."""
    below = [o for o in boxes if y1 - 2 <= o[1] and o[3] <= y1 + reach * pitch]
    above = [o for o in boxes if y0 - reach * pitch <= o[1] and o[3] <= y0 + 2]
    for side, other in ((below, above), (above, below)):
        edges = _pair_edges(side, a, b, pitch, in_step=False)
        cross, _ = _cross_and_pairs(side, a, b, pitch, in_step=False)
        o_cross, o_pairs = _cross_and_pairs(other, a, b, pitch, in_step=False)
        if len(edges) >= 3 and 3 * cross <= len(edges) and o_cross >= 2 and o_pairs == 0:
            # the white must hold the whole gutter, not just reach into it
            # (a heading across both columns may have a word space there)
            tol = 0.3 * pitch
            c0, gl, gr, c1 = (float(np.median([e[k] for e in edges])) for k in range(4))
            if not (a <= gl + tol and b >= gr - tol):
                continue
            # and the row is set in those columns: it starts at the left
            # column's edge or ends at the right one's (a heading centred
            # across both columns does neither)
            row = [o for o in boxes if o[1] < y1 and o[3] > y0 and o[0] <= a and o[2] >= b]
            r0 = min((o[0] for o in row), default=a)
            r1 = max((o[2] for o in row), default=b)
            if abs(r0 - c0) < 2 * pitch or abs(r1 - c1) < 2 * pitch:
                return True
    return False


def join_pieces(boxes: list[list[int]], pitch: float, ink: np.ndarray) -> list[list[int]]:
    """Join pieces of one line that the smear left apart, when the white
    between them is a word space and not a column gutter. Two passes: the
    first judges each white by the ink above and below it; the second takes
    another look at the whites the first called gutters, with the lines it
    made: where whole lines run through that white, it is a word space (a
    heading set justified across its column, with only a line or two of text
    near it for the ink test to go by)."""
    def ink_gutter(cur, o):
        return _is_column_gap(ink, cur[2], o[0], max(cur[1], o[1]), min(cur[3], o[3]), pitch)

    def passes(columns):
        """columns(cur, o): a gutter by the lines found before, or None."""
        first = _join(pieces, pitch, lambda cur, o: ink_gutter(cur, o) or bool(columns and columns(cur, o)))
        lines = [list(b) for b in first]
        return _join(first, pitch, lambda cur, o: not _lines_run_through(
            lines, cur[2], o[0], min(cur[1], o[1]), max(cur[3], o[3]), pitch)
            or bool(columns and columns(cur, o)))

    pieces = [list(b) for b in boxes]
    lines = passes(None)
    # with whole lines to go by: a row the ink test let run across a gutter
    # (text set across the full width over or under two columns hides it)
    # is cut again where the lines just under or over it stand in two columns
    # (row by row: each row cut lets the one next to it see the columns)
    for _ in range(6):
        if not any(_columns_on_one_side(lines, p[2], q[0], min(p[1], q[1]), max(p[3], q[3]), pitch)
                   for p, q in _gaps(pieces, lines)):
            break
        found = lines
        cut = passes(lambda cur, o: _columns_on_one_side(
            found, cur[2], o[0], min(cur[1], o[1]), max(cur[3], o[3]), pitch))
        if sorted(cut) == sorted(lines):
            break
        lines = cut
    return lines


def _gaps(pieces: list[list[int]], lines: list[list[int]]):
    """Neighbouring pieces that were joined into one line, with white between."""
    for ln in lines:
        inside = sorted((p for p in pieces if p[0] >= ln[0] and p[2] <= ln[2] and p[1] >= ln[1]
                         and p[3] <= ln[3]), key=lambda p: p[0])
        for p, q in zip(inside, inside[1:]):
            if q[0] > p[2]:
                yield p, q


def _column_beside(boxes: list[list[int]], piece: list[int], a: int, b: int, pitch: float) -> bool:
    """Is the narrow piece the edge of a column on its side of the white
    between x=a and x=b: two or more lines a few lines above or below it,
    under it, that stop at that white instead of running through it? (A
    seif letter or a lone last word has the lines of its own column running
    through the white beside it, or at most another lone word on its side.)"""
    right = piece[0] >= b - 1
    n = 0
    for q in boxes:
        if q is piece or (q[1] < piece[3] and q[3] > piece[1]):
            continue
        if min(abs(q[1] - piece[3]), abs(piece[1] - q[3])) > 5 * pitch:
            continue
        if _ov(q[0], q[2], piece[0], piece[2]) <= 0:
            continue
        if (q[0] >= a if right else q[2] <= b):
            n += 1
    return n >= 2


def _join(boxes: list[list[int]], pitch: float, is_gutter) -> list[list[int]]:
    boxes = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        order = sorted(range(len(boxes)), key=lambda i: boxes[i][0])
        used = [False] * len(boxes)
        out = []
        for i in order:
            if used[i]:
                continue
            cur = boxes[i]
            for j in order:
                if used[j] or j == i or boxes[j][0] < cur[2] - 0.5 * pitch:
                    continue
                o = boxes[j]
                hmin = min(cur[3] - cur[1], o[3] - o[1])
                hmax = max(cur[3] - cur[1], o[3] - o[1])
                vov = min(cur[3], o[3]) - max(cur[1], o[1])
                gap = o[0] - cur[2]
                if vov < 0.5 * hmin or hmax > 2.6 * hmin or gap > 6 * hmax:
                    continue
                # a piece of a letter or two (a bold seif letter, a lone
                # word) a word space from the rest is never a column of its own
                # (same type size, and no more than a wide word space apart)
                small = o if o[2] - o[0] <= cur[2] - cur[0] else cur
                narrow = (small[2] - small[0] < 2.5 * hmax and gap < 0.75 * pitch
                          and vov > 0.8 * hmin
                          and not _column_beside(boxes, small, cur[2], o[0], pitch))
                if gap > 0.4 * hmax and not narrow and is_gutter(cur, o):
                    # a gutter: pieces further along lie beyond it too
                    break
                cur = [min(cur[0], o[0]), min(cur[1], o[1]), max(cur[2], o[2]), max(cur[3], o[3])]
                used[j] = True
                changed = True
            used[i] = True
            out.append(cur)
        boxes = out
    return boxes


def page_gutters(ink: np.ndarray, boxes: list[list[int]], pitch: float, xh: float) -> list[tuple]:
    """White channels that run down a good part of the page between text on
    both sides: (x0, x1, y0, y1) of each. Judged over long stretches of the
    page at once, so the first and last rows of two columns (where a head
    or a full-width heading over them leaves the line-by-line test too
    little to go by) are cut like the rest. The page is looked at in bands;
    a channel must line up through bands covering a third of the text."""
    wide = [b for b in boxes if b[2] - b[0] > 6 * xh]
    if len(wide) < 6:
        return []
    H, W = ink.shape
    top, bot = min(b[1] for b in wide), max(b[3] for b in wide)
    n_bands = 9
    edges = np.linspace(top, bot, n_bands + 1).astype(int)
    k = max(1, int(0.15 * pitch))
    m = int(3 * pitch)
    runs_per_band = []
    for y0, y1 in zip(edges, edges[1:]):
        band = ink[y0:y1]
        rows = band.any(1)
        runs = []
        if rows.sum() >= 0.25 * (y1 - y0):  # (a band with text in it)
            frac = np.convolve((band[rows] > 0).mean(0), np.ones(k) / k, "same")
            white = frac < 0.03
            x = 0
            while x < W:
                if not white[x]:
                    x += 1
                    continue
                a = x
                while x < W and white[x]:
                    x += 1
                if x - a >= 0.8 * xh and a > 2 * xh and x < W - 2 * xh:
                    # text on both sides in this band
                    l = band[rows][:, max(0, a - m):a].any(1)
                    r = band[rows][:, x:min(W, x + m)].any(1)
                    # (the lines of two columns need not stand row by row:
                    # where they are set on different line steps, or one
                    # side has a heading's white round it, few rows have
                    # ink on both sides; each side has text in the band)
                    if (l & r).sum() >= 0.15 * (y1 - y0) or \
                            ((l & r).sum() >= 0.03 * (y1 - y0) and min(l.sum(), r.sum()) >= 0.1 * (y1 - y0)):
                        runs.append((a, x))
        runs_per_band.append(runs)
    out = []
    used = set()
    for i in range(n_bands):
        for j, (a, b) in enumerate(runs_per_band[i]):
            if (i, j) in used:
                continue
            chain, ca, cb = [i], a, b
            missed = 0
            for i2 in range(i + 1, n_bands):
                nxt = [(j2, r) for j2, r in enumerate(runs_per_band[i2])
                       if (i2, j2) not in used and min(cb, r[1]) - max(ca, r[0]) >= 0.5 * xh]
                if not nxt:
                    # one band may miss it (a heading across both columns)
                    missed += 1
                    if missed > 1:
                        break
                    continue
                missed = 0
                j2, r = max(nxt, key=lambda t: min(cb, t[1][1]) - max(ca, t[1][0]))
                used.add((i2, j2))
                ca, cb = max(ca, r[0]), min(cb, r[1])
                chain.append(i2)
            if len(chain) >= 3:
                # a band at either end may hold the gutter's first or last
                # rows under a head or over a foot that crosses it: take it
                # in (cut_at_gutters still cuts only lines with no ink there)
                out.append((ca, cb, int(edges[max(0, chain[0] - 1)]), int(edges[min(n_bands, chain[-1] + 2)])))
    return out


def _ends_with_column(p: list[int], boxes: list[list[int]], a: int, b: int, pitch: float, xh: float,
                      both_ends: bool = False) -> bool:
    """Does the piece P, which runs across the gutter a..b, end where the
    lines of the column just beside the gutter end (the column's outer edge
    near P)? Then it is two lines of two columns read as one. On a Talmud
    page there are more than two columns, and the outermost edges over the
    whole gutter (cut_at_gutters' `outer`) belong to another column.
    BOTH_ENDS: do both of its ends meet a column's edge?"""
    cy = (p[1] + p[3]) / 2
    near = [o for o in boxes if o is not p and abs((o[1] + o[3]) / 2 - cy) < 8 * pitch]
    right = [o[2] for o in near if b - 2 <= o[0] <= b + 2 * xh]
    left = [o[0] for o in near if a - 2 * xh <= o[2] <= a + 2]
    r_ok = sum(abs(p[2] - r) < xh for r in right) >= 2
    l_ok = sum(abs(p[0] - l) < xh for l in left) >= 2
    return (r_ok and l_ok) if both_ends else (r_ok or l_ok)


def cut_at_gutters(boxes: list[list[int]], ink: np.ndarray, pitch: float, xh: float) -> list[list[int]]:
    """Cut every line that runs across a page gutter (page_gutters) where it
    has no ink of its own in the gutter: two lines of two columns read as
    one. A line with letters in the gutter (a heading set across both
    columns) is left whole."""
    gutters = page_gutters(ink, boxes, pitch, xh)
    if not gutters:
        return boxes
    # the outer edges of the columns beside each gutter: a line of the
    # columns starts or ends at one of them; a heading centred over both
    # columns does neither, and stays whole
    outer = {}
    for a, b, y0, y1 in gutters:
        near = [o for o in boxes if y0 <= (o[1] + o[3]) / 2 <= y1]
        ls = [o[0] for o in near if o[2] <= a + 2]
        rs = [o[2] for o in near if o[0] >= b - 2]
        # (when every row was read across the gutter, the lines across it
        # show the columns' outer edges as well)
        cross = [o for o in near if o[0] < a and o[2] > b]
        ls = ls or [o[0] for o in cross]
        rs = rs or [o[2] for o in cross]
        outer[(a, b, y0, y1)] = (np.percentile(ls, 10) if ls else None, np.percentile(rs, 90) if rs else None)
    out = []
    for bx in boxes:
        parts = [bx]
        for a, b, y0, y1 in gutters:
            c0, c1 = outer[(a, b, y0, y1)]
            nxt = []
            for p in parts:
                cy = (p[1] + p[3]) / 2
                at_edge = (c0 is not None and abs(p[0] - c0) < 2 * pitch) or \
                          (c1 is not None and abs(p[2] - c1) < 2 * pitch) or \
                          _ends_with_column(p, boxes, a, b, pitch, xh)
                # (a letter of a column may stand a hair into the gutter as
                # measured: only its inner part must be white)
                e = int(0.2 * xh) if b - a >= 1.2 * xh else 0
                if p[0] < a and p[2] > b and y0 <= cy <= y1 and at_edge and not ink[p[1]:p[3], a + e:b - e].any():
                    mid = (a + b) // 2
                    for q0, q1 in ((p[0], mid), (mid, p[2])):
                        cols = np.nonzero(ink[p[1]:p[3], q0:q1].any(0))[0]
                        # (a speck beyond the gutter is not a line)
                        if len(cols) and cols[-1] + 1 - cols[0] >= 1.2 * xh:
                            nxt.append([q0 + int(cols[0]), p[1], q0 + int(cols[-1]) + 1, p[3]])
                else:
                    nxt.append(p)
            parts = nxt
        out += parts
    return out


def cut_at_channels(boxes: list[list[int]], ink: np.ndarray, pitch: float, xh: float,
                    min_lines: float = 4.0) -> list[list[int]]:
    """Cut a line at a white gap that runs on straight down through the
    lines above and below it, with text on both sides: a short gutter
    (page_gutters wants a gutter down a third of the page). On a Talmud
    page Tosafot and Rashi stand side by side over the Gemara for a few
    lines only, and their lines were read across the gutter as one. A word
    space does not line up through MIN_LINES lines."""
    H, W = ink.shape
    m = int(3 * pitch)
    out = []
    for p in boxes:
        x0, y0, x1, y1 = p
        if x1 - x0 < 6 * xh:
            out.append(p)
            continue
        cols = ink[y0:y1, x0:x1].any(0)
        cuts = []
        x = 0
        n = len(cols)
        while x < n:
            if cols[x]:
                x += 1
                continue
            a = x
            while x < n and not cols[x]:
                x += 1
            if a == 0 or x == n or x - a < xh:
                continue
            g0, g1 = x0 + a, x0 + x
            core = ink[:, g0 + 1:g1 - 1].any(1)
            top = y0
            while top > 0 and not core[top - 1]:
                top -= 1
            bot = y1
            while bot < H and not core[bot]:
                bot += 1
            if bot - top < min_lines * pitch:
                continue
            both = ink[top:bot, max(0, g0 - m):g0].any(1) & ink[top:bot, g1:min(W, g1 + m)].any(1)
            if both.sum() < 0.5 * (min_lines - 1) * pitch:
                continue
            # white on one side of the line only: a heading over two
            # columns has it too, under it; the line is two columns' first
            # (or last) row only where its ends are the columns' edges
            above, below = both[:y0 - top].sum(), both[y1 - top:].sum()
            if min(above, below) < 0.5 * pitch and not _ends_with_column(p, boxes, g0, g1, pitch, xh, both_ends=True):
                continue
            cuts.append((g0, g1))
        if not cuts:
            out.append(p)
            continue
        edges = [x0] + [c for g in cuts for c in g] + [x1]
        for q0, q1 in zip(edges[::2], edges[1::2]):
            c = np.nonzero(ink[y0:y1, q0:q1].any(0))[0]
            if len(c):
                out.append([q0 + int(c[0]), y0, q0 + int(c[-1]) + 1, y1])
    return out



EDGE_TIED = os.environ.get("SEFER_OCR_EDGE_TIED", "1") != "0"   # 0: a line running through nearby always forbids cut_at_column_edges' cut
ROW_GAP = 1.2        # white of a first or last row at the columns' gutter, in letter heights, at least
EDGE_TIED_MAX = 4    # lines running through near a line to be cut, at most (more: running text, whatever its words do)


EDGE_MIN_PIECE = 6.0  # each piece of a line cut on the wider evidence, in letter heights, at least
EDGE_GAP = 1.5        # ... and the white cut at, over the line's usual word space


def _word_gap(sub: np.ndarray, xh: float) -> float:
    """The usual word space of a line (ink): the median of its white runs of
    a quarter letter height or more."""
    cols = sub.any(0)
    gaps, x, n = [], 0, len(cols)
    while x < n:
        if cols[x]:
            x += 1
            continue
        a = x
        while x < n and not cols[x]:
            x += 1
        if a and x < n and x - a >= 0.25 * xh:
            gaps.append(x - a)
    return float(np.median(gaps)) if gaps else 0.0


def _tied_at(o: list[int], ink: np.ndarray, r: float, l: float, xh: float) -> bool:
    """Does the line O break at both edges of the white r..l: one of its
    words ends at r, another starts at l (each within 0.4 of a letter
    height), and it has white of its own next to each?"""
    x0, y0, x1, y1 = o
    cols = ink[y0:y1, x0:x1].any(0)
    runs = _word_runs(cols, max(2, int(0.25 * xh)))
    tol = 0.4 * xh
    return any(abs(x0 + b - r) <= tol for _, b in runs) and any(abs(x0 + a - l) <= tol for a, _ in runs)


def _row_of_columns(p: list[int], left: list, right: list, ink: np.ndarray, r: float, l: float, xh: float) -> bool:
    """Is P, a line across the white r..l with the two columns on one side
    of it only (LEFT: their lines that end at r or are tied there, RIGHT:
    those that start at l or are tied), a row of those columns and no
    heading over them? It starts where the one column's lines start and
    ends where the other's end, its box is as tall as theirs, a word of it
    ends at r and one starts at l, and between the two it is white, over a
    width no word space has."""
    if len(left) < 2 or len(right) < 2 or l - r < ROW_GAP * xh:
        return False
    x0, y0, x1, y1 = p
    if ink[y0:y1, int(r) + 2:int(l) - 1].any() or not _tied_at(p, ink, r, l, xh):
        return False
    if abs(x0 - float(np.median([o[0] for o in left]))) > xh or abs(x1 - float(np.median([o[2] for o in right]))) > xh:
        return False
    h = float(np.median([o[3] - o[1] for o in left + right]))
    return 0.75 * h <= y1 - y0 <= 1.3 * h


def cut_at_column_edges(boxes: list[list[int]], ink: np.ndarray, pitch: float, xh: float) -> list[list[int]]:
    """Cut a line where the lines above AND below it stand in two columns:
    three or more of them end at one x and three or more start a little
    further on, and none runs across the white between. The line was read
    across that white because something small fills it: on a Talmud page
    the Torah Or references (במדבר ו) printed in the gutter beside a Gemara
    line tie it to the Rashi line beside it. What sits in the gutter
    becomes a piece of its own.

    Two or three such rows often stand together (the rows of Rashi and
    Tosafot over the Gemara or under it, each tied by a reference or set
    a word space apart): each runs through beside the others and hides
    the columns from them. A line that breaks at both edges of the white
    as the line itself does (_tied_at) is taken for what it is, two
    columns' lines, and counts with the lines that end and start there
    (EDGE_TIED). And the first or last row of two columns, with the
    columns on one side of it only, is cut when it is plainly a row of
    theirs (_row_of_columns); a heading over two columns is not."""
    out = []
    for p in boxes:
        x0, y0, x1, y1 = p
        if x1 - x0 < 6 * xh:
            out.append(p)
            continue
        cuts = _edge_cuts(p, boxes, ink, pitch, xh)
        if not cuts:
            out.append(p)
            continue
        edges = [x0] + [c for g in cuts for c in g] + [x1]
        pieces = list(zip(edges[::2], edges[1::2])) + list(cuts)
        for q0, q1 in pieces:
            if q1 <= q0:
                continue
            sub = ink[y0:y1, q0:q1]
            c = np.nonzero(sub.any(0))[0]
            rws = np.nonzero(sub.any(1))[0]
            if len(c):
                out.append([q0 + int(c[0]), y0 + int(rws[0]), q0 + int(c[-1]) + 1, y0 + int(rws[-1]) + 1])
    return out


def _edge_cuts(p: list[int], boxes: list[list[int]], ink: np.ndarray, pitch: float, xh: float) -> list[tuple[int, int]]:
    """Where cut_at_column_edges() cuts the line P: the white between two
    columns, (a, b) for each place."""
    x0, y0, x1, y1 = p
    cy = (y0 + y1) / 2
    near = [o for o in boxes if o is not p and 0.5 * pitch < abs((o[1] + o[3]) / 2 - cy) < 4 * pitch
            and min(o[2], x1) - max(o[0], x0) > 0]
    ends = [o[2] for o in near if x0 + 3 * xh < o[2] < x1 - 3 * xh]
    cuts = []
    for r in sorted(set(ends)):
        if cuts and r < cuts[-1][1]:
            continue
        at_r = [o for o in near if abs(o[2] - r) <= 0.5 * xh]
        starts = [o[0] for o in near if r + 0.4 * xh <= o[0] <= r + 4 * xh]
        if not EDGE_TIED and (len(at_r) < 3 or len(starts) < 3):
            continue
        if not starts:
            continue
        l = int(np.median(starts))
        at_l = [o for o in near if abs(o[0] - l) <= 0.5 * xh]
        if l - r < 0.4 * xh or not at_l:
            continue
        through = [o for o in near if o[0] < r - xh and o[2] > l + xh]
        everything = len(through)
        tied = []
        if EDGE_TIED and through and _tied_at(p, ink, r, l, xh):
            tied = [o for o in through if _tied_at(o, ink, r, l, xh)]
        if len(at_r) + len(tied) < 3 or len(at_l) + len(tied) < 3:
            continue
        mid = lambda o: (o[1] + o[3]) / 2
        above = lambda o: mid(o) < cy
        n_ab = sum(map(above, at_r + at_l)) + 2 * sum(map(above, tied))
        n_be = len(at_r) + len(at_l) + 2 * len(tied) - n_ab
        if n_ab < 2 or n_be < 2:
            # the columns on one side only: a heading over them, or their first (last) row
            side = [o for o in at_r + at_l + tied if above(o) == (n_ab >= 2)]
            if not EDGE_TIED or not _row_of_columns(p, [o for o in side if o not in at_l],
                                                     [o for o in side if o not in at_r], ink, r, l, xh):
                continue
        # A line nearby runs through: not a gutter. With EDGE_TIED: one
        # that is two columns' lines tied does not count, nor one that
        # lies beyond the columns' lines found (a heading over the
        # first rows, the central text under the last).
        if EDGE_TIED:
            ys = [mid(o) for o in at_r + at_l + tied]
            through = [o for o in through if not any(o is t for t in tied) and min(ys) <= mid(o) <= max(ys)]
        if through or len(tied) > EDGE_TIED_MAX:
            continue
        real_ab = sum(map(above, at_r + at_l))
        if tied or everything != len(through) or len(at_r) < 3 or len(at_l) < 3 or real_ab < 2 \
                or len(at_r) + len(at_l) - real_ab < 2:
            # cut on the wider evidence (tied rows, a first row, a line beyond the columns
            # set aside): then both pieces are a column's line, not a word or two, and
            # the white is no word space of this line
            if min(r - x0, x1 - l) < EDGE_MIN_PIECE * xh or l - r < EDGE_GAP * _word_gap(ink[y0:y1, x0:x1], xh):
                continue
        cuts.append((int(r) + 1, int(l) - 1))
    return cuts


SIZE_CUT = os.environ.get("SEFER_OCR_SIZE_CUT", "1") != "0"   # 0: cut_at_size_change() cuts nothing
SIZE_STEP = 1.3      # type sizes this far apart on the two sides of a column's edge are two kinds of text
SIZE_MIN_SMALL = 3.0  # ink of the smaller type, in letter heights of the page, at least
SIZE_MIN_LARGE = 5.0  # ... and of the larger
SIZE_BEYOND = 2      # lines wholly beyond the edge that must stand near the piece cut off


def _word_runs(cols: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """Runs of inked columns no further apart than GAP: words, more or less."""
    runs, x, n = [], 0, len(cols)
    while x < n:
        if not cols[x]:
            x += 1
            continue
        a = x
        while x < n and (cols[x] or cols[x:x + gap].any()):
            x += 1
        runs.append((a, x))
    return runs


def piece_size(sub: np.ndarray, xh: float) -> list[int]:
    """Type size of a piece of a line (ink as booleans), a word at a time:
    for each of its words the height of the band that holds the middle 80%
    of the word's ink. Their median is the piece's size. A word at a time,
    so that a descender of the line above or a large first word that the
    box took in moves one word's measure and not the piece's."""
    hs = []
    for a, b in _word_runs(sub.any(0), max(2, int(0.25 * xh))):
        if b - a < 0.5 * xh:
            continue
        prof = sub[:, a:b].sum(1)
        c = np.cumsum(prof) / max(1, prof.sum())
        hs.append(int(np.searchsorted(c, 0.9)) - int(np.searchsorted(c, 0.1)))
    return hs


def _two_sizes(small: list[int], large: list[int]) -> bool:
    """Do the words of two pieces (piece_size; SMALL the one of the lower
    median) show two sizes of type? The medians stand SIZE_STEP apart, and
    four in five words of the smaller piece are smaller than the larger
    piece's usual word."""
    ms, ml = float(np.median(small)), float(np.median(large))
    return ml >= SIZE_STEP * max(1.0, ms) and sum(h < ml for h in small) >= 0.8 * len(small)


def _size_cut(p: list[int], boxes: list[list[int]], ink: np.ndarray, pitch: float, xh: float) -> tuple[int, int] | None:
    """Where cut_at_size_change() would cut the line P: (a, b), the white
    columns of the page between its two pieces; None for no cut."""
    x0, y0, x1, y1 = p
    if x1 - x0 < 5 * xh:
        return None
    cy = (y0 + y1) / 2
    near = [o for o in boxes if o is not p and 0.5 * pitch < abs((o[1] + o[3]) / 2 - cy) < 6 * pitch
            and min(o[2], x1) - max(o[0], x0) > 0]
    if len(near) < 3:
        return None
    sub = ink[y0:y1, x0:x1] > 0
    cols = sub.any(0)
    n = len(cols)
    for left in (True, False):          # the neighbours' left edges, then their right edges
        es = sorted(e for e in (o[0] if left else o[2] for o in near) if x0 + 1.5 * xh < e < x1 - 1.5 * xh)
        seen: list[float] = []
        for e in es:
            at = [e2 for e2 in es if abs(e2 - e) <= 0.5 * xh]
            if len(at) < 3 or any(abs(e - s) <= xh for s in seen):
                continue
            edge = float(np.median(at))
            seen.append(edge)
            # the line's own white at that edge: the widest gap whose side
            # towards the column stands where the column's lines begin
            k = int(round(edge)) - x0
            best = None
            x, hi = max(1, int(k - xh)), min(n - 1, int(k + xh))
            while x < hi:
                if cols[x]:
                    x += 1
                    continue
                a = x
                while x < n and not cols[x]:
                    x += 1
                if x < n and x - a >= max(2, 0.2 * xh) and abs((x if left else a) - k) <= 0.7 * xh \
                        and (best is None or x - a > best[1] - best[0]):
                    best = (a, x)
            if best is None:
                continue
            a, b = best
            inner, outer = (sub[:, b:], sub[:, :a]) if left else (sub[:, :a], sub[:, b:])
            # text of its own stands beyond the edge near by as well (a
            # column of notes, the next column): two lines or more that lie
            # wholly on that side, where the piece to be cut off lies
            o0, o1 = (x0, x0 + a) if left else (x0 + b, x1)
            beyond = [o for o in near if (o[2] <= edge + 0.5 * xh if left else o[0] >= edge - 0.5 * xh)
                      and o[2] - o[0] >= 2 * xh and min(o[2], o1) - max(o[0], o0) > 0]
            if len(beyond) < SIZE_BEYOND:
                continue
            pieces = [(piece_size(q, xh), int(q.any(0).sum())) for q in (inner, outer)]
            if not pieces[0][0] or not pieces[1][0]:
                continue
            (small, w_small), (large, w_large) = sorted(pieces, key=lambda q: float(np.median(q[0])))
            # The smaller type must be a few words wide (a verse number set
            # beside its line, a note's letter, stay with the line) and the
            # larger a few words more (one large or bold word that opens a
            # paragraph is no change of type).
            if w_small < SIZE_MIN_SMALL * xh or w_large < SIZE_MIN_LARGE * xh:
                continue
            if _two_sizes(small, large):
                return x0 + a, x0 + b
    return None


def cut_at_size_change(boxes: list[list[int]], ink: np.ndarray, pitch: float, xh: float) -> list[list[int]]:
    """Cut a line where the lines above and below it end (three or more of
    them start or end at one x) and where, at that very place, the line has
    white and its type changes size: text of another kind was read on with
    it. On a Talmud page these are the small references of the margin (Ein
    Mishpat, Mesoret haShas, Torah Or) glued to a line of Tosafot or of the
    Gemara, and a Gemara line run on into the commentary beside it. The
    line readers scale a line by its type size and read the smaller part
    as junk; cut, each part is read at its own size and filed with its own
    kind. The size test is made only at a column's edge: over a whole line
    the measure is too easily moved (by a neighbour's descenders, a large
    first word) to say where a line should be cut."""
    if not SIZE_CUT:
        return boxes
    out = []
    todo = list(boxes)
    for _ in range(2):          # a line can have a margin at both ends
        nxt = []
        for p in todo:
            cut = _size_cut(p, boxes, ink, pitch, xh)
            if cut is None:
                out.append(p)
                continue
            x0, y0, x1, y1 = p
            for q0, q1 in ((x0, cut[0]), (cut[1], x1)):
                sub = ink[y0:y1, q0:q1]
                c = np.nonzero(sub.any(0))[0]
                rws = np.nonzero(sub.any(1))[0]
                if len(c):
                    nxt.append([q0 + int(c[0]), y0 + int(rws[0]), q0 + int(c[-1]) + 1, y0 + int(rws[-1]) + 1])
        todo = nxt
    return out + todo


TRIM_SLICES = os.environ.get("SEFER_OCR_TRIM", "1") != "0"   # 0: trim_slices() changes nothing
TRIM_WHITE = 0.12     # rows with ink under this share of the line's fullest row are white between two bands
TRIM_EDGE = 0.3       # the box's outermost row over this share of the slice's fullest row: the box cuts through a band
TRIM_PEAK = 0.5       # the slice's fullest row, of the line's own
TRIM_HEIGHT = 0.6     # the slice's height, of the line's own band, at most


def trim_slices(boxes: list[list[int]], ink: np.ndarray, xh: float) -> list[list[int]]:
    """Take off a line's box the slice of the NEXT line it reaches into.

    Lines set tight touch one another (an ascender meets a descender); the
    pieces they are cut into do not all end on the same row, and a line
    joined from such pieces has a box that runs some rows into the line
    above or below: a strip of that line's letters, cut through, at the
    box's edge. The line then measures as type twice its size (its ink
    fills the box from top to bottom), leaves its column's block for one of
    its own, and is read with half a line of other letters in its picture.

    A slice is taken off when it is a band of its own at the box's top or
    bottom (white rows between it and the line's band, TRIM_WHITE), cut
    through by the box's edge (TRIM_EDGE: a line's own ink thins out
    towards its box's edge), as dense as running text (TRIM_PEAK: vowel
    points and accents are not), lower than the line's own band
    (TRIM_HEIGHT), and inside the box of another line that stands over or
    under this one. The white rows stay with the line (its ascenders or
    descenders are in them)."""
    if not TRIM_SLICES:
        return boxes
    out = []
    for p in boxes:
        x0, y0, x1, y1 = p
        h = y1 - y0
        if x1 - x0 < 4 * xh or h < 1.5 * xh:
            out.append(p)
            continue
        prof = (ink[y0:y1, x0:x1] > 0).sum(1).astype(float)
        peak = float(prof.max())
        if peak <= 0:
            out.append(p)
            continue
        dark = prof >= TRIM_WHITE * peak
        # bands of dark rows; white of one or two rows inside a band does not part it
        bands, a = [], None
        for i in range(h + 1):
            if i < h and dark[i]:
                if a is None:
                    a = i
            elif a is not None:
                if bands and a - bands[-1][1] < 3:
                    bands[-1][1] = i
                else:
                    bands.append([a, i])
                a = None
        if len(bands) < 2:
            out.append(p)
            continue
        main = max(bands, key=lambda b: prof[b[0]:b[1]].sum())
        mh, mpeak = main[1] - main[0], float(prof[main[0]:main[1]].max())
        ny0, ny1 = y0, y1
        for top, b in ((True, bands[0]), (False, bands[-1])):
            if b is main or (b[0] > 0 if top else b[1] < h):
                continue
            sp = float(prof[b[0]:b[1]].max())
            edge = prof[0] if top else prof[h - 1]
            if b[1] - b[0] > TRIM_HEIGHT * mh or sp < TRIM_PEAK * mpeak or edge < TRIM_EDGE * sp:
                continue
            sy0, sy1 = y0 + b[0], y0 + b[1]
            # another line's box holds the slice, and that line stands beyond this one's band
            def holds(o):
                if o is p or _ov(o[0], o[2], x0, x1) < 0.5 * (x1 - x0):
                    return False
                if not (o[1] <= sy0 and o[3] >= sy1):
                    return False
                return (o[1] + o[3]) / 2 < y0 + main[0] if top else (o[1] + o[3]) / 2 > y0 + main[1]
            wide = [o for o in boxes if o[2] - o[0] >= 4 * xh]
            if not any(holds(o) for o in wide):
                continue
            if top:
                ny0 = sy1
            else:
                ny1 = sy0
        out.append([x0, ny0, x1, ny1] if (ny0, ny1) != (y0, y1) else p)
    return out


def clean_ink(ink: np.ndarray, gray: np.ndarray, vrules: list | None = None) -> np.ndarray:
    """Drop what the threshold found that is not print: faint marks (the
    edge of the paper, the shadow of the next page, show-through) and long
    thin upright strokes (page edges, column rules), which would otherwise
    tie the lines beside them together."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    if n < 3:
        return ink
    darkest = np.full(n, 255, np.int32)
    np.minimum.at(darkest, lab.ravel(), gray.ravel().astype(np.int32))
    area = st[:, cv2.CC_STAT_AREA].astype(float)
    order = np.argsort(darkest[1:])
    cum = np.cumsum(area[1:][order])
    ink_level = float(darkest[1:][order][np.searchsorted(cum, cum[-1] / 2)])
    paper = float(np.percentile(gray, 90))
    cut = (ink_level + paper) / 2
    xh = letter_height(ink)
    keep = np.ones(n, bool)
    keep[0] = False
    keep[1:] &= darkest[1:] <= cut
    w, h = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]
    upright = np.zeros(n, bool)
    upright[1:] = (h[1:] > 8 * xh) & (w[1:] < 0.6 * xh)
    keep &= ~upright
    if vrules is not None:
        # column rules (dark, not page edges): lines must not run across them
        for i in np.nonzero(upright & (darkest <= cut))[0]:
            x, y = st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP]
            vrules.append([int(x), int(y), int(x + w[i]), int(y + h[i])])
    return np.where(keep[lab], ink, 0).astype(ink.dtype)


def cut_at_rules(boxes: list[list[int]], vrules: list[list[int]], ink: np.ndarray) -> list[list[int]]:
    """A line box that runs across a printed column rule is two lines, one
    each side (Mikraot Gedolot rules off the verses from Onkelos)."""
    out = []
    for b in boxes:
        parts = [b]
        for r in vrules:
            nxt = []
            for p in parts:
                rx = (r[0] + r[2]) / 2
                h = p[3] - p[1]
                if p[0] + h < rx < p[2] - h and _ov(p[1], p[3], r[1], r[3]) > 0.5 * h:
                    for q in ([p[0], p[1], int(r[0]), p[3]], [int(r[2]), p[1], p[2], p[3]]):
                        cols = np.nonzero(ink[q[1]:q[3], q[0]:q[2]].any(0))[0]
                        if len(cols):
                            nxt.append([q[0] + int(cols[0]), q[1], q[0] + int(cols[-1]) + 1, q[3]])
                else:
                    nxt.append(p)
            parts = nxt
        out += parts
    return out


def find_lines(ink: np.ndarray, xh: float | None = None,
               vrules: list | None = None) -> tuple[list[Line], list[list[int]], float]:
    """Text lines of a binarised page (ink = 255). Returns (lines, rules, xh):
    rules are thin horizontal strokes (separators above footnotes, ornaments)."""
    xh = xh or letter_height(ink)
    H, W = ink.shape
    # letters and word spaces smeared into lines; a column gutter is wider
    # than a word space, so columns stay apart here; wider word spaces
    # (justified lines, large type) are bridged below, unless they line up
    # with breaks in the lines above and below (then it is a gutter)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(0.6 * xh)) | 1, 1))
    smear = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(smear, 8)
    raw, rules, small = [], [], []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if w < 1.2 * xh and h < 2 * xh:
            # specks, a lone point or stop; or a short word at a line's
            # end, a word space from it (לי, חי, פ' צ'): _attach_small
            small.append([int(x), int(y), int(x + w), int(y + h)])
            continue
        # a long rule printed a hair askew is taller than it is thick: its
        # ink per column is what tells it from a line of text
        if w > 4 * xh and (h < 0.45 * xh or (h < 1.5 * xh and w > 15 * xh and area < 0.35 * xh * w)):
            rules.append([int(x), int(y), int(x + w), int(y + h)])
            continue
        fill = (ink[y:y + h, x:x + w] > 0).mean()
        if fill < 0.04:
            continue  # frames, borders
        raw.append([int(x), int(y), int(x + w), int(y + h)])
    # pitch of ordinary lines, to recognise two lines stuck together
    hs = np.array([b[3] - b[1] for b in raw if b[2] - b[0] > 6 * xh]) if raw else np.array([])
    pitch = float(np.median(hs)) if len(hs) else 1.6 * xh
    boxes = []
    for b in raw:
        h = b[3] - b[1]
        w = b[2] - b[0]
        if h > 1.25 * pitch and w >= 1.2 * xh:
            # lines stuck together by ascenders and descenders, or a picture:
            # text splits at the white between its lines, a picture does not.
            # Narrow pieces too: in tightly set type (Rashi-script books) a
            # word or two whose ascenders meet the line above make a piece
            # two lines tall, which would join both lines into one
            parts = _split_tall(ink, b, pitch)
            if len(parts) == 1 and h > 3 * pitch and w > 4 * xh:
                continue
            # a cut row can run across a gutter (the lines of two columns
            # were tied together somewhere): cut it at its gaps again, and
            # let join_pieces decide which gaps are word spaces
            for part in parts:
                boxes += _split_gaps(ink, part, int(0.6 * xh))
        else:
            boxes.append(b)
    boxes = [b for b in boxes if b[2] - b[0] >= 1.2 * xh and b[3] - b[1] < 4 * pitch]
    boxes = join_pieces(boxes, pitch, ink)
    if vrules:
        boxes = cut_at_rules(boxes, vrules, ink)
    boxes = cut_at_gutters(boxes, ink, pitch, xh)
    boxes = cut_at_channels(boxes, ink, pitch, xh)
    boxes = cut_at_column_edges(boxes, ink, pitch, xh)
    boxes = cut_at_size_change(boxes, ink, pitch, xh)
    if EDGE_TIED:
        # once more, now that margin notes are off the lines' ends and the rows cut
        # show the columns to the rows beside them
        boxes = cut_at_column_edges(boxes, ink, pitch, xh)
    boxes = trim_slices(boxes, ink, xh)
    boxes = _absorb_inside(boxes)
    boxes = _attach_small(boxes, small, xh)
    lines = [Line(b, L.body_height(ink, b), b[3] - b[1]) for b in boxes]
    lines.sort(key=lambda l: (l.bbox[1], l.bbox[0]))
    return lines, rules, xh


# ---------------------------------------------------------------- blocks

@dataclass
class Block:
    lines: list[Line]
    level: int = -1
    lane: str = ""
    role: str = ""       # head / foot / heading
    band: int = 0        # stacked bands of a page split by rules (_bands)

    @property
    def bbox(self):
        b = [l.bbox for l in self.lines]
        return [min(x[0] for x in b), min(x[1] for x in b), max(x[2] for x in b), max(x[3] for x in b)]

    @property
    def size(self) -> float:
        """Type size: median over the lines of the geometric mean of the
        letter-body height and the line box height (the box tells apart type
        whose bodies are alike but whose ascenders and descenders differ,
        such as Rashi script beside square letters)."""
        return float(np.median([l.body for l in self.lines]))

    @property
    def pitch(self) -> float:
        """Distance from line to line (one line: its height and a bit)."""
        if len(self.lines) < 2:
            return 1.25 * self.lines[0].height
        return float(np.median(np.diff([l.bbox[1] for l in self.lines])))

    def edges(self) -> tuple[float, float]:
        """Column edges: where most lines start and end (short or indented
        lines do not move them)."""
        xs0 = [l.bbox[0] for l in self.lines]
        xs1 = [l.bbox[2] for l in self.lines]
        if len(self.lines) < 3:
            return float(min(xs0)), float(max(xs1))
        return float(np.percentile(xs0, 20)), float(np.percentile(xs1, 80))


def _ov(a0, a1, b0, b1) -> float:
    return min(a1, b1) - max(a0, b0)


def _short_tail(b: "Block", ln: Line, gap: float) -> bool:
    """A paragraph's short last line set in the block's own rhythm, whose
    ink size says otherwise: a few letters, a citation in brackets or a
    lone word measure taller or shorter than running text. It belongs to
    the block when it starts at the block's edge, is no taller a box than
    the block's lines and keeps the block's line spacing."""
    if len(b.lines) < 2:
        return False
    x0, x1 = b.edges()
    lx0, _, lx1, _ = ln.bbox
    if lx1 - lx0 > 0.6 * (x1 - x0):
        return False
    hs = [l.height for l in b.lines]
    gaps = [q.bbox[1] - p.bbox[3] for p, q in zip(b.lines, b.lines[1:])]
    h, g = float(np.median(hs)), float(np.median(gaps))
    at_edge = min(abs(lx0 - x0), abs(lx1 - x1)) < 0.6 * h
    return at_edge and 0.8 * h <= ln.height <= 1.15 * h and abs(gap - g) < 0.35 * h


def build_blocks(lines: list[Line]) -> list[Block]:
    """Stack lines into column pieces: a line joins the block whose last line
    sits just above it, over the same span, in the same type size."""
    blocks: list[Block] = []
    for ln in sorted(lines, key=lambda l: (l.bbox[1], l.bbox[0])):
        x0, y0, x1, y1 = ln.bbox
        best, best_d = None, 1e9
        for b in blocks:
            last = b.lines[-1]
            bx0, _, bx1, _ = b.bbox
            if len(b.lines) >= 2:
                bx0, bx1 = b.edges()
            w = min(x1 - x0, bx1 - bx0)
            if w <= 0 or _ov(x0, x1, bx0, bx1) < 0.5 * w:
                continue
            if len(b.lines) >= 2 and (x1 - x0) > 1.6 * (bx1 - bx0):
                continue  # a full-width line under one column
            if len(b.lines) >= 2 and _centred_in(ln, bx0, bx1):
                continue  # a heading centred under a paragraph, not its last line
            if len(b.lines) >= 2 and max(bx0 - x0, x1 - bx1) > 3 * max(ln.height, b.lines[-1].height):
                continue  # runs on far past the column's edge: across a gutter
            if _ov(x0, x1, last.bbox[0], last.bbox[2]) <= 0:
                continue
            h = max(ln.height, last.height)
            gap = y0 - last.bbox[3]
            # a short lone line (a running head, a title) joins only text set
            # close under it; otherwise the usual line spacing
            lone_short = len(b.lines) == 1 and (last.bbox[2] - last.bbox[0]) < 0.6 * (x1 - x0)
            if lone_short and (last.bbox[2] - last.bbox[0]) < 0.4 * (x1 - x0) and _centred_in(last, x0, x1):
                continue  # a title centred over the column (Rashi, Ibn Ezra)
            if len(b.lines) == 1 and last.body > 1.12 * ln.body and _centred_in(last, x0 - ln.height, x1 + ln.height):
                continue  # a title in larger type over a poem or hymn
            limit = 0.8 * h if lone_short else 1.3 * h
            if gap < -0.4 * h or gap > limit:
                continue
            # against the block's own size: its last line may be a short
            # tail that measures large (_short_tail)
            r = ln.body / max(1.0, float(np.median([l.body for l in b.lines])))
            if not 0.72 < r < 1.38 and not _short_tail(b, ln, gap):
                continue
            if gap < best_d:
                best, best_d = b, gap
        if best is None:
            blocks.append(Block([ln]))
        else:
            best.lines.append(ln)
    return blocks


LEVEL_STEP = 1.18  # sizes further apart than this are different kinds of text
LEVEL_STEP_SPACED = 1.10  # ... or this far apart, at line spacings PITCH_STEP apart
PITCH_STEP = 1.4


LEVEL_PITCH = os.environ.get("SEFER_OCR_LEVEL_PITCH", "1") != "0"   # 0: _levels counts blocks whose lines overlap too


def _levels(blocks: list[Block]) -> list[float]:
    """Type sizes of the running text, largest first: cluster the line sizes
    of blocks of three or more lines; a size needs a fair share of the
    lines to count (a few large lines are headings, not a stream). Entries:
    (size, lines, top, bottom) of each block."""
    # (a block whose lines stand closer than its type is tall holds no
    # lines of text: boxes of a line and a slice of the next, each
    # measuring as type twice the page's, stacked; rashi_script_book p70,
    # where they were taken for the main text and the page's text for a
    # commentary on them)
    big = [b for b in blocks if len(b.lines) >= 3 and (not LEVEL_PITCH or b.pitch >= b.size)] or blocks
    sizes = sorted((b.size, len(b.lines), b.bbox[1], b.bbox[3], b.pitch) for b in big)
    if not sizes:
        return []
    groups = [[sizes[0]]]
    for e in sizes[1:]:
        # against the group's own size (by lines), not its largest member:
        # a block or two of short lines measured a bit large must not chain
        # the commentary's size up to the main text's
        g = groups[-1]
        g_size = float(np.median([f[0] for f in g for _ in range(f[1])]))
        g_pitch = float(np.median([f[4] for f in g for _ in range(f[1])]))
        # a size a little larger set at a much wider line spacing is another
        # kind of text (verses over the commentary under them), though the
        # sizes alone are close
        if e[0] / g_size > LEVEL_STEP or (e[0] / g_size > LEVEL_STEP_SPACED
                                           and e[4] / g_pitch > PITCH_STEP):
            groups.append([e])
        else:
            g.append(e)
    total = sum(e[1] for e in sizes)

    def n_of(g):
        return sum(e[1] for e in g)

    def size_of(g):
        return float(np.median([e[0] for e in g for _ in range(e[1])]))

    def pitch_of(g):
        return float(np.median([e[4] for e in g for _ in range(e[1])]))
    main = max(groups, key=n_of)
    main_bottom = max(e[3] for e in main)
    # a size with few lines counts too when it is clearly smaller than the
    # main text (or a little smaller and much closer set: a few lines of
    # commentary under the verses) and set below all of it (a footnote or
    # two at the foot of a page; not a caption beside a figure); a few
    # large lines are headings
    keep = [g for g in groups if n_of(g) >= max(6, 0.08 * total)
            or (n_of(g) >= 3 and min(e[2] for e in g) >= main_bottom - 5
                and (size_of(g) < size_of(main) / 1.3
                     or (size_of(g) < size_of(main) / LEVEL_STEP_SPACED
                         and pitch_of(main) > PITCH_STEP * pitch_of(g))))]
    if not keep:
        keep = [main]
    return [size_of(g) for g in keep][::-1]


def mark_head_foot(blocks: list[Block], H: int, rules: list[list[int]] | None = None) -> None:
    """Running head: short blocks above the text near the top of the page;
    foot: one line under it near the bottom. Not a head, though above the
    first block of three lines: the first line of a column (it sits a line
    space over the column and runs its width), or a heading in larger type
    under the head row (a chapter's title at the top of its first page)."""
    body = [b for b in blocks if len(b.lines) >= 3]
    if not body:
        return
    top = min(b.bbox[1] for b in body)
    bot = max(b.bbox[3] for b in body)
    size = float(np.median([l.body for b in body for l in b.lines]))
    cands = [b for b in blocks if len(b.lines) <= 2 and b.bbox[3] <= top + 2 and b.bbox[1] < 0.15 * H]
    # a rule drawn under the head row: what is under it is text (the first
    # short lines of a poem), whatever their length
    x0s, x1s = min(b.bbox[0] for b in blocks), max(b.bbox[2] for b in blocks)
    head_rules = [r[3] for r in rules or [] if r[2] - r[0] > 0.6 * (x1s - x0s) and r[1] < 0.15 * H
                  and any(b.bbox[3] <= r[1] + 2 for b in cands)]
    if head_rules:
        ry = min(head_rules)

        def side_by_side(b):  # column titles: two or more in one row
            return any(o is not b and _ov(o.bbox[1], o.bbox[3], b.bbox[1], b.bbox[3]) > 0
                       and _ov(o.bbox[0], o.bbox[2], b.bbox[0], b.bbox[2]) < 0 for o in cands)
        cands = [b for b in cands if b.bbox[3] <= ry + 2 or side_by_side(b)]
    row0 = min((b.bbox[1] for b in cands), default=0)
    for b in blocks:
        if len(b.lines) > 2:
            continue
        x0, y0, x1, y1 = b.bbox
        if b in cands:
            first_row = y0 <= row0 + 1.2 * (y1 - y0)
            if not first_row and b.size > 1.15 * size:
                continue  # a heading, below the head row
            under = [o for o in body if o.bbox[1] >= y1 - 2 and _ov(x0, x1, *o.edges()) > 0.5 * (x1 - x0)]
            if under and not first_row:
                u = min(under, key=lambda o: o.bbox[1])
                c0, c1 = u.edges()
                gap = u.bbox[1] - y1
                if gap < 1.2 * u.pitch and (x1 - x0) > 0.7 * (c1 - c0) and 0.8 < b.size / u.size < 1.25:
                    continue  # the first line of that column
            b.role = "head"
        elif y0 >= bot - 2 and y1 > 0.85 * H and len(b.lines) == 1:
            b.role = "foot"


def _column_runs(body: list[Block]) -> list[Block]:
    """Blocks stacked in one column with the same edges and line pitch,
    merged into one run (paragraph breaks do not end a column)."""
    runs: list[Block] = []
    for b in sorted(body, key=lambda b: (b.bbox[1])):
        bx0, by0, bx1, by1 = b.bbox
        best = None
        for r in runs:
            rx0, ry0, rx1, ry1 = r.bbox
            tol = 0.03 * (rx1 - rx0) + 6
            if by0 - ry1 > 1.2 * r.pitch or by0 < ry1 - 0.5 * r.pitch:
                continue
            if bx0 < rx0 - tol or bx1 > rx1 + tol:
                continue
            if len(b.lines) >= 2 and len(r.lines) >= 2 and not (0.92 < b.pitch / r.pitch < 1.09):
                continue
            if (len(b.lines) < 2 or len(r.lines) < 2) and not (0.85 < np.median([l.height for l in b.lines]) / np.median([l.height for l in r.lines]) < 1.18):
                continue
            best = r
            break
        if best is not None:
            best.lines = best.lines + b.lines
        else:
            runs.append(Block(lines=list(b.lines)))
    return runs


def _edges_between(b: Block, y0: float, y1: float, default: tuple) -> tuple:
    """Block.edges() of the lines of B whose middle lies between y0 and y1
    (DEFAULT when fewer than three do)."""
    ls = [l for l in b.lines if y0 <= (l.bbox[1] + l.bbox[3]) / 2 <= y1]
    if len(ls) < 3:
        return default
    return float(np.percentile([l.bbox[0] for l in ls], 20)), float(np.percentile([l.bbox[2] for l in ls], 80))


def _fine_pitch(b: Block) -> float:
    """Block.pitch to a fraction of a pixel: the mean of the line distances
    near their median. (The median alone is a whole number of pixels; 28
    against 26 is under the 1.08 that tells the central text from its
    commentaries, 28.4 against 26.1 is over it.)"""
    if len(b.lines) < 4:
        return b.pitch
    d = np.diff(sorted(l.bbox[1] for l in b.lines))
    med = float(np.median(d))
    near = d[np.abs(d - med) <= 0.15 * med]
    return float(near.mean()) if len(near) >= 3 else med


def _wider_set(m: Block, nl: Block, nr: Block) -> bool:
    """talmud_streams' second chance for the line spacing: M is set wider
    than both its neighbours by PITCH_FINE, measured finely, and in
    clearly larger type as well (three columns of one text never are)."""
    if not TALMUD_LOCAL_EDGES:
        return False
    mp = _fine_pitch(m)
    return all(mp > PITCH_FINE * _fine_pitch(n) and m.size >= PITCH_FINE_SIZE * n.size for n in (nl, nr))


# The central text's line spacing over a commentary's, measured finely
# (_fine_pitch) ... when its type is PITCH_FINE_SIZE larger as well. Round 14:
# 1.03, not 1.05. On the 30 Vilna pages the test is asked 42 times and says
# yes twice (Berakhot 20b at 1.062, Sanhedrin 60a at 1.121, both with type
# 1.167 larger); every no has type at most 1.0 larger, so it is the size
# that refuses them, and none comes near on spacing with the size passed.
# 1.05 left Berakhot 20b a margin of 0.012 (at 1.07 it is lost as a Talmud
# page); 1.03 gives 0.032 and files every page as before (Vilna, the formats
# pages; on Bomberg the test is never asked).
PITCH_FINE = 1.03
PITCH_FINE_SIZE = 1.12
TALMUD_LOCAL_EDGES = os.environ.get("SEFER_OCR_TALMUD_LOCAL", "1") != "0"   # 0: talmud_streams as before round 11
MARGIN_BY_SIZE = os.environ.get("SEFER_OCR_MARGIN_SIZE", "1") != "0"   # 0: margin notes by width and place only
MARGIN_SIZE = float(os.environ.get("SEFER_OCR_MARGIN_RATIO", "0.86"))    # of the commentary's type size: under it, a block beside the central text is margin notes
MARGIN_BESIDE = os.environ.get("SEFER_OCR_MARGIN_BESIDE", "1") != "0"   # 0: a wide block under or over the central text can be margin notes by its size too
MARGIN_PCT = float(os.environ.get("SEFER_OCR_MARGIN_PCT", "75"))
CENTRAL_STEP = 1.08  # line spacing this much wider: the central text rather than a commentary


def talmud_streams(body: list[Block]) -> bool:
    """The Talmud page (and books set like it: a central text with
    commentaries wrapped round it): a column of larger, more widely spaced
    type with columns of smaller type on both sides at the same height.
    Type size alone does not separate them reliably (Rashi script has letter
    bodies like square type), line spacing and position do. Sets level 0 =
    central text, 1 = commentaries (lane = side), 2 = narrow outer margin
    columns (lane = side). Returns False, changing nothing, on other pages."""
    tall = _column_runs(body)
    tall = [b for b in tall if len(b.lines) >= 6]
    if len(tall) < 3:
        return False
    # column edges where most lines are (a few lines that ran across a
    # narrow gutter do not widen a column)
    ex = {id(b): b.edges() for b in body}
    ex.update({id(b): b.edges() for b in tall})
    found = []
    for m in sorted(tall, key=lambda b: -len(b.lines)):
        _, my0, _, my1 = m.bbox
        mx0, mx1 = ex[id(m)]
        tol = 0.02 * (mx1 - mx0) + 5
        # a commentary beside it for a good part of its height, or for most
        # of its own (a short Tosafot that ends high up beside the Gemara)
        def beside(b):
            ov = _ov(b.bbox[1], b.bbox[3], my0, my1)
            return ov > 0.3 * (my1 - my0) or ov > 0.5 * (b.bbox[3] - b.bbox[1])

        # (both columns' edges where the two stand side by side: the
        # central text of a Vilna page widens under a commentary that
        # ends, and a commentary runs on over or under the central text)
        def edges_beside(b):
            y0, y1 = max(b.bbox[1], my0), min(b.bbox[3], my1)
            return _edges_between(m, y0, y1, ex[id(m)]), _edges_between(b, y0, y1, ex[id(b)])

        left, right = [], []
        for b in tall:
            if b is m or not beside(b):
                continue
            if ex[id(b)][1] <= mx0 + tol:
                left.append((ex[id(b)][1], b))
            elif ex[id(b)][0] >= mx1 - tol:
                right.append((ex[id(b)][0], b))
            elif TALMUD_LOCAL_EDGES:
                (m0, m1), (b0, b1) = edges_beside(b)
                t2 = 0.02 * (m1 - m0) + 5
                if b1 <= m0 + t2:
                    left.append((b1, b))
                elif b0 >= m1 - t2:
                    right.append((b0, b))
        if not left or not right:
            continue
        nl = max(left, key=lambda e: e[0])[1]
        nr = min(right, key=lambda e: e[0])[1]
        if not (m.pitch > 1.08 * nl.pitch and m.pitch > 1.08 * nr.pitch) and not _wider_set(m, nl, nr):
            continue
        found.append((m, nl, nr))
    if not found:
        return False
    # A commentary column with the small notes of the margin on both sides
    # of it (Ein Mishpat and Mesoret haShas of the Vilna page) passes the
    # same test as the Gemara between its commentaries: the central text
    # is the one set widest apart of those that pass (the first found, the
    # longest, unless another is clearly wider spaced).
    m, nl, nr = found[0]
    for f in found[1:]:
        if f[0].pitch > CENTRAL_STEP * m.pitch:
            m, nl, nr = f
    mx0, mx1 = ex[id(m)]
    tol = 0.02 * (mx1 - mx0) + 5
    cx0, cx1 = mx0, mx1
    cw = np.median([b.bbox[2] - b.bbox[0] for b in (nl, nr)])
    # the commentary's type size: a block beside the central text in
    # clearly smaller type is a block of margin notes, wherever it stands
    # and however wide it is (the width test alone files a wide column of
    # notes, or one set between the commentary and the page's edge at half
    # the commentary's width, with the commentary)
    def inside_of(b):
        x0, x1 = ex[id(b)]
        return _ov(x0, x1, cx0, cx1) > 0.6 * min(x1 - x0, cx1 - cx0)

    # (the central text's own type, where the page sets it clearly larger
    # than both commentaries, is the central text even where its lines
    # run closer: Bomberg's Gemara widening under a short commentary)
    big = CENTRAL_BY_SIZE and m.size >= PITCH_FINE_SIZE * max(nl.size, nr.size)

    def central(b):
        return inside_of(b) and (len(b.lines) < 3 or b.pitch > 0.92 * m.pitch or
                                 big and b.size >= 0.95 * m.size)

    # (the column found next to the central text can itself be one of
    # notes, where the commentary is short or wraps over the central text:
    # the commentary's size is that of the larger type beside the centre)
    beside_c = [l.body for b in body if len(b.lines) >= 3 and not central(b) for l in b.lines]
    c_size = max(nl.size, nr.size, float(np.percentile(beside_c, MARGIN_PCT)) if beside_c else 0.0)
    # (a text set under the central text, or over it, in lines as long as
    # a commentary's or longer is a further commentary in smaller type, not
    # notes of the margin: Migdal Oz and Hagahot Maimoniyot under the
    # Rambam and the Kesef Mishneh)
    # (a line or two in the centre's width, a heading or a catchword, is "central" anywhere on the page)
    cen = [m] + [b for b in body if len(b.lines) >= 3 and central(b)]
    cy0, cy1 = min(b.bbox[1] for b in cen), max(b.bbox[3] for b in cen)

    def beyond(b, w):
        return MARGIN_BESIDE and w >= cw and (b.bbox[1] >= cy1 - 0.5 * b.pitch or b.bbox[3] <= cy0 + 0.5 * b.pitch)

    for b in body:
        x0, x1 = ex[id(b)]
        w = x1 - x0
        inside = inside_of(b)
        if central(b):
            b.level, b.lane = 0, ""
            if len(b.lines) <= 3 and b.size > 1.22 * m.size:
                b.role = "heading"
            continue
        side = "right" if (x0 + x1) / 2 > (cx0 + cx1) / 2 else "left"
        if w < 0.5 * cw and (x1 < ex[id(nl)][0] + tol or x0 > ex[id(nr)][1] - tol):
            b.level, b.lane = 2, side
        elif MARGIN_BY_SIZE and b.size < MARGIN_SIZE * c_size and not inside and not beyond(b, w):
            b.level, b.lane = 2, side
        else:
            b.level, b.lane = 1, side
    if WIDE_LANE:
        # A commentary set across the page under the central text (or over
        # it), past both its edges, goes on from the commentary that runs
        # down to it (or up from it), not from the side its middle happens
        # to lean to: the two sides of such a block are a few letters
        # apart. That is the commentary block over it (under it) that ends
        # nearest to it, within three lines, and clearly nearer than one of
        # the other side (two columns ending on the same row leave the
        # side as it was, unless the block's first line stands under one of
        # them alone). Blocks under the centre are taken top down (one
        # across the page goes on from one across the page above it).
        def wide(b):
            x0, x1 = ex[id(b)]
            return x0 < cx0 - tol and x1 > cx1 + tol

        for under in (True, False):
            todo = [b for b in body if b.level == 1 and wide(b) and len(b.lines) >= 2 and
                    (b.bbox[1] >= cy1 - 0.5 * b.pitch if under else b.bbox[3] <= cy0 + 0.5 * b.pitch)]
            for b in sorted(todo, key=lambda b: b.bbox[1] if under else -b.bbox[3]):
                x0, y0, x1, y1 = b.bbox
                p = b.pitch
                cols = [o for o in body if o is not b and o.level == 1 and len(o.lines) >= 2
                        and _ov(o.bbox[0], o.bbox[2], x0, x1) > 0.5 * (o.bbox[2] - o.bbox[0])
                        and (y0 - 3 * p <= o.bbox[3] <= y0 + p if under else y1 - p <= o.bbox[1] <= y1 + 3 * p)]
                if not cols:
                    continue
                gap = (lambda o: y0 - o.bbox[3]) if under else (lambda o: o.bbox[1] - y1)
                near = min(cols, key=gap)
                tie = [o for o in cols if o.lane != near.lane and gap(o) < gap(near) + 0.5 * p]
                if tie:
                    # two columns end on the same row: the one this block's
                    # first line (last, over the centre) stands under alone,
                    # the other having ended a line short
                    ln = (b.lines[0] if under else b.lines[-1]).bbox
                    cover = [o for o in [near] + tie
                             if _ov(ln[0], ln[2], o.bbox[0], o.bbox[2]) > 0.5 * (o.bbox[2] - o.bbox[0])]
                    if len(cover) != 1:
                        continue
                    near = cover[0]
                b.lane = near.lane
    return True


CENTRAL_BY_SIZE = os.environ.get("SEFER_OCR_CENTRAL_SIZE", "1") != "0"   # 0: a block in the centre is central text by its line spacing only
WIDE_LANE = os.environ.get("SEFER_OCR_WIDE_LANE", "1") != "0"   # 0: a wide commentary block under the centre takes the side of its middle


TALMUD_ROWS = os.environ.get("SEFER_OCR_TALMUD_ROWS", "1") != "0"   # 0: rows_over_centre() cuts nothing
ROWS_GAP = 1.4      # the white a row of two commentaries is cut at, in letter heights, at least ...
ROWS_GAP_WORD = 2.0   # ... over the row's usual word space ...
ROWS_GAP_NEXT = 1.4   # ... and over its next widest white


def rows_over_centre(lines: list[Line], ink: np.ndarray, rules: list[list[int]], xh: float, direction: str = "rtl") -> list[Line]:
    """The rows of the two commentaries over the central text of a Talmud
    page, or under it, read as one line each: the first rows of Rashi and
    Tosafot stand a little white apart with no column line at that white
    (the Gemara starts below them), so nothing in find_lines can tell them
    from a line set in two halves. That the page IS such a page is the
    evidence it lacks: the streams are worked out once on the lines as
    they are, and on a page with a central text a line is cut when

    * it lies wholly over the central text or under it and runs on past
      both its edges (a line of the central text, or of one commentary,
      does not),
    * it is in type of the commentaries' size, and
    * its widest white stands over the middle third of the central
      column, ROWS_GAP letter heights wide or more, ROWS_GAP_WORD times
      the line's usual word space and ROWS_GAP_NEXT times its next widest
      white (the gutter of the commentaries, which the central column's
      middle continues).

    Returns LINES, with such rows as two lines each; LINES itself when
    the page is no such page or has no such row."""
    if not TALMUD_ROWS or len(lines) < 12:
        return lines
    blocks = build_blocks(list(lines))
    mark_head_foot(blocks, ink.shape[0], rules)
    if assign_streams(blocks, direction, rules) != "talmud":
        return lines
    cen = [b for b in blocks if b.level == 0 and b.role == "" and len(b.lines) >= 3]
    side = [l.body for b in blocks if b.level == 1 and b.role == "" and len(b.lines) >= 3 for l in b.lines]
    if not cen or not side:
        return lines
    m = max(cen, key=lambda b: len(b.lines))
    cx0, cx1 = m.edges()
    cy0, cy1 = min(b.bbox[1] for b in cen), max(b.bbox[3] for b in cen)
    c_size = float(np.median(side))
    third = (cx1 - cx0) / 3
    skip = {id(l) for b in blocks if b.role in ("head", "foot") for l in b.lines}
    out, cut = [], False
    for l in lines:
        x0, y0, x1, y1 = l.bbox
        out.append(l)
        if id(l) in skip or x0 > cx0 - 3 * xh or x1 < cx1 + 3 * xh:
            continue
        if not (y1 <= cy0 + 0.3 * xh or y0 >= cy1 - 0.3 * xh) or not 0.8 * c_size <= l.body <= 1.15 * c_size:
            continue
        sub = ink[y0:y1, x0:x1]
        runs = _word_runs(sub.any(0), max(2, int(0.25 * xh)))
        gaps = sorted(((runs[i + 1][0] - runs[i][1], x0 + runs[i][1], x0 + runs[i + 1][0]) for i in range(len(runs) - 1)), reverse=True)
        if not gaps:
            continue
        w, a, b = gaps[0]
        if w < ROWS_GAP * xh or w < ROWS_GAP_WORD * _word_gap(sub, xh) or (len(gaps) > 1 and w < ROWS_GAP_NEXT * gaps[1][0]):
            continue
        if not cx0 + third <= (a + b) / 2 <= cx1 - third:
            continue
        pieces = []
        for q0, q1 in ((x0, a), (b, x1)):
            part = ink[y0:y1, q0:q1]
            c, r = np.nonzero(part.any(0))[0], np.nonzero(part.any(1))[0]
            if len(c):
                box = [q0 + int(c[0]), y0 + int(r[0]), q0 + int(c[-1]) + 1, y0 + int(r[-1]) + 1]
                pieces.append(Line(box, L.body_height(ink, box), box[3] - box[1]))
        if len(pieces) == 2:
            out[-1:] = pieces
            cut = True
    if not cut:
        return lines
    out.sort(key=lambda l: (l.bbox[1], l.bbox[0]))
    return out


def _block_height(b: Block) -> float:
    return float(np.median([l.height for l in b.lines]))


def _level_height(body: list[Block], level: int) -> float | None:
    """Line box height of a level's running text (blocks of 3+ lines)."""
    hs = [l.height for b in body if b.level == level and len(b.lines) >= 3 for l in b.lines]
    return float(np.median(hs)) if hs else None


def _levels_by_height(body: list[Block], levels: list[float]) -> set:
    """A short block (up to 3 lines) whose type size points to one level
    while its line boxes are exactly as tall as another's, and which sits in
    a column of that other level's text, belongs to it: a line or two of
    Rashi whose ink measures large (brackets, quotation marks, a citation)
    left as a block of its own between the commentary's lines would
    otherwise join the verses above. Returns the ids of the blocks moved."""
    moved = set()
    if len(levels) < 2:
        return moved
    refs = {lv: _level_height(body, lv) for lv in range(len(levels))}
    if any(r is None for r in refs.values()):
        return moved
    for b in body:
        if len(b.lines) > 3:
            continue
        hb = _block_height(b)
        lv = min(refs, key=lambda k: abs(np.log(hb / refs[k])))
        if lv == b.level or abs(np.log(hb / refs[lv])) > 0.06 or \
                abs(np.log(refs[lv] / refs[b.level])) < 0.12:
            continue
        x0, y0, x1, y1 = b.bbox
        near = [o for o in body if o is not b and o.level == lv and len(o.lines) >= 3
                and _ov(x0, x1, o.bbox[0], o.bbox[2]) > 0.5 * (x1 - x0)
                and max(o.bbox[1] - y1, y0 - o.bbox[3]) < 3 * hb]
        if near:
            b.level = lv
            moved.add(id(b))
    return moved


def _centred_heading(b: Block, body: list[Block]) -> bool:
    """A line or two set short and centred over (or under) a column of text,
    with as much white on both sides: a heading ("סימן ב", "CHAPTER 3"),
    even in the text's own size (bold type measures no larger). The last
    line of a paragraph starts at the column's edge and is not centred."""
    if len(b.lines) > 2 or b.role:
        return False
    x0, y0, x1, y1 = b.bbox
    hb = _block_height(b)
    cols = [o for o in body if o is not b and len(o.lines) >= 3 and o.level == b.level
            and _ov(x0, x1, o.bbox[0], o.bbox[2]) > 0.8 * (x1 - x0)
            and max(o.bbox[1] - y1, y0 - o.bbox[3]) < 4 * hb]
    if not cols:
        return False
    col = min(cols, key=lambda o: max(o.bbox[1] - y1, y0 - o.bbox[3]))
    c0, c1 = col.edges()
    return all(_centred_in(l, c0, c1) for l in b.lines)


def _centred_in(l: Line, c0: float, c1: float) -> bool:
    """A short line set centred between column edges c0 and c1."""
    cw = c1 - c0
    lx0, _, lx1, _ = l.bbox
    ml, mr = lx0 - c0, c1 - lx1
    return lx1 - lx0 <= 0.6 * cw and min(ml, mr) >= 0.12 * cw and abs(ml - mr) <= 0.08 * cw + l.height


def _bands(body: list[Block], rules: list[list[int]]) -> list[list[Block]]:
    """Stacked bands: rules drawn across the whole text width split the page
    into bands that hold different texts, as Mikraot Gedolot sets the verses
    and Onkelos, then Rashi, then other commentaries one under the other,
    and as Be'er Hetev sits under a rule at the foot of a Shulchan Aruch
    page. A rule over all the text (under the running head) or one with
    under three lines of text below it does not count. Returns the blocks
    band by band, top first (one band: no such rules)."""
    if not body or not rules:
        return [body]
    x0 = min(b.bbox[0] for b in body)
    x1 = max(b.bbox[2] for b in body)
    top = min(b.bbox[1] for b in body)
    cuts = []
    for r in sorted(rules, key=lambda r: r[1]):
        ry = (r[1] + r[3]) / 2
        if r[2] - r[0] < 0.6 * (x1 - x0) or ry <= top:
            continue
        below = sum(len(b.lines) for b in body if (b.bbox[1] + b.bbox[3]) / 2 > ry)
        if below < 3:
            continue
        # a rule that runs through a block (a ruled table, a struck line) is
        # not between bands
        if any(b.bbox[1] < ry - 2 and b.bbox[3] > ry + 2 and len(b.lines) >= 2
               and _ov(b.bbox[0], b.bbox[2], r[0], r[2]) > 0 for b in body):
            continue
        cuts.append(ry)
    if not cuts:
        return [body]
    bands: list[list[Block]] = [[] for _ in range(len(cuts) + 1)]
    for b in body:
        cy = (b.bbox[1] + b.bbox[3]) / 2
        bands[sum(1 for c in cuts if c < cy)].append(b)
    return [bb for bb in bands if bb]


def _title_over(side: list[Block]) -> Block | None:
    """A one-line block, short and centred over the text of `side`, above
    it: the name of the commentary set under it."""
    txt = [b for b in side if len(b.lines) >= 2]
    if not txt:
        return None
    c0 = min(b.edges()[0] for b in txt)
    c1 = max(b.edges()[1] for b in txt)
    ytop = min(b.bbox[1] for b in txt)
    for b in side:
        if len(b.lines) == 1 and b.bbox[3] <= ytop + 2 and _centred_in(b.lines[0], c0, c1):
            return b
    return None


def _split_sides(band: list[Block]) -> bool:
    """Two columns side by side in a band that are different texts: verses
    beside Onkelos (different type sizes), or two commentaries each under
    its own title (Ibn Ezra beside Sforno). Two columns under one title, or
    with none, in the same type are one text running from column to
    column. Column titles get role 'head'. Returns True when split."""
    cols = [b for b in band if len(b.lines) >= 2]
    if len(cols) < 2:
        return False
    # a vertical white channel that no block crosses
    spans = sorted((b.bbox[0], b.bbox[2]) for b in cols)
    reach, split = spans[0][1], None
    for a, b in spans[1:]:
        if a > reach:
            split = (reach + a) / 2
            break
        reach = max(reach, b)
    if split is None:
        return False
    right = [b for b in band if b.bbox[0] >= split]
    left = [b for b in band if b.bbox[2] <= split]
    if len(right) + len(left) < len(band) or not right or not left:
        return False  # something runs across the channel

    tr, tl = _title_over(right), _title_over(left)
    size_r = float(np.median([l.body for b in right if len(b.lines) >= 2 for l in b.lines]))
    size_l = float(np.median([l.body for b in left if len(b.lines) >= 2 for l in b.lines]))
    if max(size_r, size_l) / min(size_r, size_l) > 1.12:
        big, small = (right, left) if size_r > size_l else (left, right)
        for b in big:
            b.level, b.lane = 0, ""
        for b in small:
            b.level, b.lane = 1, ""
    elif tr is not None and tl is not None:
        for b in right:
            b.level, b.lane = 0, "right"
        for b in left:
            b.level, b.lane = 0, "left"
    else:
        return False
    for t in (tr, tl):
        if t is not None:
            t.role = "head"
    return True


def assign_streams(blocks: list[Block], direction: str, rules: list[list[int]] | None = None) -> str:
    """Give each block a level (type size rank, 0 = largest running text) and
    a lane ('' or the side, 'right'/'left', when one size sits on both sides
    of larger type, as commentaries do round the Gemara). A page split into
    stacked bands by rules (_bands) is assigned band by band; the blocks'
    band numbers keep the bands' texts apart."""
    body = [b for b in blocks if not b.role]
    bands = _bands(body, rules or [])
    if talmud_streams(body if len(bands) == 1 else [b for bb in bands[:-1] for b in bb]):
        if len(bands) > 1:
            # a band under the commentaries (Be'er Hetev under Shulchan Aruch)
            foot = bands[-1]
            _assign_plain(foot)
            if not _split_sides(foot):
                t = _title_over(foot)
                if t is not None:
                    t.role = "head"
            for b in foot:
                b.band = 1
                if b.level >= 0:
                    b.level += 1
        return "talmud"
    if len(bands) > 1:
        for k, band in enumerate(bands):
            _assign_plain(band)
            if not _split_sides(band) and k:
                t = _title_over(band)
                if t is not None and t.lines[0].bbox[2] - t.lines[0].bbox[0] < 0.25 * (
                        max(b.bbox[2] for b in band) - min(b.bbox[0] for b in band)):
                    t.role = "head"
            for b in band:
                b.band = k
                if k and b.level >= 0:
                    b.level += 1  # under the first band: commentary
        return "bands"
    return _assign_plain(body)


def _verse_headings(body: list[Block], levels: list[float]) -> None:
    """On a page of verse every line is short and many are centred, so the
    rules for headings by position mislead: there a heading is a line or
    two in clearly larger type than the verse (a poem's title), and
    nothing else."""
    main = [b for b in body if b.level == 0]
    if not main or not levels:
        return
    lines = [l for b in main for l in b.lines]
    cx = float(np.median([(b.bbox[0] + b.bbox[2]) / 2 for b in main]))
    if not all(b.bbox[0] < cx < b.bbox[2] for b in main) or not verse_lines(lines):
        return
    size = float(np.median([l.body for l in lines]))
    for b in main:
        big = len(b.lines) <= 2 and b.size >= 1.12 * size
        if b.role == "heading" and not big:
            b.role = ""
        elif big and not b.role:
            b.role = "heading"


def _assign_plain(body: list[Block]) -> str:
    """assign_streams for a page (or band) of plain running text."""
    body = [b for b in body if not b.role]
    levels = _levels(body)
    if not levels:
        return "plain"
    for b in body:
        ratios = [abs(np.log(b.size / lv)) for lv in levels]
        b.level = int(np.argmin(ratios))
    by_height = _levels_by_height(body, levels)
    for b in body:
        if id(b) in by_height:
            continue
        # a short block clearly larger than its level, over a block of
        # running text: a heading of that text (its lines are taller boxes
        # too: a line of commentary full of brackets and quotes measures
        # large, but keeps its lines' height)
        ref = _level_height(body, b.level)
        if len(b.lines) <= 4 and b.size > 1.22 * levels[b.level] and \
                (ref is None or _block_height(b) >= 1.02 * ref):
            b.role = "heading"
    for b in body:
        if not b.role and _centred_heading(b, body):
            b.role = "heading"
    for lv in range(len(levels)):
        mine = [b for b in body if b.level == lv and b.role != "heading"]
        bigger = [b for b in body if b.level < lv and b.role != "heading" and len(b.lines) >= 3]
        if not mine or not bigger:
            continue
        split = False
        for m in bigger:
            mx0, my0, mx1, my1 = m.bbox
            side_l = any(_ov(b.bbox[1], b.bbox[3], my0, my1) > 0 and b.bbox[2] <= mx0 + 5 for b in mine)
            side_r = any(_ov(b.bbox[1], b.bbox[3], my0, my1) > 0 and b.bbox[0] >= mx1 - 5 for b in mine)
            if side_l and side_r:
                split = True
                break
        if not split:
            continue
        core = np.median([(b.bbox[0] + b.bbox[2]) / 2 for b in bigger])
        for b in mine:
            b.lane = "right" if (b.bbox[0] + b.bbox[2]) / 2 > core else "left"
    _verse_headings(body, levels)
    # headings belong to the stream of the text right under them
    for h in [b for b in body if b.role == "heading"]:
        hx0, hy0, hx1, hy1 = h.bbox
        under = [b for b in body if b.role != "heading" and b.bbox[1] >= hy1 - 2
                 and _ov(hx0, hx1, b.bbox[0], b.bbox[2]) > 0]
        if under:
            u = min(under, key=lambda b: b.bbox[1])
            h.level, h.lane = u.level, u.lane
    return "plain"


def _column_runs_beside(bb: list, i: int, b: list) -> bool:
    """Is there a block over block i, in its column (most of i's width), that
    reaches up level with box b (its top not below b's bottom)? Then i is
    the lower part of a column that stands beside b."""
    a = bb[i]
    w = a[2] - a[0]
    return any(k != i and c[3] <= a[1] + 2 and c[1] <= b[3] and _ov(c[0], c[2], a[0], a[2]) > 0.8 * w
               and c[2] - c[0] < 1.5 * w + 1 and not _ov(c[0], c[2], b[0], b[2]) > 0
               for k, c in enumerate(bb))


SPLIT_NESTED = os.environ.get("SEFER_OCR_SPLIT_NESTED", "1") != "0"   # 0: split_nested() changes nothing


INTERLEAVE = os.environ.get("SEFER_OCR_INTERLEAVE", "1") != "0"   # 0: merge_interleaved() changes nothing


def _interleaves(a: Block, b: Block) -> bool:
    """Do B's lines stand one by one between A's (A's line, B's line, A's
    line, ...) in one column: every line of B right under a line of A
    that it stands under (half its width), a line's height apart at most,
    in no row of A's, and never two lines of B together? (Under A's last
    line B may go on as it likes: two or more of its lines must stand
    between A's.)"""
    if len(b.lines) < 2 or len(a.lines) < 2 or a.role != b.role or not 0.75 < a.size / b.size < 1.35:
        return False
    seq = sorted([(l, 0) for l in a.lines] + [(l, 1) for l in b.lines], key=lambda t: (t[0].bbox[1] + t[0].bbox[3]) / 2)
    if seq[0][1] == 1:
        return False
    last = max(i for i, t in enumerate(seq) if t[1] == 0)
    seq = seq[:last + 2]   # A's lines, and B's first line under them
    if sum(k for _, k in seq) < 2:
        return False
    for (p, pk), (q, qk) in zip(seq, seq[1:]):
        ph, qh = p.bbox[3] - p.bbox[1], q.bbox[3] - q.bbox[1]
        if pk != qk and _ov(p.bbox[1], p.bbox[3], q.bbox[1], q.bbox[3]) > 0.3 * min(ph, qh):
            return False   # side by side in one row
        if qk == 1:
            if pk == 1 or q.bbox[1] - p.bbox[3] > max(ph, qh):
                return False
            if _ov(p.bbox[0], p.bbox[2], q.bbox[0], q.bbox[2]) < 0.5 * (q.bbox[2] - q.bbox[0]):
                return False
    return True


def merge_interleaved(blocks: list[Block]) -> list[Block]:
    """Two blocks of a stream whose lines take turns down one column, made
    one block (a poem's or a blessing's centred short lines between full
    lines in another type, Pninei Simcha 359: build_blocks tells them apart
    by size or edges, and order_blocks read all of one, then all of the
    other)."""
    if not INTERLEAVE or len(blocks) < 2:
        return list(blocks)
    out = list(blocks)
    changed = True
    while changed:
        changed = False
        for a in out:
            for b in out:
                if b is not a and _interleaves(a, b):
                    i = out.index(a)
                    out[i] = replace(a, lines=sorted(a.lines + b.lines, key=lambda l: (l.bbox[1] + l.bbox[3]) / 2))
                    out.remove(b)
                    changed = True
                    break
            if changed:
                break
    return out


def split_nested(blocks: list[Block], direction: str = "rtl") -> list[Block]:
    """Cut a block of one stream where another block of the stream stands
    between its lines: a line set apart by its size (a heading, a line
    with a large opening word such as מתני' or גמ', a line of Rashi with
    brackets) is a block of its own, while the lines above and below it
    can still be one block. order_blocks compares the two by their middles,
    so the lone line went before the whole block or after it. Cut there, it
    goes between the lines it stands between (after those of its own row
    that come before it in the reading direction). Only where a line of the
    block lies wholly above the other block and another wholly below it,
    both over it (half the narrower width): a drop cap beside a paragraph's
    first lines, or a block beside a column, is left as it is."""
    if not SPLIT_NESTED or len(blocks) < 2:
        return blocks
    out = merge_interleaved(blocks)
    for _ in range(4 * len(blocks)):
        done = True
        for a in out:
            if len(a.lines) < 2:
                continue
            for b in out:
                if b is a:
                    continue
                bx0, by0, bx1, by1 = b.bbox

                def over(l):
                    return _ov(l.bbox[0], l.bbox[2], bx0, bx1) >= 0.5 * min(l.bbox[2] - l.bbox[0], bx1 - bx0)

                def above(l):   # (lines touch: a third of the line's height may reach past)
                    return l.bbox[3] <= by0 + 0.3 * (l.bbox[3] - l.bbox[1])

                def below(l):
                    return l.bbox[1] >= by1 - 0.3 * (l.bbox[3] - l.bbox[1])
                if not any(above(l) and over(l) for l in a.lines) or not any(below(l) and over(l) for l in a.lines):
                    continue
                # lines over it, and lines in its own row that come before it
                # (it may be a row's first word set apart in bold type):
                # beside it, sharing half the lower one's height
                bcx, bcy = (bx0 + bx1) / 2, (by0 + by1) / 2

                def first(l):
                    lx0, ly0, lx1, ly1 = l.bbox
                    if _ov(ly0, ly1, by0, by1) >= 0.5 * min(ly1 - ly0, by1 - by0) and \
                            _ov(lx0, lx1, bx0, bx1) <= 0.2 * min(lx1 - lx0, bx1 - bx0):
                        return (lx0 + lx1) / 2 > bcx if direction == "rtl" else (lx0 + lx1) / 2 < bcx
                    return (ly0 + ly1) / 2 < bcy
                up = [l for l in a.lines if first(l)]
                down = [l for l in a.lines if not first(l)]
                if not up or not down:
                    continue
                i = out.index(a)
                out[i:i + 1] = [replace(a, lines=up), replace(a, lines=down)]
                done = False
                break
            if not done:
                break
        if done:
            break
    return out


def order_blocks(blocks: list[Block], direction: str) -> list[Block]:
    """Reading order of the blocks of one stream (Breuel 2002, "two
    geometric rules"): a comes before b if they overlap horizontally and a is
    above; or if a lies wholly before b in the reading direction and nothing
    between them vertically spans both. Ties go to the higher block."""
    n = len(blocks)
    bb = [b.bbox for b in blocks]

    def before_x(a, b):  # a wholly before b along the line direction
        return a[0] >= b[2] - 3 if direction == "rtl" else a[2] <= b[0] + 3

    after = [set() for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, b = bb[i], bb[j]
            if _ov(a[0], a[2], b[0], b[2]) > 0:
                if (a[1] + a[3]) / 2 < (b[1] + b[3]) / 2:
                    after[i].add(j)
            elif before_x(a, b):
                ylo, yhi = min(a[1], b[1]), max(a[3], b[3])
                blocked = False
                for k in range(n):
                    if k in (i, j):
                        continue
                    c = bb[k]
                    if c[1] >= min(a[3], b[3]) - 2 and c[3] <= yhi + 2 and c[1] > ylo and \
                            _ov(c[0], c[2], a[0], a[2]) > 0 and _ov(c[0], c[2], b[0], b[2]) > 0:
                        # c spans both and lies below the top one: a separator
                        if c[1] > min(a[1], b[1]):
                            blocked = True
                            break
                # a lies wholly below b: still before it when a's own column
                # runs up beside b (a heading or paragraph low in the first
                # column comes before the second column's top)
                if not blocked and (not a[1] > b[3] or _column_runs_beside(bb, i, b)):
                    after[i].add(j)
    indeg = [0] * n
    for i in range(n):
        for j in after[i]:
            indeg[j] += 1
    order, ready = [], [i for i in range(n) if indeg[i] == 0]
    while ready:
        ready.sort(key=lambda i: (bb[i][1], -bb[i][2] if direction == "rtl" else bb[i][0]))
        i = ready.pop(0)
        order.append(i)
        for j in after[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(j)
    if len(order) < n:  # a cycle (crooked photo): fall back to top-down
        rest = sorted(set(range(n)) - set(order), key=lambda i: (bb[i][1], bb[i][0]))
        order += rest
    return [blocks[i] for i in order]


# ---------------------------------------------------------------- paragraphs

def verse_lines(lines: list[Line], direction: str = "rtl") -> bool:
    """Lines of verse set centred (a poem, a hymn in a siddur): four or
    more lines, many of them well short of the measure with about as much
    white on either side. Each line is then a line of its own."""
    n = len(lines)
    if n < 4:
        return False
    h = float(np.median([l.height for l in lines]))
    x0 = float(np.percentile([l.bbox[0] for l in lines], 5))
    x1 = float(np.percentile([l.bbox[2] for l in lines], 95))
    if x1 - x0 < 8 * h:
        return False
    centred = 0
    for l in lines:
        ml, mr = l.bbox[0] - x0, x1 - l.bbox[2]
        centred += min(ml, mr) > 1.0 * h and abs(ml - mr) < 0.1 * (x1 - x0) + h
    return centred >= 0.4 * n

def _line_flags(block: Block, direction: str):
    """Per line: (indented at the start, ends short, extra space above)."""
    out = []
    hs = [l.height for l in block.lines]
    h = float(np.median(hs))
    gaps = [b.bbox[1] - a.bbox[3] for a, b in zip(block.lines, block.lines[1:])]
    g0 = float(np.median(gaps)) if gaps else 0.0
    n = len(block.lines)
    for i, l in enumerate(block.lines):
        x0, _, x1, _ = l.bbox
        # the column's edges near this line (photos curve and lean, and a
        # column can widen further down, so the block's own edges mislead)
        near = [block.lines[j] for j in range(max(0, i - 3), min(n, i + 4)) if j != i]
        if len(near) >= 2:
            c0 = float(np.percentile([o.bbox[0] for o in near], 25))
            c1 = float(np.percentile([o.bbox[2] for o in near], 75))
        else:
            c0, c1 = block.edges()
        start_in = (c1 - x1) if direction == "rtl" else (x0 - c0)
        end_in = (x0 - c0) if direction == "rtl" else (c1 - x1)
        indent = start_in > 0.9 * h
        short = end_in > 1.6 * h
        space = i > 0 and gaps[i - 1] > g0 + 0.45 * h
        out.append((indent, short, space))
    return out


STOPS = (".", ":", "!", "?", ";", "\u05c3")  # \u05c3: sof pasuq


def paragraphs(stream_blocks: list[Block], direction: str,
               end_marks: tuple = ()) -> list[list[tuple[Block, Line]]]:
    """Split the lines of a stream, read in order, into paragraphs. end_marks:
    stops that close a paragraph in this kind of book when they end a line
    (':' in Hebrew Torah literature), read from the OCR text."""
    paras: list[list[tuple[Block, Line]]] = []
    text_blocks = [b for b in stream_blocks if b.role != "heading"]
    cx = float(np.median([(b.bbox[0] + b.bbox[2]) / 2 for b in text_blocks])) if text_blocks else 0.0
    one_column = all(b.bbox[0] < cx < b.bbox[2] for b in text_blocks)
    if one_column and verse_lines([l for b in text_blocks for l in b.lines], direction):
        # a page of verse: each line on its own (headings as they are)
        for b in stream_blocks:
            if b.role == "heading":
                paras.append([(b, l) for l in b.lines])
            else:
                paras += [[(b, l)] for l in b.lines]
        return paras
    prev_short = True
    prev_open = False
    for b in stream_blocks:
        flags = _line_flags(b, direction)
        if b.role == "heading":
            paras.append([(b, l) for l in b.lines])
            prev_short = True
            continue
        for i, (l, (indent, short, space)) in enumerate(zip(b.lines, flags)):
            centred = indent and short
            if i > 0 and indent and not short and not space and not prev_short and prev_open:
                # the line before ran full width and stopped mid-sentence: an
                # indent here is the book's style (the line under a large
                # opening word), not a new paragraph
                indent = False
            new = not paras or prev_short or indent or space or centred
            if i == 0 and len(b.lines) == 1 and paras and not prev_short and not indent:
                # a lone line that the line before runs into: the same
                # paragraph if it sits under it, in the same column; one
                # across a gutter from it (a column's heading) starts anew
                new = _ov(l.bbox[0], l.bbox[2], paras[-1][-1][1].bbox[0], paras[-1][-1][1].bbox[2]) <= 0
            if new:
                paras.append([])
            paras[-1].append((b, l))
            prev_short = short or centred or (bool(end_marks) and l.text.rstrip().endswith(end_marks))
            tail = l.text.strip().strip("\u200e\u200f\"'\u201d) ")
            prev_open = bool(tail) and not tail.endswith(STOPS + tuple(end_marks))
    return paras


# ---------------------------------------------------------------- page analysis

_LATIN = re.compile(r"[A-Za-z\u00C0-\u024F]")
_HEBREW = re.compile(r"[\u0590-\u05FF]")


def order_row(row: list[dict], direction: str) -> list[dict]:
    """The words of one printed row in reading (logical) order. A row
    follows its own script, not the book's: an English letter printed in a
    Hebrew book reads left to right, a Hebrew line in an English book right
    to left. Inside a row, a run of words in the other script keeps that
    script's order (two English words in a Hebrew sentence stay in order)."""
    xs = sorted(row, key=lambda w: int(w["left"]))
    lat = sum(len(_LATIN.findall(w["text"])) for w in xs)
    heb = sum(len(_HEBREW.findall(w["text"])) for w in xs)
    rtl = heb >= lat if (lat or heb) else direction == "rtl"
    other = _LATIN if rtl else _HEBREW
    own = _HEBREW if rtl else _LATIN
    runs: list[list[dict]] = []
    for w in xs:
        o = bool(other.search(w["text"])) and not own.search(w["text"])
        if runs and runs[-1][0] == o:
            runs[-1][1].append(w)
        else:
            runs.append((o, [w]))
    if rtl:
        runs = runs[::-1]
    out: list[dict] = []
    for o, ws in runs:
        # a run in the row's own script follows the row; a run in the other
        # script reads that script's way
        out += ws if (rtl == o) else ws[::-1]
    return out


def _word_rows(words: list[dict]) -> list[list[dict]]:
    """Words of one line box in rows, top first. A box normally holds one
    row; two rows end up in one box when a drop capital or a tall picture
    ties them together, and their words must not be read interleaved."""
    if len(words) < 2:
        return [list(words)]
    hs = sorted(int(w["height"]) for w in words)
    tol = 0.5 * hs[len(hs) // 2]
    rows: list[list[dict]] = []
    for w in sorted(words, key=lambda w: int(w["top"]) + int(w["height"]) / 2):
        cy = int(w["top"]) + int(w["height"]) / 2
        if rows:
            r = rows[-1]
            mid = np.mean([int(v["top"]) + int(v["height"]) / 2 for v in r])
            if cy - mid <= tol:
                r.append(w)
                continue
        rows.append([w])
    return rows


VOWEL = re.compile(r"[aeiouyAEIOUY]")


def _real_word(text: str, conf: float, script: re.Pattern) -> bool:
    """A word OCR is sure of in this script: 3+ letters, most of the word,
    and for Latin a vowel (Hebrew misread as Latin gives "TT Pp Wr")."""
    t = "".join(script.findall(text))
    if len(t) < 3 or conf < 80 or len(t) < 0.6 * len(text.strip("()[],.;:\"'“”‘’")):
        return False
    return bool(VOWEL.search(t)) if re.match(r"[A-Za-z]", t) else True


def ordered_words(words: list[dict], direction: str) -> list[dict]:
    """A line's OCR words in reading order (row by row)."""
    ws = []
    for row in _word_rows(words):
        ws += order_row(row, direction)
    return ws


def attach_words(lines: list[Line], words: list[dict], direction: str) -> None:
    """Hang OCR words (tesseract TSV rows) on the lines that hold them."""
    for w in words:
        x0, y0 = int(w["left"]), int(w["top"])
        x1, y1 = x0 + int(w["width"]), y0 + int(w["height"])
        area = max(1, (x1 - x0) * (y1 - y0))
        best, best_a = None, 0.0
        for l in lines:
            a = max(0, _ov(x0, x1, l.bbox[0], l.bbox[2])) * max(0, _ov(y0, y1, l.bbox[1], l.bbox[3]))
            if a > best_a:
                best, best_a = l, a
        if best is not None and best_a > 0.4 * area:
            best.words.append(w)
    for l in lines:
        ws = ordered_words(l.words, direction)
        l.text = " ".join(w["text"] for w in ws)
        l.conf = float(np.mean([float(w["conf"]) for w in ws])) if ws else 0.0


def _line_beside(lines: list[Line], box: list[int]) -> Line | None:
    """The line that a small piece (narrower than a short word) sits beside
    on its row, a word space or so from its start or end, if any."""
    w, h = box[2] - box[0], box[3] - box[1]
    if w > 2.5 * h:
        return None
    best, best_gap = None, None
    for l in lines:
        lh = l.bbox[3] - l.bbox[1]
        if _ov(box[1], box[3], l.bbox[1], l.bbox[3]) < 0.6 * min(h, lh) or h > 1.6 * lh:
            continue
        gap = max(box[0] - l.bbox[2], l.bbox[0] - box[2])
        if not -0.2 * lh <= gap <= 0.8 * lh or (best_gap is not None and gap >= best_gap):
            continue
        # not across a gutter: a line a few rows above or below the piece,
        # over it but clear of this line, is the piece's own column
        other = any(q is not l and not (q.bbox[1] < box[3] and q.bbox[3] > box[1])
                    and min(abs(q.bbox[1] - box[3]), abs(box[1] - q.bbox[3])) < 3 * lh
                    and _ov(q.bbox[0], q.bbox[2], box[0], box[2]) > 0
                    and _ov(q.bbox[0], q.bbox[2], l.bbox[0], l.bbox[2]) <= 0 for q in lines)
        if not other:
            best, best_gap = l, gap
    return best


def _hang(host: Line, ws: list[dict], box: list[int], direction: str) -> None:
    """Put OCR words that the line finder left out onto the line beside them
    (sideways only: an OCR word box is looser than the ink, and the line's
    height is what blocks and spacing are measured by)."""
    host.bbox = [min(host.bbox[0], box[0]), host.bbox[1], max(host.bbox[2], box[2]), host.bbox[3]]
    host.words += ws
    hw = []
    for row in _word_rows(host.words):
        hw += order_row(row, direction)
    host.text = " ".join(w["text"] for w in hw)
    host.conf = float(np.mean([float(w["conf"]) for w in hw]))


def orphan_lines(ink: np.ndarray, lines: list[Line], words: list[dict], direction: str) -> list[Line]:
    """Words OCR read where no text line was found: labels inside a diagram
    or a photo (the ink there is one big picture). They become lines of
    their own, grouped as OCR grouped them, so they are translated too."""
    got = {id(w) for l in lines for w in l.words}
    groups: dict[tuple, list[dict]] = {}
    for w in words:
        if id(w) in got or float(w.get("conf", 0)) < 40:
            continue
        t = w["text"].strip()
        # one character: only a letter or digit OCR is sure of (a page
        # number, the letter of a chapter heading "סימן ב", a seif letter);
        # a lone stop or speck is noise. The line finder drops ink this
        # small, so OCR is the only one that sees it.
        if len(t) < 2 and not (t.isalnum() and float(w.get("conf", 0)) >= 85):
            continue
        key = (w.get("block_num"), w.get("par_num"), w.get("line_num"))
        groups.setdefault(key, []).append(w)
    out = []
    for ws in groups.values():
        if len(ws) > 1:
            # OCR's line can hold words that each sit beside a different
            # piece: the first and last word of a line ("ד." ... "ה'") whose
            # middle the line finder took without them. Each goes to its piece.
            rest = []
            for w in ws:
                wb = [int(w["left"]), int(w["top"]), int(w["left"]) + int(w["width"]),
                      int(w["top"]) + int(w["height"])]
                host = _line_beside(lines, wb)
                if host is not None:
                    _hang(host, [w], wb, direction)
                else:
                    rest.append(w)
            ws = rest
            if not ws:
                continue
        box = [min(int(w["left"]) for w in ws), min(int(w["top"]) for w in ws),
               max(int(w["left"]) + int(w["width"]) for w in ws),
               max(int(w["top"]) + int(w["height"]) for w in ws)]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        conf = float(np.mean([float(w["conf"]) for w in ws]))
        # at the very edge of the photo, or an unsure scrap where the ink
        # was dropped as off the paper or too faint: noise. Words OCR is sure
        # of are kept even then (labels printed light or in colour)
        H, W = ink.shape
        if box[0] < 0.01 * W or box[2] > 0.99 * W:
            continue
        if conf < 80 and ((ink[box[1]:box[3], box[0]:box[2]] > 0).mean() < 0.05 or
                          (len(ws) == 1 and conf < 70)):
            continue
        host = _line_beside(lines, box)
        if host is not None:
            # a letter or two a word space from a line (a bold seif letter
            # "ז." at its start, a stop at its end) that the line finder took
            # for a speck: part of that line, not a line of its own
            _hang(host, ws, box, direction)
            continue
        ln = Line(box, L.body_height(ink, box), box[3] - box[1])
        ln.words = ws
        ws = order_row(ws, direction)
        ln.text = " ".join(w["text"] for w in ws)
        ln.conf = float(np.mean([float(w["conf"]) for w in ws]))
        out.append(ln)
    return out


def analyse_page(ink: np.ndarray, words: list[dict], direction: str, src_script: re.Pattern,
                 keep_script: re.Pattern, x_offset: int = 0, page: int = 0,
                 end_marks: tuple = (), vrules: list | None = None) -> dict:
    """Streams, paragraphs and segments of ONE page (a half of a spread is
    passed on its own). Boxes are shifted by x_offset into photo coordinates."""
    H, W = ink.shape
    lines, rules, xh = find_lines(ink, vrules=vrules)
    lines = rows_over_centre(lines, ink, rules, xh, direction)
    attach_words(lines, words, direction)
    lines += orphan_lines(ink, lines, words, direction)
    blocks = build_blocks(lines)
    mark_head_foot(blocks, H, rules)
    page_kind = assign_streams(blocks, direction, rules)
    streams: dict[tuple, list[Block]] = {}
    for b in blocks:
        if b.role in ("head", "foot") or b.level < 0:
            continue
        streams.setdefault((b.band, b.level, b.lane), []).append(b)

    def sh(box):
        return [box[0] + x_offset, box[1], box[2] + x_offset, box[3]]

    def line_dict(l: Line):
        d = {"bbox": sh(l.bbox), "text": l.text, "conf": round(l.conf, 1), "height": int(l.height),
             "body": round(l.body, 1)}
        ws = ordered_words(l.words, direction)
        if ws:
            # each word as OCR read it: [text, x0, x1, confidence] (kept in
            # the layout as "words", see layout.line_words)
            d["_w0"] = [[w["text"], int(w["left"]) + x_offset, int(w["left"]) + int(w["width"]) + x_offset,
                         int(round(float(w["conf"])))] for w in ws]
        if ws and len(ws) == len(l.text.split()):
            # word boxes, in text order (dropped before the layout is written)
            d["_wb"] = [sh([int(w["left"]), int(w["top"]), int(w["left"]) + int(w["width"]),
                            int(w["top"]) + int(w["height"])]) for w in ws]
        return d

    def kind_of(l: Line) -> str:
        """'keep' for a line already in the target script (a quoted verse,
        printed as it is), else 'text'. Pointed Hebrew is often read partly
        as Latin junk ("TPT PIB WS"), so a line counts as source text only if
        it has words OCR is sure of in the source script."""
        if keep_script is src_script or not l.words:
            return "text"
        n_keep = len(keep_script.findall(l.text))
        n_src = len(src_script.findall(l.text))
        if n_keep < 3 or n_keep < 0.3 * (n_keep + n_src):
            return "text"
        real = sum(1 for w in l.words if _real_word(w["text"], float(w["conf"]), src_script))
        n_keep_words = sum(1 for w in l.words if len(keep_script.findall(w["text"])) >= 2)
        if real >= 3 or (real >= 2 and real >= n_keep_words):
            return "text"
        return "keep"

    segments, paras_out, stream_out = [], [], []
    # streams in reading order: larger type first, then by side in reading direction
    keys = sorted(streams, key=lambda k: (k[0], k[1], {"right": 0, "left": 1, "": 0}[k[2]] if direction == "rtl"
                                          else {"left": 0, "right": 1, "": 0}[k[2]]))
    for key in keys:
        band, lv, lane = key
        sid = f"{page}:{lv}{lane[:1]}" if not band else f"{page}:{band}.{lv}{lane[:1]}"
        ordered = order_blocks(split_nested(streams[key], direction), direction)
        st = {"id": sid, "page": page, "level": lv, "lane": lane, "band": band,
              "label": stream_label(page_kind, lv, lane),
              "size": round(float(np.median([l.body for b in streams[key] for l in b.lines])), 1),
              "pitch": round(float(np.median([b.pitch for b in streams[key]])), 1),
              "paragraphs": []}
        for para in paragraphs(ordered, direction, end_marks):
            pid = f"p{len(paras_out) + 1}"
            # one segment per column piece, and a new one where the text
            # switches between source-language lines and lines already in
            # the target language (a quoted verse is kept as printed)
            pieces: list[list[tuple[Block, Line]]] = []
            kinds: list[str] = []
            prev_kind = None
            for b, l in para:
                k = kind_of(l)
                # an unsure line right under a verse is the verse's garbled tail
                if k == "text" and prev_kind == "keep" and l.conf < 75:
                    k = "keep"
                if pieces and pieces[-1][0][0] is b and k == prev_kind:
                    pieces[-1].append((b, l))
                else:
                    pieces.append([(b, l)])
                    kinds.append(k)
                prev_kind = k
            seg_ids = []
            for k, piece in enumerate(pieces):
                ls = [l for _, l in piece]
                text = L.join_lines(l.text for l in ls if l.text)
                seg = {"id": "", "kind": kinds[k],
                       "bbox": sh([min(l.bbox[0] for l in ls), min(l.bbox[1] for l in ls),
                                   max(l.bbox[2] for l in ls), max(l.bbox[3] for l in ls)]),
                       "lines": [line_dict(l) for l in ls], "text": text, "he": None,
                       "role": piece[0][0].role if piece[0][0].role == "heading" else "",
                       "para": pid, "stream": sid, "part": k}
                segments.append(seg)
                seg_ids.append(seg)
            first_b, first_l = para[0]
            last_b, last_l = para[-1]
            f_flags = _line_flags(first_b, direction)[first_b.lines.index(first_l)]
            l_flags = _line_flags(last_b, direction)[last_b.lines.index(last_l)]
            last_text = last_l.text.strip()
            room = page_kind == "talmud" and _room_below(last_l, blocks)
            paras_out.append({
                "id": pid, "stream": sid, "segs": seg_ids,
                "heading": first_b.role == "heading",
                # could this paragraph be the rest of one from the page before?
                "starts_fresh": bool(first_b.role == "heading" or f_flags[0]),
                # does it run on past the end of this page?
                "open_end": not room and paragraph_open(last_text, l_flags[1], first_b.role == "heading",
                                                        end_marks),
                "ends_short": bool(l_flags[1]),
                "room_below": room,
            })
            st["paragraphs"].append(pid)
        stream_out.append(st)
    # running heads and page numbers: translated too, each on its own
    hf = [b for b in blocks if b.role in ("head", "foot")]
    if hf:
        sid = f"{page}:h"
        st = {"id": sid, "page": page, "level": -1, "lane": "", "size": 0.0, "pitch": 0.0,
              "label": "running head / page number", "paragraphs": []}
        for b in sorted(hf, key=lambda b: (b.bbox[1], -b.bbox[2] if direction == "rtl" else b.bbox[0])):
            pid = f"p{len(paras_out) + 1}"
            text = " ".join(l.text for l in b.lines if l.text)
            # a verse set above the text can look like a running head: keep
            # it when most of its letters are in kept lines
            n = {"keep": 0, "text": 0}
            for l in b.lines:
                n[kind_of(l)] += len(l.text)
            seg = {"id": "", "kind": "keep" if n["keep"] > n["text"] else "text",
                   "bbox": sh(b.bbox), "lines": [line_dict(l) for l in b.lines], "text": text,
                   "he": None, "role": b.role, "para": pid, "stream": sid, "part": 0}
            segments.append(seg)
            paras_out.append({"id": pid, "stream": sid, "segs": [seg], "heading": False, "role": b.role,
                              "starts_fresh": True, "open_end": False,
                              "first_in_stream": False, "last_in_stream": False})
            st["paragraphs"].append(pid)
        stream_out.append(st)
    mark_stream_ends(paras_out, stream_out)
    return {"segments": segments, "paragraphs": paras_out, "streams": stream_out, "kind": page_kind,
            "rules": [sh(r) for r in rules], "xh": round(xh, 1)}


def _room_below(l: Line, blocks: list[Block]) -> bool:
    """Is the column empty under line l, though the page's text runs on well
    below it? A paragraph that stops there did not run off the page, even
    if its stop was not read (a commentary that ends high up on a Talmud
    page; where a column runs on, the text beside it widens under it)."""
    body = [b for b in blocks if b.role not in ("head", "foot")]
    bottom = max(b.bbox[3] for b in body)
    x0, _, x1, y1 = l.bbox
    if bottom - y1 < 3 * l.height:
        return False
    w = x1 - x0
    return not any(o.bbox[1] > y1 - 2 and _ov(x0, x1, o.bbox[0], o.bbox[2]) > 0.3 * w
                   for b in body for o in b.lines if o is not l)


def _stray(p: dict) -> bool:
    """A paragraph of one line and less than two words: a lone word or
    letter the layout could not place (a scrap at a column edge, a number
    beside the text). It must not stand between a page's last paragraph and
    the next page."""
    segs = [sg for sg in p["segs"] if isinstance(sg, dict)]
    if p.get("heading") or not segs:
        return False
    words = [w for sg in segs for w in (sg.get("text") or "").split() if len(w.strip(".,:;'\"()[]")) >= 2]
    return sum(len(sg.get("lines", [])) for sg in segs) <= 1 and len(words) < 2


def mark_stream_ends(paragraphs: list[dict], streams: list[dict]) -> None:
    """Only the first paragraph of a stream can continue an earlier page,
    only the last can run on to the next. Call again when paragraphs are
    dropped (extract drops those OCR read nothing in). Stray scraps
    (_stray) after the last real paragraph do not count as last. Each paragraph's
    own flags (from its lines) are kept as own_starts_fresh/own_open_end;
    starts_fresh/open_end also say whether a break was found before/after
    it on this page."""
    byid = {p["id"]: p for p in paragraphs}
    for st in streams:
        ids = [x for x in st["paragraphs"] if x in byid]
        if not ids or st.get("level", 0) < 0:
            continue
        # (a one-word line at the top is often the end of the paragraph
        # from the page before: only trailing scraps are skipped)
        first = ids[0]
        last = next((x for x in reversed(ids) if not _stray(byid[x])), ids[-1])
        for x in ids:
            p = byid[x]
            p.setdefault("own_starts_fresh", p.get("starts_fresh", True))
            p.setdefault("own_open_end", p.get("open_end", False))
            p["first_in_stream"] = x == first
            p["last_in_stream"] = x == last
            p["starts_fresh"] = bool(p["own_starts_fresh"] or x != first)
            p["open_end"] = bool(p["own_open_end"] and x == last)


def stream_label(page_kind: str, level: int, lane: str) -> str:
    """Plain words for the translator about what a stream is."""
    side = f" ({lane} side)" if lane else ""
    if page_kind == "talmud":
        return ["central text", f"commentary column{side}", f"margin notes{side}"][min(level, 2)]
    if level == 0:
        return "main text"
    return f"smaller type: notes or commentary{side}"


# ---------------------------------------------------------------- across pages

def _stream_fit(st: dict, c: dict) -> float | None:
    """How far stream c of the next page is from continuing st (0: the
    same type size, same band); None when it cannot: the size is too
    different, or, for side streams, it is not on the other side (the next
    page lies on the other side of the spine)."""
    mirror = {"right": "left", "left": "right", "": ""}
    if st["size"] <= 0 or c["size"] <= 0:
        return None
    r = abs(np.log(c["size"] / st["size"]))
    # in a page of stacked bands, texts of one size (Rashi, Ibn Ezra)
    # are told apart by their band
    if st.get("band", 0) != c.get("band", 0):
        r += 0.15
    if st["lane"] and c["lane"] and c["lane"] != mirror[st["lane"]]:
        return None
    # a side column (commentary) does not run on into the central text
    # of the next page, nor the central text into a side column: sizes
    # alone are too close to tell (Rashi script measures like square)
    if bool(st["lane"]) != bool(c["lane"]) and c.get("level") != st.get("level"):
        return None
    return float(r) if r < 0.2 else None


def _match_stream(st: dict, cands: list[dict]) -> dict | None:
    """The stream on the next page that continues st (_stream_fit): the
    nearest in type size."""
    fits = [(r, i) for i, c in enumerate(cands) if (r := _stream_fit(st, c)) is not None]
    return cands[min(fits)[1]] if fits else None


def _stream_end(paras: dict, st: dict, flag: str, pos: int) -> dict:
    """The stream's first or last paragraph as mark_stream_ends chose it
    (stray scraps at the ends skipped); by position in older layouts."""
    for x in st["paragraphs"]:
        if paras[x].get(flag):
            return paras[x]
    return paras[st["paragraphs"][pos]]


def link_pages(pages: list[dict]) -> list[tuple[str, str]]:
    """pages: book pages in reading order, each {"key": unique page key,
    "streams": [...], "paragraphs": {pid: para}}. Returns (from, to) pairs of
    "<page key>/<pid>" for paragraphs that run over the page.

    A paragraph continues at most one paragraph: when two open paragraphs
    of a page (the main text's and the notes') both fit one stream of the
    next page (it has no notes, and the type sizes are close), the stream
    of the same level takes it, then the nearer in size; the other goes
    to its next best stream that is still free, or has no link."""
    links = []
    for a, b in zip(pages, pages[1:]):
        cands = [s for s in b["streams"] if s["paragraphs"]]
        fits: dict[int, list] = {}     # stream of a -> [(distance, stream index on b)], nearest first
        lasts: dict[int, dict] = {}
        for k, st in enumerate(a["streams"]):
            if not st["paragraphs"]:
                continue
            last = _stream_end(a["paragraphs"], st, "last_in_stream", -1)
            if not last.get("open_end"):
                continue
            f = sorted((r, j) for j, c in enumerate(cands) if (r := _stream_fit(st, c)) is not None)
            if f:
                fits[k], lasts[k] = f, last
        got: dict[int, tuple] = {}     # stream of a -> (stream of b, last)
        taken: set[int] = set()
        first_choice = {f[0][1] for f in fits.values()}
        # each stream's nearest; where two want the same one, the stream of
        # its level first, then the nearer in size
        order = sorted(fits, key=lambda k: (cands[fits[k][0][1]].get("level") != a["streams"][k].get("level"),
                                            fits[k][0][0], k))
        for k in order:
            for n, (r, j) in enumerate(fits[k]):
                # second choices: only a stream no other one asked for
                if j not in taken and (n == 0 or j not in first_choice):
                    got[k] = (j, lasts[k])
                    taken.add(j)
                    break
        for k in sorted(got):
            j, last = got[k]
            first = _stream_end(b["paragraphs"], cands[j], "first_in_stream", 0)
            if first.get("starts_fresh"):
                continue
            links.append((f"{a['key']}/{last['id']}", f"{b['key']}/{first['id']}"))
    return links


def pages_to_review(kinds: dict[str, str], share: float = 0.6, min_pages: int = 3) -> list[str]:
    """kinds: page key -> page kind ('talmud', 'plain'). A page whose kind
    differs from the kind of most of the book (at least `share` of its
    pages, and `min_pages` of them) was probably misread as a whole (a page
    of short paragraphs, a chapter's half-empty last page): its keys, for a
    person to check. Books that really change layout have no such majority."""
    if len(kinds) < min_pages:
        return []
    counts: dict[str, int] = {}
    for k in kinds.values():
        counts[k] = counts.get(k, 0) + 1
    top = max(counts, key=counts.get)
    if counts[top] < max(min_pages, share * len(kinds)):
        return []
    return sorted(key for key, k in kinds.items() if k != top)


# ---------------------------------------------------------------- splitting translations

MARKS = ("**", "__")


def split_text(text: str, weights: list[float]) -> list[str]:
    """Share one paragraph's translation among the boxes it is set in, in
    proportion to their room, breaking between words (at a sentence end when
    one is near), and keeping **bold** / __underline__ runs closed in each box."""
    if len(weights) <= 1:
        return [text]
    words = text.split(" ")
    total = sum(weights) or 1.0
    n = len(text)
    pieces, start = [], 0
    pos = [0]
    for w in words:
        pos.append(pos[-1] + len(w) + 1)
    acc = 0.0
    for wt in weights[:-1]:
        acc += wt
        target = n * acc / total
        # candidate cut points: after word k (index into pos)
        best, best_score = None, 1e18
        for k in range(start + 1, len(words)):
            d = abs(pos[k] - target)
            if d > 0.2 * n + 20:
                continue
            prev = words[k - 1]
            bonus = 0.5 if prev.endswith((".", ":", ";", "?", "!", ".”", ".\"")) else 1.0
            score = d * bonus
            if score < best_score:
                best, best_score = k, score
        if best is None:
            best = min(len(words), max(start + 1, int(round(len(words) * acc / total))))
        pieces.append(" ".join(words[start:best]))
        start = best
    pieces.append(" ".join(words[start:]))
    # keep markup balanced in every piece
    out, carry = [], []
    for p in pieces:
        p = "".join(carry) + p
        carry = []
        for m in MARKS:
            if p.count(m) % 2:
                p = p + m
                carry.append(m)
        out.append(p.strip())
    return out
