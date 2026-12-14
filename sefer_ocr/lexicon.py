"""Correct misread Hebrew words with the model's own second choices and a
word-frequency list.

DictaRashi has no dictionary of its own (its traineddata holds only the
network, unicharset and recoder), so it reads with no knowledge of which
words exist: on worn pages it writes ישלפ for ישלח, אנפנו for אנחנו, כחוב
for כתוב. Asked for its alternatives (`lstm_choice_mode=2`, hOCR), it
lists the right letter for 96% of these single-letter errors, mostly as
second choice. fix_word() tries swapping up to two letters of a word that
is not in the list for alternatives the model gave, and keeps the swap
that best trades the model's confidence against how common the new word
is. A word that is in the list is never touched, and only letters the
model itself proposed are used, so a rare but real word survives unless
the model doubted its letters too.

The list (word<TAB>count, gzip, 0.7 MB, data/hebrew-words.tsv.gz) is
built from about 12 million words of classical Hebrew on Sefaria by
tools/build_lexicon.py, from versions in the public domain or under CC0 /
CC-BY / CC-BY-SA (see data/README.md). SEFER_OCR_LEXICON names another
list, for example one built for a book's own field; SEFER_OCR_LEXICON=off
turns the correction off.
On Dicta's 14 Rashi-script test pages this took the pipeline's character
error from 0.68% to 0.54% (ideas round 8), below the 0.63% of DictaRashi
alone on Dicta's own line boxes.
"""
from __future__ import annotations

import gzip
import html
import itertools
import math
import os
import re
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "hebrew-words.tsv.gz"

MIN_COUNT = 2      # a word seen fewer times than this is "not in the list"
ALT_MIN = 10.0     # alternatives under this confidence (0-100) are ignored
MAX_CHANGES = 2    # letters swapped in one word at most
WEIGHT = 0.5       # weight of log word frequency against log letter confidence

_lex: dict[str, int] | None = None
_tried = False


def _heb(c: str) -> bool:
    return len(c) == 1 and "א" <= c <= "ת"


def load(path: str | Path | None = None) -> dict[str, int] | None:
    """The word list: PATH, else $SEFER_OCR_LEXICON, else the one shipped
    with the package. None when it cannot be read."""
    global _lex, _tried
    if path is None and _tried:
        return _lex
    env = os.environ.get("SEFER_OCR_LEXICON", "")
    if path is None and env.lower() in ("off", "none", "0"):
        _lex, _tried = None, True
        return None
    p = Path(path or env or DATA)
    try:
        lex: dict[str, int] | None = {}
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for row in f:
                if row.startswith("#"):
                    continue
                w, _, c = row.rstrip("\n").partition("\t")
                lex[w] = int(c or 1)
    except OSError as e:  # no list: read without corrections
        print(f"note: Hebrew word list not available ({e}); words are not corrected", flush=True)
        lex = None
    if path is None:
        _lex, _tried = lex, True
    return lex


Word = list[tuple[str, list[tuple[str, float]]]]   # [(letter, [(alternative, confidence)])]

_CHAR = re.compile(r"<span class='ocrx_cinfo' title='x_bboxes[^']*'>([^<]*)</span>")
_CHOICE = re.compile(r"x_confs ([\d.]+)'>([^<]*)</span>")


class WordRead(tuple):
    """(word confidence, letters with their alternatives) of parse_hocr,
    with the word's box in the image read ("box": x0, y0, x1, y1, or None)."""
    box = None


def parse_hocr(out: str) -> list[list[tuple[float, Word]]]:
    """Pages of tesseract hOCR made with lstm_choice_mode=2 and
    hocr_char_boxes=1, each a list of (word confidence, letters with
    their alternatives); each word also has .box, its place in the image."""
    pages = []
    for pg in out.split("<div class='ocr_page'")[1:]:
        words = []
        for w in pg.split("<span class='ocrx_word'")[1:]:
            m = re.search(r"x_wconf (\d+)", w)
            parts = _CHAR.split(w)
            chars: Word = []
            for k in range(1, len(parts), 2):
                alts = [(html.unescape(c), float(p)) for p, c in _CHOICE.findall(parts[k + 1])]
                chars.append((html.unescape(parts[k]), alts))
            if chars:
                wr = WordRead((float(m.group(1)) if m else 0.0, chars))
                b = re.match(r"[^>]*?bbox (\d+) (\d+) (\d+) (\d+)", w)
                wr.box = tuple(int(v) for v in b.groups()) if b else None
                words.append(wr)
        pages.append(words)
    return pages


def fix_word(chars: Word, lex: dict[str, int]) -> str:
    """The word, with each run of Hebrew letters that is not in LEX
    replaced by the best in-list spelling made from the model's
    alternatives, if any scores above the reading as it is."""
    out = [c for c, _ in chars]
    i = 0
    while i < len(chars):
        if not _heb(chars[i][0]):
            i += 1
            continue
        j = i
        while j < len(chars) and _heb(chars[j][0]):
            j += 1
        run = chars[i:j]
        w = "".join(c for c, _ in run)
        f0 = lex.get(w, 0)
        # a note number in brackets, (נג): fix_markers() reads it by its place
        # in the page's sequence
        marker = j - i <= 3 and ((0 < i and chars[i - 1][0] in BRACKETS) or (j < len(chars) and chars[j][0] in BRACKETS))
        if f0 < MIN_COUNT and len(w) >= 2 and not marker:
            pos = []
            for k, (c, alts) in enumerate(run):
                top = alts[0][1] if alts else 100.0
                al = [(a, p) for a, p in alts[1:] if _heb(a) and p >= ALT_MIN and a != c]
                if al:
                    pos.append((k, top, al))
            best = None
            for n in range(1, MAX_CHANGES + 1):
                for combo in itertools.combinations(pos, n):
                    for pick in itertools.product(*[al for _, _, al in combo]):
                        cand = list(w)
                        gain = 0.0
                        for (k, top, _), (a, p) in zip(combo, pick):
                            cand[k] = a
                            gain += math.log(p / 100) - math.log(max(top, 1) / 100)
                        s = "".join(cand)
                        f = lex.get(s, 0)
                        if f < MIN_COUNT:
                            continue
                        score = gain + WEIGHT * (math.log(f + 1) - math.log(f0 + 1))
                        if score > 0 and (best is None or score > best[0]):
                            best = (score, s)
            if best:
                out[i:j] = list(best[1])
        i = j
    return "".join(out)


BRACKETS = "()[]"
_GEMATRIA = dict(zip("אבגדהוזחטיכלמנסעפצקרשת",
                     [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400]))
_GEMATRIA.update({"ך": 20, "ם": 40, "ן": 50, "ף": 80, "ץ": 90})
STEP_REWARD = 2.0   # a marker one more than the one before it
CHANGE_COST = 0.5   # each letter changed in a marker, plus log(top / its confidence)
MARKER_ALT_MIN = 1.0
SKIP_REWARD = 1.0   # two more than the one before (one marker between lost)
FALL_COST = 1.0     # a number not above the one before
IGNORE_COST = 0.3   # a marker left out of the sequence


def gematria(s: str) -> int | None:
    """The number written in Hebrew letters (נג = 53, טו = 15), or None
    when S is not written as a number (letters must fall in value)."""
    if not s or any(c not in _GEMATRIA for c in s):
        return None
    v = [_GEMATRIA[c] for c in s]
    if v != sorted(v, reverse=True) and s not in ("טו", "טז"):
        return None
    return sum(v)


def fix_markers(lines: list[list[tuple[float, Word]]]) -> int:
    """Read note numbers in brackets, (מג) (מד) (מה), by their sequence:
    DictaRashi reads מ as ס and נ as ג in them often (Dicta 004_p2/p3:
    (סג) for (מג), (גא) for (נא)), and a lone number has no word to check
    against. Over the markers of a page, in reading order, choose for each
    the reading itself or one made from the model's alternatives (one or
    two letters), so that as many as possible are one more than the
    number before, against a cost per letter changed (dynamic programming;
    a bracketed word such as (שם) can sit between two numbers). The chosen
    letters are written into the lattice in place. Returns markers changed."""
    marks = []   # (word letters, start, end) of each bracketed number of 1-3 letters
    for words in lines:
        for _, chars in words:
            # a word of 1-3 letters with brackets round it (sometimes
            # mirrored, or one of them lost): (נג) )נג( נג( (נג.
            t = "".join(c for c, _ in chars)
            m = re.fullmatch(r"([()\[\]]?)([א-ת]{1,3})([()\[\]]?)[.:,]?", t)
            # one bracket is enough only for a short one: a word at the
            # end of a bracketed phrase, (...מזה), is not a number
            if m and ((m.group(1) and m.group(3)) or ((m.group(1) or m.group(3)) and len(m.group(2)) <= 2)):
                marks.append((chars, m.start(2), m.end(2)))
    if len(marks) < 3:
        return 0
    cands = []
    for chars, a, b in marks:
        run = chars[a:b]
        w = "".join(c for c, _ in run)
        opts = {w: 0.0}
        # weaker alternatives count here: the sequence is strong evidence
        # a change costs more the less sure the model was of the letter
        pos = [(k, [(x, CHANGE_COST + math.log(max(alts[0][1], 1) / max(p, 1)))
                    for x, p in alts[1:] if _heb(x) and p >= MARKER_ALT_MIN and x != c])
               for k, (c, alts) in enumerate(run) if alts]
        pos = [(k, al) for k, al in pos if al]
        for n in (1, 2):
            for combo in itertools.combinations(pos, n):
                for pick in itertools.product(*[al for _, al in combo]):
                    v = list(w)
                    for (k, _), (x, _) in zip(combo, pick):
                        v[k] = x
                    o, cost = "".join(v), sum(cc for _, cc in pick)
                    if cost < opts.get(o, 1e9):
                        opts[o] = cost
        c = [(o, gematria(o), cost) for o, cost in opts.items() if o == w or gematria(o) is not None]
        # or leave it as it is and out of the count: a garbled marker (גג
        # for נ) must not break the sequence round it
        c.append((w, None, IGNORE_COST))
        cands.append(c)
    # state: the last number read -> (score, choices so far)
    states: dict = {None: (0.0, [])}
    for opts in cands:
        new: dict = {}
        for last, (sc, path) in states.items():
            for o, v, cost in opts:
                gain = -cost
                if v is not None and last is not None:
                    # one more than the last; one marker lost or misread
                    # between; a fall (a new list may start, but rarely)
                    gain += STEP_REWARD if v == last + 1 else SKIP_REWARD if v == last + 2 else \
                        -FALL_COST if v <= last else 0.0
                key = v if v is not None else last
                cand = (sc + gain, path + [o])
                if key not in new or cand[0] > new[key][0]:
                    new[key] = cand
        states = new
    _, best = max(states.values(), key=lambda x: x[0])
    changed = 0
    for (chars, a, b), o in zip(marks, best):
        if o != "".join(c for c, _ in chars[a:b]):
            for k, x in enumerate(o):
                chars[a + k] = (x, [(x, 100.0)])
            changed += 1
    return changed


def line_text(words: list[tuple[float, Word]], lex: dict[str, int] | None) -> tuple[str, float]:
    """(text, mean word confidence) of one line, corrected when LEX is given."""
    if not words:
        return "", 0.0
    text = " ".join(fix_word(w, lex) if lex else "".join(c for c, _ in w) for _, w in words)
    return text, sum(c for c, _ in words) / len(words)
