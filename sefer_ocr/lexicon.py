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


def parse_hocr(out: str) -> list[list[tuple[float, Word]]]:
    """Pages of tesseract hOCR made with lstm_choice_mode=2 and
    hocr_char_boxes=1, each a list of (word confidence, letters with
    their alternatives)."""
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
                words.append((float(m.group(1)) if m else 0.0, chars))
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
        if f0 < MIN_COUNT and len(w) >= 2:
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


def line_text(words: list[tuple[float, Word]], lex: dict[str, int] | None) -> tuple[str, float]:
    """(text, mean word confidence) of one line, corrected when LEX is given."""
    if not words:
        return "", 0.0
    text = " ".join(fix_word(w, lex) if lex else "".join(c for c, _ in w) for _, w in words)
    return text, sum(c for c, _ in words) / len(words)
