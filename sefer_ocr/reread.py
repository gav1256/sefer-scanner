"""A second reading for the page reader's doubted words.

The page reader (Tesseract over the whole page) and the same model given
one line at a time err in different places: on worn pages a word the line
reading has otherwise is wrong about one time in two, and a word both
have is almost always right. So, once a page is read and its words have
their doubt (doubt.py), every line of the page reader that holds a word of
doubt.REREAD_FROM or more is read once more on its own, and each of its
stored words gets a sixth item: 1 when the line reading has the word
otherwise (or has no word there), 0 when it has the same letters. The
text is never changed here: the mark only moves the word's doubt (two
weights of the page reader's rule in data/doubt.json), and so which words
a person is shown as unclear.

Lines a line reader read (DictaRashi, a tuned reader, a Talmud page's
merge) are left alone: they are line readings already. Text that is kept
as printed, and text a person typed or fixed, is not read again.

A second reading that shares under MIN_SAME of the line's letters (the
reader made another line of the crop, or nothing) says nothing: the words
get None and the line is not read a third time.

Cost: only lines with a doubted word are read, in one tesseract process
on one thread: about a fifth of the lines of a clean page, two in five of
a worn page or a phone scan. Measured with three pages read at a time: no
difference on 68 clean synthetic pages, +0.6 s a page on 14 real scans,
+1.3 to 1.9 s a page on 36 worn pages. SEFER_OCR_REREAD=0 turns it off.
"""
from __future__ import annotations

import os
from difflib import SequenceMatcher

from . import doubt
from .layout import _letters_of

ON = os.environ.get("SEFER_OCR_REREAD", "1") != "0"
MIN_SAME = 0.6     # share of the line's letters the second reading must have as well, to count at all


def lines_to_read(segs: list[dict]) -> list[dict]:
    """The page reader's lines that hold a word doubted enough to be worth
    a second reading (stored doubt of doubt.REREAD_FROM or more) and have
    not had one."""
    out = []
    for sg in segs:
        if sg.get("kind") == "keep" or sg.get("fixed_by") or sg.get("role") in ("head", "foot", "pageno"):
            continue
        for ln in sg.get("lines", []):
            ws = ln.get("words")
            if not ws or ln.get("ocr") or ln.get("word_fixes") or not ln.get("bbox"):
                continue
            if any(len(w) > 5 for w in ws):
                continue
            if any(len(w) > 4 and w[4] is not None and w[4] >= doubt.REREAD_FROM for w in ws):
                out.append(ln)
    return out


def mark(ln: dict, read: list[str]) -> int:
    """Give each stored word of the line its sixth item from the words of
    the line read again (READ, in reading order): 0 the same letters, 1
    otherwise. The two readings are laid side by side letter by letter,
    not word by word: a word the second reading has in two pieces, or
    joined to its neighbour (it parts חז"ל at the quote marks often), has
    the same letters and counts as the same. Returns the words read
    otherwise."""
    stored = ln["words"]
    a = "".join(_letters_of(t) for t in read)
    parts = [_letters_of(w[0]) for w in stored]
    b = "".join(parts)
    same = [False] * len(b)
    for _, j, n in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(j, j + n):
            same[k] = True
    other, at = [], 0
    for t in parts:
        other.append(0 if t and all(same[at:at + len(t)]) else 1 if t else 0)
        at += len(t)
    if sum(same) < MIN_SAME * len(b):
        # The second reading is another line, or nothing (a crop the reader
        # could make no line of): it says nothing about these words. The
        # sixth item is None, so the line is not read a third time.
        other = [None] * len(stored)
    ln["words"] = [[*w[:5], o] if len(w) > 4 else [*w[:4], None, o] for w, o in zip(stored, other)]
    return sum(o or 0 for o in other)


def apply(im, segs: list[dict], model: str, tessdata=None, hebrew: bool = True) -> int:
    """Read the doubted lines of a page again (module text) and score the
    page's words anew. IM: the page image the boxes are in. Returns the
    lines read; 0 when there is nothing to read, the trained rule is not
    at hand, or the step is off."""
    if not ON or not hebrew:
        return 0
    from . import lexicon
    if not doubt.trained(hebrew, lexicon.load()):
        return 0
    lines = lines_to_read(segs)
    if not lines:
        return 0
    from . import combine, rashi
    raw = rashi._read_raw(im, lines, tessdata, workers=1, model=model)
    for ln, w in zip(lines, raw):
        mark(ln, [x["s"] for x in combine.words_of(w, None, None)])
    doubt.annotate(segs, hebrew)
    return len(lines)
