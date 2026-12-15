"""How much to doubt each word OCR read: one score, 0 (sure) to 100.

The hand limits of rescan.unclear_words (confidence under 20; under 80 for
a word the word list lacks; limits of their own for lines a line reader
read) are replaced by a small logistic rule per reader, trained on words
whose truth is known (tools/train_doubt.py: Dicta's expert transcriptions
and the Vilna Talmud for the line readers, synthetic pages clean and worn
for the page reader; held out by page). What it looks at:

* the reader's confidence in the word, and how it stands against the
  other words of its line and of its page (a book read unsurely all
  through is not all doubtful);
* the word list: how common the word is, or that it is not there;
* the word itself: an abbreviation (the word list cannot vouch for רש"י),
  its length, stray characters, its place in the line, the width of its
  box for its letters (two words read as one, one as two);
* a second reading, where there is one (reread.py: a line of the page
  reader that holds a doubted word is read once more on its own): the
  word came out otherwise, or the same.

The score is the chance, in percent, that the word is wrong, as far as
the training pages go. Pure numpy; the coefficients are in
data/doubt.json. Nothing here reads an image.

    from sefer_ocr import doubt
    doubt.annotate(segments, hebrew=True)     # each stored word gets a fifth item: its doubt
    doubt.line(ln, ws, lex, hebrew, page)     # the same for one line's line_words(), as it reads now
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import layout as L
from . import lexicon

DATA = Path(__file__).with_name("data") / "doubt.json"
_HEB = re.compile("[א-ת]")
_QUOTES = re.compile("[\"'׳״“”]")
_NIQQUD = re.compile("[֑-ׇ]")
_EDGE = "()[],.;:!?-–—־"
NAMES = ["bias", "conf", "under90", "under60", "under30", "line", "below_line", "page", "neighbours",
         "unknown", "unknown_low", "common", "abbrev", "short", "long", "stray", "first", "last",
         "wide", "narrow", "not_hebrew", "likelier_near", "abbrev_unsure", "near_low", "unknown_below_page",
         "reads_otherwise", "reads_same"]
REREAD_FROM = 3       # a page-reader line holding a word of this much doubt is read once more (reread.py)


@lru_cache(maxsize=1)
def model() -> dict | None:
    """{"page": {"w": [...]}, "line": {...}, "limit": {...}} or None when the file is missing."""
    try:
        return json.loads(DATA.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def reader(ln: dict) -> str:
    """Which rule a line's words go by: "line" for a line reader's own
    confidences (DictaRashi, a tuned reader, a Talmud page's merged
    reading), "page" for the page reader's."""
    return "line" if ln.get("ocr") else "page"


def page_level(segs: list[dict]) -> float | None:
    """The usual word confidence of the page (median over its text lines)."""
    cs = [w[3] for sg in segs if sg.get("kind") != "keep" for ln in sg.get("lines", [])
          for w in ln.get("words") or [] if w[3] is not None]
    return float(np.median(cs)) if len(cs) >= 20 else None


def features(ws: list[dict], lex: dict | None, hebrew: bool, page: float | None) -> np.ndarray:
    """One row per word of a line (layout.line_words). Words without a
    confidence get a row too (it is not used)."""
    cs = [w["conf"] for w in ws if w["conf"] is not None]
    med = float(np.median(cs)) if cs else 90.0
    page = med if page is None else page
    per = [(w["x1"] - w["x0"]) / max(1, len(w["text"])) for w in ws if w.get("x0") is not None and w["text"]]
    per_med = float(np.median(per)) if len(per) >= 3 else None
    X = np.zeros((len(ws), len(NAMES)))
    for i, w in enumerate(ws):
        c = (w["conf"] if w["conf"] is not None else med) / 100.0
        t = _NIQQUD.sub("", w["text"])
        core = t.strip(_EDGE + "\"'׳״“”")
        letters = sum(ch.isalpha() for ch in core)
        heb = bool(_HEB.search(core))
        abbrev = bool(_QUOTES.search(t.strip(_EDGE)[1:-1])) or t.strip(_EDGE).endswith(("'", "׳"))
        count = None
        if hebrew and lex and heb and not abbrev and re.fullmatch("[א-ת]{2,}", core):
            count = lex.get(core, 0)
        near = [ws[j]["conf"] for j in (i - 1, i + 1) if 0 <= j < len(ws) and ws[j]["conf"] is not None]
        x = X[i]
        x[0] = 1.0
        x[1] = 1.0 - c
        x[2] = max(0.0, 0.9 - c)
        x[3] = max(0.0, 0.6 - c)
        x[4] = max(0.0, 0.3 - c)
        x[5] = 1.0 - med / 100.0
        x[6] = max(0.0, med / 100.0 - c)
        x[7] = 1.0 - page / 100.0
        x[8] = 1.0 - (min(near) / 100.0 if near else med / 100.0)
        # The word list counts only as far as the reader was unsure: a book's own words
        # that the list lacks (Yiddish, names) are read surely, and the pages with truth
        # have too few of those to teach it.
        unsure = min(1.0, max(0.0, (0.95 - c) / 0.35))
        unknown = count is not None and count < lexicon.MIN_COUNT
        x[9] = unsure if unknown else 0.0
        x[10] = (1.0 - c) if unknown else 0.0
        x[11] = unsure * (min(math.log10(1 + count), 5.0) / 5.0 if count is not None else 0.5)
        x[12] = float(abbrev)
        x[13] = float(letters <= 2)
        x[14] = float(letters >= 7)
        x[15] = float(bool(re.search(r"[^\w\s]", core)) and not abbrev or bool(re.search(r"\d", core)) and heb)
        x[16] = float(i == 0)
        x[17] = float(i == len(ws) - 1)
        if per_med and w.get("x0") is not None and t:
            r = (w["x1"] - w["x0"]) / max(1, len(t)) / per_med
            x[18] = min(1.0, max(0.0, r - 1.3))
            x[19] = min(1.0, max(0.0, 0.75 - r) * 2)
        x[20] = float(hebrew and not heb)
        x[22] = (1.0 - c) if abbrev else 0.0
        if count is not None and unsure > 0:
            near = max(0.0, math.log10(1 + _near(core, lex)) - math.log10(1 + count) - 1.0) / 4.0
            x[21] = near * unsure
            x[23] = near * (1.0 - c)
        x[24] = min(1.0, 4.0 * max(0.0, page / 100.0 - c)) if unknown else 0.0
        # the line read once more on its own (reread.py): 1 otherwise, 0 the same, None not read again
        other = w.get("other")
        x[25] = float(other == 1)
        x[26] = float(other == 0)
    return X


_LETTERS = "אבגדהוזחטיכלמנסעפצקרשתךםןףץ"


def _near(word: str, lex: dict) -> int:
    """The count of the commonest word one letter away (one letter changed,
    dropped or added): the word OCR may have misread this one from."""
    best = 0
    get = lex.get
    for i in range(len(word) + 1):
        a, b = word[:i], word[i:]
        if b:
            v = get(a + b[1:], 0)
            if v > best:
                best = v
        for ch in _LETTERS:
            v = get(a + ch + b, 0)
            if v > best:
                best = v
            if b and ch != b[0]:
                v = get(a + ch + b[1:], 0)
                if v > best:
                    best = v
    return best


PLAIN_LIMIT = 30.0     # without a word list (not Hebrew): confidence under 20, as before


def trained(hebrew: bool, lex: dict | None) -> bool:
    """The trained rules are for Hebrew read with the word list at hand;
    other text goes by confidence alone (no words with truth to learn from)."""
    return bool(hebrew and lex and model())


def line(ln: dict, ws: list[dict] | None, lex: dict | None, hebrew: bool, page: float | None = None) -> list[float | None]:
    """The doubt (0-100) of each word of line_words(ln); None for a word
    with no confidence (put there by something surer than OCR). page: the
    page's usual word confidence (page_level)."""
    if not ws:
        return []
    if not trained(hebrew, lex):
        return [None if x["conf"] is None else round(min(100.0, max(0.0, 69.9 - 2.0 * x["conf"])), 1) for x in ws]
    w = np.asarray(model()[reader(ln)]["w"], float)
    X = features(ws, lex, hebrew, page)
    z = X[:, :len(w)] @ w[:X.shape[1]]      # (a rule stored before a feature was added does not know it)
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    return [round(100 * float(v), 1) if x["conf"] is not None else None for v, x in zip(p, ws)]


def limit(ln: dict, hebrew: bool = True, lex: dict | None = None) -> float:
    """The doubt from which a word of this line is listed as unclear."""
    if not trained(hebrew, lex):
        return PLAIN_LIMIT
    return float(model()["limit"][reader(ln)])


def annotate(segs: list[dict], hebrew: bool, lex: dict | None = None) -> int:
    """End of the page analysis: each stored word of each line ("words":
    [text, x0, x1, confidence]) gets its doubt as a fifth item, a whole
    number 0-100 (None where it has no confidence). A sixth item, where
    there is one (reread.py: 1 the line read again has the word otherwise,
    0 the same), is used and kept. Returns the words scored."""
    lex = lexicon.load() if lex is None and hebrew else lex
    page = page_level(segs)
    n = 0
    for sg in segs:
        if sg.get("kind") == "keep":
            continue
        for ln in sg.get("lines", []):
            stored = ln.get("words")
            if not stored:
                continue
            ws = [{"text": w[0], "x0": w[1], "x1": w[2], "conf": w[3], "other": w[5] if len(w) > 5 else None}
                  for w in stored]
            ds = line(ln, ws, lex, hebrew, page)
            ln["words"] = [[*w[:4], None if d is None else int(round(d)), *w[5:6]] for w, d in zip(stored, ds)]
            n += sum(d is not None for d in ds)
    return n


# ------------------------------------------------- the person's own word fixes
# A word the person settled is a label: typed anew, OCR had it wrong; "right
# as read", OCR had it right. fix_labels() gathers them with what the reader
# had made of each word, and score_fixes() says how the doubt stood against
# them in this book. That is all that is done with them here.
#
# Moving a book's limits by them was written and measured (round 8) and is
# NOT done. The rule tried: raise a reader's limit by 5 while the band of
# doubt above it holds 8 labels of which at most 1 in 5 was wrong; lower it
# while the band under it is half wrong. A person was played on Dicta's
# Rashi pages, the Vilna pages and worn synthetic pages (the 12 listed words
# of every other page labelled by the truth; the limits then judged on the
# pages left). The limit moved twice, both times up on "0 of 8" and "0 of
# 12 wrong at 20-25", and on the held-out pages that band was 3 of 9 and 39
# of 91 wrong: of the words a person would then no longer be shown, 3 of 5
# and 2 of 6 were real errors. The labels are not a fair sample: a word
# of low doubt is listed only on a page with few doubtful words (12 a page
# are shown), which is a clean page, where it is right. A few dozen labels
# of that kind cannot carry a limit, so the trained limits stay; the labels
# are worth more pooled over books as truth for tools/train_doubt.py.
BAND = 5.0               # score_fixes counts by bands of this much doubt


def _person(by: str) -> bool | None:
    """Who settled a word, from its "by": True typed by a person, False a
    person said it is right as read, None anything else (another reader)."""
    by = (by or "").strip().lower()
    if by.startswith("typed"):
        return True
    if by.startswith(("right as read", "checked")):
        return False
    return None


def fix_labels(work) -> list[dict]:
    """The words of a work folder a person settled (layout "word_fixes",
    put there by rescan.set_word and kept over a new reading by
    rescan.carry_fixes), each with what the reader had made of it:
    {"key", "seg", "line", "reader" ("page"/"line"), "was" (as OCR read
    it), "text" (as settled), "wrong", "conf", "doubt", "by"}. Words another
    reader settled, words with no stored confidence and words whose
    letters did not change though the person typed (a stop, a quote mark)
    are left out: the rule is about letters. The last fix of a word counts."""
    lex = lexicon.load()
    out = []
    for lp in sorted((Path(work) / "layout").glob("*.json")):
        try:
            lay = json.loads(lp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        segs = lay.get("segments")
        if lay.get("extractor") != 3 or not isinstance(segs, list):
            continue
        page = page_level(segs)
        for sg in segs:
            for li, ln in enumerate(sg.get("lines", [])):
                stored = ln.get("words")
                if not ln.get("word_fixes") or not stored:
                    continue
                ws = [{"text": w[0], "x0": w[1], "x1": w[2], "conf": w[3]} for w in stored]
                ds = line(ln, ws, lex, True, page)
                last: dict[int, dict] = {}
                for f in ln["word_fixes"]:
                    hit = [i for i, w in enumerate(ws) if min(w["x1"], f["x1"]) - max(w["x0"], f["x0"])
                           > 0.5 * min(w["x1"] - w["x0"], f["x1"] - f["x0"])]
                    if len(hit) == 1:
                        last[hit[0]] = f
                for i, f in last.items():
                    who = _person(f.get("by", ""))
                    was, text = ws[i]["text"], f.get("text") or ""
                    same = L._letters_of(_NIQQUD.sub("", was)) == L._letters_of(_NIQQUD.sub("", text))
                    if who is None or ws[i]["conf"] is None or ds[i] is None or (who and same) or (not who and not same):
                        continue
                    out.append({"key": lp.stem, "seg": sg.get("id"), "line": li, "reader": reader(ln), "was": was,
                                "text": text, "wrong": bool(who), "conf": ws[i]["conf"], "doubt": ds[i],
                                "by": f.get("by", "")})
    return out


def _auc(scores: list[float], wrong: list[bool]) -> float | None:
    """The chance that a wrong word has the higher score than a right one."""
    pos = [s for s, w in zip(scores, wrong) if w]
    neg = [s for s, w in zip(scores, wrong) if not w]
    if len(pos) < 5 or len(neg) < 5:
        return None
    return round(sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg)), 3)


def score_fixes(work, labels: list[dict] | None = None) -> dict:
    """How each reader's doubt stood against the person's fixes in this
    book: per reader ("page": the page reader, "line": a line reader)
    {"labels", "wrong", "listed": [labels at or above the limit, wrong
    among them] (how often a listed word really was wrong), "bands":
    [[from, to, labels, wrong], ...] by BAND of doubt, "auc_doubt",
    "auc_conf" (how well doubt, and plain confidence, put the wrong words
    first; None under 5 of each kind), "limit": the limit in force}.
    Nothing is written and no limit is moved (see above for why)."""
    labels = fix_labels(work) if labels is None else labels
    base = (model() or {}).get("limit", {})
    out = {}
    for r in ("page", "line"):
        mine = [x for x in labels if x["reader"] == r]
        lim = float(base.get(r, PLAIN_LIMIT))
        bands = []
        for lo in np.arange(0.0, 100.0, BAND):
            b = [x for x in mine if lo <= x["doubt"] < lo + BAND or (lo + BAND >= 100 and x["doubt"] >= 100)]
            if b:
                bands.append([float(lo), float(lo + BAND), len(b), sum(x["wrong"] for x in b)])
        over = [x for x in mine if x["doubt"] >= lim]
        out[r] = {"labels": len(mine), "wrong": sum(x["wrong"] for x in mine),
                  "listed": [len(over), sum(x["wrong"] for x in over)], "bands": bands,
                  "auc_doubt": _auc([x["doubt"] for x in mine], [x["wrong"] for x in mine]),
                  "auc_conf": _auc([-x["conf"] for x in mine], [x["wrong"] for x in mine]),
                  "limit": lim}
    return out
