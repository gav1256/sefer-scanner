"""Correct lines that read as a known text: a Chumash's verses and Targum
Onkelos, a siddur's Psalms, any verse a page prints whole.

Old pointed prints are the hardest pages for the readers: small type with
vowel points under every letter (a Chumash of Amsterdam 1682 reads with
about 16% of its letters wrong). But much of such a page is the text of
Tanakh, which is known letter for letter. So each line is looked up in
data/known-texts.tsv.gz (Tanakh with nikkud, public domain; Targum Onkelos
on the Torah; built by tools/build_known.py):

1. Pairs of neighbouring words of the line vote for a place in the known
   text (two votes for one place at least).
2. The line is aligned there, word by word (a word read as two, or two read
   as one, are allowed; short words the text lacks, like verse numbers, are
   kept as printed).
3. Only when the WHOLE line aligns, with few letters to change (MAX_COST of
   its letters), it takes the known words: pointed when the line was read
   pointed, letters only when not. A line that only quotes part of a verse
   among other words (a commentary, the Gemara) costs too much and is left
   as read.

God's name as printed (יי, ה', אלקים) is kept as printed. Each corrected
line records its place ("known": "Genesis 12:3").
"""
from __future__ import annotations

import gzip
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from .layout import join_lines
from . import fileio
from . import lexicon

DATA = Path(__file__).resolve().parent / "data" / "known-texts.tsv.gz"
MAX_COST = 0.3          # letters to change, as a share of the line's letters
MIN_UNITS = 3           # words a line needs (fewer match anywhere)
MIN_LETTERS = 10
MIN_VOTES = 2
PAGE_SHARE = 0.4        # share of a page's lines found before its unpointed lines are corrected
_POINTED = re.compile("[\u05b0-\u05bc]")
_POINTS = re.compile("[֑-ׇ]")
_FINAL = str.maketrans("ךםןףץ", "כמנפצ")
NAMES = {"יי", "ה", "יהוה", "ד", "יקוק", "הוי"}


def _letters(t: str) -> str:
    return re.sub("[^א-ת]", "", _POINTS.sub("", t))


@lru_cache(maxsize=1)
def _corpus():
    """(units, index): units = [(letters, pointed, ref, maqaf_after)],
    index = {(letters, letters): [position]} of neighbouring words."""
    if not DATA.exists():
        return [], {}
    units = []
    with gzip.open(DATA, "rt", encoding="utf-8") as f:
        for row in f:
            ref, _, text = row.rstrip("\n").partition("\t")
            for tok in text.split():
                parts = tok.split("־")
                for k, p in enumerate(parts):
                    le = _letters(p)
                    if le:
                        units.append((le, p, ref, k < len(parts) - 1))
    index = defaultdict(list)
    for i in range(len(units) - 1):
        index[(units[i][0].translate(_FINAL), units[i + 1][0].translate(_FINAL))].append(i)
    return units, index


def _lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _plene(o: str, r: str) -> bool:
    """o and r differ only in the vowel letters ו and י (נבילה, נבלה): the
    print's own spelling, as books quote verses spelled out."""
    a, b = o.replace("ו", "").replace("י", ""), r.replace("ו", "").replace("י", "")
    return o != r and a == b and len(a) >= 2 and abs(len(o) - len(r)) <= 2


def _sub(o: str, r: str, own: bool = False) -> float:
    """Letters to change to make OCR word o the known word r (inf: o is a
    word of its own, not a misread of r)."""
    if r == "יהוה" and o in NAMES:
        return 0
    if "ק" in o and o.replace("ק", "ה") == r and "אלה" in r:     # אלקים printed for אלהים
        return 0
    if own and _plene(o, r) and (lexicon.load() or {}).get(o, 0) >= lexicon.MIN_COUNT:
        return 0
    d = _lev(o.translate(_FINAL), r.translate(_FINAL))
    if d >= 2:
        lex = lexicon.load() or {}
        if lex.get(o, 0) >= lexicon.MIN_COUNT:
            # a real word two letters off (רבא, ויבא): the line says
            # something else here
            return float("inf")
    return d


def _close(cost: float, r: str) -> bool:
    """A misread of word r, not another word: few letters changed."""
    n = len(r)
    return cost <= (1 if n <= 3 else 2 if n <= 6 else max(2, 0.34 * n))


def _align(ocr: list[str], ref: list[str], loose: bool = False, own: bool = False):
    """Semi-global word alignment of the OCR words to a stretch of ref:
    (cost, ops) with ops [(kind, i_ocr, j_ref)]: "s" o->r, "g" o->r+r
    (glued), "p" o+o->r (split), "x" o kept (not in ref), "i" r inserted."""
    n, m = len(ocr), len(ref)
    INF = float("inf")
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    for j in range(m + 1):
        D[0][j] = 0          # free start in ref
    for i in range(n + 1):
        for j in range(m + 1):
            d = D[i][j]
            if d == INF:
                continue
            # every step must be a misread of the known words (_close): a
            # different word (פוטיפר for המצרי) is no misread, and the line
            # is then not the known text
            if i < n and j < m:
                e = _sub(ocr[i], ref[j], own)
                c = d + e
                if _close(e, ref[j]) and c < D[i + 1][j + 1]:
                    D[i + 1][j + 1], B[i + 1][j + 1] = c, ("s", i, j)
            if i < n and j + 1 < m:
                e = _sub(ocr[i], ref[j] + ref[j + 1])
                c = d + e
                if _close(e, ref[j] + ref[j + 1]) and c < D[i + 1][j + 2]:
                    D[i + 1][j + 2], B[i + 1][j + 2] = c, ("g", i, j)
            if i + 1 < n and j < m:
                e = _sub(ocr[i] + ocr[i + 1], ref[j])
                c = d + e
                if _close(e, ref[j]) and c < D[i + 2][j + 1]:
                    D[i + 2][j + 1], B[i + 2][j + 1] = c, ("p", i, j)
            if i < n and (len(ocr[i]) <= 2 or loose):
                # a short word the text lacks (a verse number): kept; when the
                # place is known from the lines around, any word (a crumb, a
                # word of the commentary run into the line)
                c = d + (0.5 if len(ocr[i]) <= 2 else 1) * len(ocr[i])
                if c < D[i + 1][j]:
                    D[i + 1][j], B[i + 1][j] = c, ("x", i, j)
            if j < m and 0 < i < n and len(ref[j]) <= 3:
                # a short word the reading lost
                c = d + len(ref[j])
                if c < D[i][j + 1]:
                    D[i][j + 1], B[i][j + 1] = c, ("i", i, j)
    j = min(range(m + 1), key=lambda j: D[n][j])
    if D[n][j] == float("inf"):
        return float("inf"), []
    cost, ops, i = D[n][j], [], n
    while i > 0:
        op = B[i][j]
        ops.append(op)
        k = op[0]
        i -= {"s": 1, "g": 1, "p": 2, "x": 1, "i": 0}[k]
        j -= {"s": 1, "g": 2, "p": 1, "x": 0, "i": 1}[k]
    return cost, ops[::-1]


def match_line(text: str, anchor: int | None = None, own: bool = True):
    """(new text, ref, first, last) for a line that reads as a known text
    (first and last: its place in the known text), else None. ANCHOR: where
    the line should start, from its neighbours (the line before ends just
    before it): then no votes are needed, and words the text lacks may stay
    in the line (most of its letters must still be the known words). OWN:
    a word of the list spelled with more or fewer ו/י than the known text
    is the print's own spelling and stays (a quoted verse); else (a page of
    the text itself) the known spelling is taken."""
    units, index = _corpus()
    if not units:
        return None
    parts = [(m.group(1), m.group(2)) for m in re.finditer(r"([^\s\u05be-]+)([\u05be-]?)", text)]
    toks = [t for t, _ in parts]
    joined = [bool(j) for _, j in parts]      # a maqaf after the word
    ocr = [_letters(t) for t in toks]
    keep = [i for i, o in enumerate(ocr) if o]
    ocr_l = [ocr[i] for i in keep]
    letters = sum(map(len, ocr_l))
    if len(ocr_l) < MIN_UNITS or letters < MIN_LETTERS:
        return None
    votes = Counter()
    for i in range(len(ocr_l) - 1):
        for p in index.get((ocr_l[i].translate(_FINAL), ocr_l[i + 1].translate(_FINAL)), ())[:200]:
            votes[p - i] += 1
    best = None
    starts = [st for st, v in votes.most_common(5) if v >= MIN_VOTES]
    for start in starts + ([anchor] if anchor is not None else []):
        loose = start == anchor
        lo, hi = max(0, start - (4 if loose else 3)), min(len(units), start + len(ocr_l) + (8 if loose else 6))
        ref = [u[0] for u in units[lo:hi]]
        cost, ops = _align(ocr_l, ref, loose, own)
        if not ops:
            continue
        if loose:
            kept = sum(len(ocr_l[i]) for k, i, j in ops if k == "x")
            if kept > 0.4 * letters:
                continue
        if best is None or cost < best[0]:
            best = (cost, ops, lo)
    if best is None or best[0] > MAX_COST * letters:
        return None
    cost, ops, lo = best
    js = [j for k, i, j in ops if k != "x"]
    if not js:
        return None
    first = lo + min(js)
    last = lo + max(j + (1 if k == "g" else 0) for k, i, j in ops if k != "x")
    # one book (a line does not run from Malachi into Psalms)
    books = {units[lo + j][2].rsplit(" ", 1)[0] for k, i, j in ops if k != "x"}
    if len(books) != 1:
        return None
    pointed = bool(re.search("[ְ-ּ]", text))
    out, refs = [], []

    def word(j, i=None):
        u = units[lo + j]
        refs.append(u[2])
        w = u[1].rstrip(":") if pointed else u[0]
        # sof pasuq only where the page prints one
        if u[1].endswith(":") and i is not None and toks[keep[i]].rstrip().endswith(":"):
            w += ":"
        return w + ("־" if u[3] and pointed else " ")
    for k, i, j in ops:
        if k == "x":
            out.append(toks[keep[i]] + ("\u05be" if joined[keep[i]] and pointed else " "))
        elif k == "i":
            out.append(word(j))
        elif k == "s" and (units[lo + j][0] == "יהוה" or
                           own and _plene(ocr_l[i], units[lo + j][0]) and _sub(ocr_l[i], units[lo + j][0], True) == 0 or
                           own and not pointed and ocr_l[i] == units[lo + j][0] or
                           "ק" in ocr_l[i] and ocr_l[i].replace("ק", "ה") == units[lo + j][0]):
            refs.append(units[lo + j][2])
            # God's name, and the print's own spelling and points, as printed
            out.append(toks[keep[i]] + ("\u05be" if joined[keep[i]] and pointed else " "))
        elif k == "s":
            out.append(word(j, i))
        elif k == "g":
            out.append(word(j))
            out.append(word(j + 1, i))
        elif k == "p":
            out.append(word(j, i + 1))
    new = "".join(out).replace("־ ", "־").strip().rstrip("־")
    if not refs:
        return None
    tail = re.search(r"[.,;:]+$", text.strip())
    if tail and not new.endswith(tail.group(0)):
        new = new.rstrip(":") + tail.group(0)
    return new, refs[0] if refs[0] == refs[-1] else f"{refs[0]}-{refs[-1].split()[-1]}", first, last


def _find(segs: list[dict], own: bool) -> dict:
    """{(segment, line): match_line(...)} for one page's lines."""
    found = {}
    for si, s in enumerate(segs):
        for li, ln in enumerate(s["lines"]):
            t = ln.get("text") or ""
            if t and not ln.get("known"):
                got = match_line(t, own=own)
                if got:
                    found[si, li] = got
    # lines between found ones: their place follows from the line before
    # (or after) in reading order, often in the block before or after
    order = [(si, li) for si, s in enumerate(segs) for li in range(len(s["lines"]))]
    for _ in range(2):
        for k, (si, li) in enumerate(order):
            ln = segs[si]["lines"][li]
            t = ln.get("text") or ""
            if (si, li) in found or not t or ln.get("known"):
                continue
            got = None
            if k > 0 and order[k - 1] in found:
                got = match_line(t, found[order[k - 1]][3] + 1, own)
            if not got and k + 1 < len(order) and order[k + 1] in found:
                nxt = found[order[k + 1]][2]
                got = match_line(t, max(0, nxt - len(t.split()) - 1), own)
                if got and got[3] >= nxt:
                    got = None
            if got:
                found[si, li] = got
    return found


def fix_layouts(layouts: list[Path]) -> int:
    """Correct the lines of a book's pages that read as a known text (see
    the module docstring). Returns the number of lines changed; the layouts
    are rewritten."""
    if not DATA.exists():
        return 0
    changed = 0
    for lp in layouts:
        lay = json.loads(lp.read_text(encoding="utf-8"))
        if lay.get("extractor") != 3:
            continue
        n = 0
        # a box whose text a person typed (fixed_by) is left as they left it
        segs = [s for s in lay["segments"] if s.get("role") not in ("head", "foot", "pageno")
                and not s.get("fixed_by")]
        found = _find(segs, own=True)
        # a line without vowel points is corrected only on a page of the
        # known text (a Tanakh, Tehillim printed plain): elsewhere it quotes
        # a verse in its own spelling and words (the Gemara, a commentary).
        # On such a page the known spelling is taken throughout
        long_lines = sum(1 for s in segs for ln in s["lines"] if len((ln.get("text") or "").split()) >= MIN_UNITS)
        if len(found) >= max(3, PAGE_SHARE * long_lines):
            found = _find(segs, own=False)
        else:
            found = {k: v for k, v in found.items() if _POINTED.search(segs[k[0]]["lines"][k[1]]["text"])}
        for (si, li), got in found.items():
            ln = segs[si]["lines"][li]
            if got[0] != ln["text"]:
                ln["text"], ln["known"] = got[0], got[1]
                segs[si]["_hit"] = True
                n += 1
        for s in segs:
            if s.pop("_hit", False):
                s["text"] = join_lines(ln["text"] for ln in s["lines"] if ln.get("text"))
        if n:
            fileio.write_json(lp, lay)
            changed += n
    if changed:
        print(f"known texts (Tanakh, Onkelos): {changed} lines corrected", flush=True)
    return changed
