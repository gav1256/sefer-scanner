"""Line a scanned book up with its typed text, and learn the printer's type
from it.

A folder of typed texts (Otzaria's library, or any folder of .txt files;
SEFER_OCR_LIBRARY or --library names it) is only read, never written to,
and no text of it is kept in the layouts beyond the letters this module
puts right. Three steps:

1. Which texts (identify). Runs of three words of the scanned book are
   looked up in an index of the whole library (index(), built once, kept in
   the cache folder: one run in SAMPLE, those in more than COMMON files left
   out, since they are quotations). A page of commentaries finds several
   texts: the Rambam and each commentary on it.
2. Where (match). Each line's pairs of neighbouring words vote for a place
   in those texts, and its letters are aligned there. A line belongs to the
   text it needs the fewest letters changed for, MAX_DIFF of them at most.
3. What the reader confuses (learn_pairs). Over all the matched lines: how
   often a letter read as A is B in the typed text. A pair that goes one way
   all through the book is the typeface, not the edition.

The typed text is a witness, not a replacement: editions differ. So

* a matched line takes a letter from the typed text only where the two
  differ by such a confusion of this typeface, and only when that makes the
  whole word the typed one. Spelling (ו, י), other words, abbreviations and
  words left out or added stay as read;
* a line with no typed text (a margin note, another commentary) is put right
  from the same pairs and the word list, as adapt.fix_strong does;
* adapt.tune learns the typeface from matched lines (labels()) and not only
  from lines whose every word is in the word list.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import fileio
from . import lexicon
from .layout import join_lines

SAMPLE = 32             # one run of three words in this many is kept in the index
COMMON = 8              # a run in more files than this is a quotation
MIN_RUNS = 4            # sampled runs a text must share with the book ...
MIN_SHARE = 0.03        # ... and the share of the best text's runs
MAX_TEXTS = 12
MAX_DIFF = 0.25         # letters that differ, as a share of a matched line's letters
MIN_LETTERS = 12        # letters a line needs to be placed
PLACES = 4              # places tried for a line in one text
PAIR_COUNT = 6          # times a confusion must be seen ...
PAIR_RATE = 0.01        # ... and the share of the letter's readings
KNOWN_RATE = 0.03       # rate from which a word of the list is changed too
LABEL_DIFF = 0.2        # a line further than this from its text is not learned from
MIN_LABELS = 60         # lines from which a typeface is tuned on matched lines
SKIP_DIRS = {".git", "links", "סקריפטים", "books lists"}

_TAG = re.compile("<[^>]*>")
_DROP = re.compile("[\u0591-\u05bd\u05bf-\u05c7\"'\u05f3\u05f4\u201c\u201d]")
_HEB = re.compile("[א-ת]+")
_ABBREV = re.compile("[\"'\u05f3\u05f4\u201c\u201d]")
_POINT = re.compile("[\u05b0-\u05bc\u05c1\u05c2]")
# God's name is printed in many ways (אלדים, אלקים, ה', יי, יקוק): the print's
# own way stays, whatever the typed text has
_NAME = re.compile("[ובכלמהש]{0,3}(?:יהוה|יקוק|ידוד|הוי|יי|ה|ד|אל[הקד](?:י[םךנוהיכ]{0,3}|[םיא])?|אלו[הקד][א-ת]{0,3}|שדי|אדני)")


def folder(path: str | Path | None = None) -> Path | None:
    """The library's folder (PATH, else SEFER_OCR_LIBRARY), if it is there."""
    p = path or os.environ.get("SEFER_OCR_LIBRARY")
    if not p or str(p) == "off":
        return None
    p = Path(p)
    return p if p.is_dir() else None


def words(text: str) -> list[str]:
    return _HEB.findall(_DROP.sub("", _TAG.sub(" ", text)))


# 1. which texts ------------------------------------------------------------

def _runs(ws: list[str]) -> np.ndarray:
    """The sampled hashes of WS's runs of three words, each once."""
    if len(ws) < 3:
        return np.zeros(0, np.uint64)
    ids: dict[str, int] = {}
    for w in set(ws):
        ids[w] = zlib.crc32(w.encode("utf-8"))
    a = np.fromiter((ids[w] for w in ws), np.uint64, len(ws))
    h = a[:-2] * np.uint64(0x9E3779B97F4A7C15) ^ a[1:-1] * np.uint64(0xC2B2AE3D27D4EB4F) ^ a[2:]
    h = (h ^ (h >> np.uint64(29))) * np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(32)
    return np.unique(h[h % np.uint64(SAMPLE) == 0])


def _file_runs(p: str) -> np.ndarray:
    try:
        return _runs(words(Path(p).read_text(encoding="utf-8", errors="ignore")))
    except OSError:
        return np.zeros(0, np.uint64)


def _files(lib: Path) -> tuple[list[str], str]:
    """The library's texts, and a stamp that changes when they do."""
    out, sig = [], hashlib.sha1(f"{SAMPLE} {COMMON}".encode())
    for d, dirs, names in os.walk(lib):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        for n in sorted(names):
            if n.endswith(".txt"):
                p = os.path.join(d, n)
                try:
                    size = os.path.getsize(p)
                except OSError:
                    continue
                rel = os.path.relpath(p, lib)
                out.append(rel)
                sig.update(f"{rel}\t{size}\n".encode("utf-8", "surrogatepass"))
    return out, sig.hexdigest()[:16]


def index(lib: Path, workers: int | None = None):
    """(files, hashes, file numbers): the library's sampled runs in order of
    hash. Read from the cache folder; built the first time (minutes)."""
    from .rashi import cache_dir
    files, sig = _files(lib)
    f = cache_dir().parent / "library" / f"{sig}.npz"
    if f.is_file():
        with np.load(f) as z:
            return files, z["h"], z["i"]
    print(f"indexing the library ({len(files)} texts; once)", flush=True)
    paths = [str(lib / x) for x in files]
    workers = workers or max(1, min(4, (os.cpu_count() or 2) - 1))
    if workers > 1 and len(files) > 200:
        with ProcessPoolExecutor(workers) as ex:
            runs = list(ex.map(_file_runs, paths, chunksize=16))
    else:
        runs = [_file_runs(p) for p in paths]
    h = np.concatenate(runs) if runs else np.zeros(0, np.uint64)
    i = np.repeat(np.arange(len(runs), dtype=np.int32), [len(r) for r in runs])
    order = np.argsort(h, kind="stable")
    h, i = h[order], i[order]
    if len(h):
        _, inv, cnt = np.unique(h, return_inverse=True, return_counts=True)
        keep = cnt[inv] <= COMMON
        h, i = h[keep], i[keep]
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, h=h, i=i)
    os.replace(tmp, f)
    return files, h, i


def identify(ws: list[str], lib: Path) -> list[tuple[str, int]]:
    """The library's texts the book prints: [(file, runs shared)], the
    fullest first. A text whose runs others before it already explain (the
    same book from another source) is left out."""
    files, h, i = index(lib)
    q = _runs(ws)
    lo, hi = np.searchsorted(h, q), np.searchsorted(h, q, side="right")
    shares: dict[int, set] = defaultdict(set)
    for k in np.nonzero(hi > lo)[0]:
        for n in i[lo[k]:hi[k]]:
            shares[int(n)].add(int(k))
    out, best = [], 0
    while shares and len(out) < MAX_TEXTS:
        n = max(shares, key=lambda x: (len(shares[x]), -x))
        got = shares.pop(n)
        best = best or len(got)
        if len(got) < max(MIN_RUNS, MIN_SHARE * best):
            break
        out.append((files[n], len(got)))
        for m in list(shares):
            shares[m] -= got
            if len(shares[m]) < MIN_RUNS:
                del shares[m]
    return out


# 2. where ------------------------------------------------------------------

def _nearest(q: str, t: str) -> tuple[int, int]:
    """(letters to change, end) of the stretch of T nearest to Q (Myers'
    bit-parallel edit distance, free at both ends of T)."""
    m = len(q)
    peq: dict[str, int] = {}
    for k, c in enumerate(q):
        peq[c] = peq.get(c, 0) | 1 << k
    mask, top = (1 << m) - 1, 1 << (m - 1)
    pv, mv, score = mask, 0, m
    best, end = m, 0
    for j, c in enumerate(t, 1):
        eq = peq.get(c, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | ~(xh | pv) & mask
        mh = pv & xh
        if ph & top:
            score += 1
        elif mh & top:
            score -= 1
        ph = ph << 1 & mask
        mh = mh << 1 & mask
        pv = mh | ~(xv | ph) & mask
        mv = ph & xv
        if score < best:
            best, end = score, j
    return best, end


def _ops(q: str, t: str) -> list[tuple[str, int, int]]:
    """The letters of Q against T, which ends where Q does (free start in
    T): [(kind, i, j)], kind "=" same, "s" another letter, "-" a letter of Q
    that T lacks, "+" a letter of T that Q lacks (before Q's letter i)."""
    n, m = len(q), len(t)
    D = [[0] * (m + 1)]
    for i in range(1, n + 1):
        prev, row, a = D[-1], [i], q[i - 1]
        for j in range(1, m + 1):
            row.append(min(prev[j - 1] + (a != t[j - 1]), prev[j] + 1, row[j - 1] + 1))
        D.append(row)
    i, j, out = n, m, []
    while i:
        if j and D[i][j] == D[i - 1][j - 1] + (q[i - 1] != t[j - 1]):
            i, j = i - 1, j - 1
            out.append(("=" if q[i] == t[j] else "s", i, j))
        elif D[i][j] == D[i - 1][j] + 1:
            i -= 1
            out.append(("-", i, j))
        else:
            j -= 1
            out.append(("+", i, j))
    return out[::-1]


class Text:
    """One typed text, ready to be searched."""

    def __init__(self, name: str, text: str):
        self.name = name
        self.words = words(text)
        self.at = [0]
        for w in self.words:
            self.at.append(self.at[-1] + len(w))
        self.letters = "".join(self.words)
        self.pairs = defaultdict(list)
        for k in range(len(self.words) - 1):
            self.pairs[self.words[k], self.words[k + 1]].append(k)

    def votes(self, ws: list[str]) -> Counter:
        v: Counter = Counter()
        for k, p in enumerate(zip(ws, ws[1:])):
            got = self.pairs.get(p, ())
            if len(got) <= 2000:
                for x in got:
                    v[(x - k) // 6] += 1 + 1 / len(got)
        return v

    def place(self, ws: list[str], near: Counter, limit: int):
        """(letters to change, start, end) in self.letters, or None. NEAR:
        weight of each stretch of 600 words, from the page's other lines."""
        v = self.votes(ws)
        if not v:
            return None
        q, best = "".join(ws), None
        for s in v:
            v[s] += min(3.0, near.get(s // 100, 0) / 5)
        for s, _ in v.most_common(PLACES):
            a = max(0, s * 6 - 8)
            b = min(len(self.words), s * 6 + len(ws) + 16)
            lo, hi = self.at[a], self.at[b]
            d, end = _nearest(q, self.letters[lo:hi])
            if d <= limit and (best is None or d < best[0]):
                best = (d, max(lo, lo + end - len(q) - d), lo + end)
        return best


def _tokens(line: str) -> tuple[list[str], list[tuple[int, int]], str]:
    """(words, for each letter where it stands in LINE, the letters)."""
    ws, pos = [], []
    for m in re.finditer(r"[^\s\u05be]+", line):
        w = [(k + m.start(), c) for k, c in enumerate(m.group(0)) if "א" <= c <= "ת"]
        if w:
            ws.append("".join(c for _, c in w))
            pos.append([k for k, _ in w])
    return ws, pos, "".join(ws)


def _page_lines(lay: dict):
    for si, s in enumerate(lay["segments"]):
        if s.get("role") in ("head", "foot", "pageno") or s.get("fixed_by"):
            continue
        for li, ln in enumerate(s["lines"]):
            if ln.get("text") and not ln.get("word_fixes"):
                yield si, li, ln


def match_page(lay: dict, texts: list[Text]) -> dict:
    """{(segment, line): (text number, letters changed, start, end)}."""
    rows = [(si, li, _tokens(ln["text"])[0]) for si, li, ln in _page_lines(lay)]
    rows = [r for r in rows if sum(map(len, r[2])) >= MIN_LETTERS and len(r[2]) >= 2]
    out = {}
    for n, t in enumerate(texts):
        near: Counter = Counter()
        for _, _, ws in rows:
            v = t.votes(ws)
            tot = sum(v.values())
            for s, c in v.items():
                near[s // 100] += c / tot
        for si, li, ws in rows:
            limit = int(MAX_DIFF * sum(map(len, ws)))
            old = out.get((si, li))
            got = t.place(ws, near, min(limit, old[1] - 1) if old else limit)
            if got:
                out[si, li] = (n, *got)
    return out


class Match:
    """A book lined up with its typed texts: texts, and lines[layout path] =
    match_page's answer. lays: the layouts as they were read."""

    def __init__(self, texts, lays, lines):
        self.texts, self.lays, self.lines = texts, lays, lines
        self.pairs = learn_pairs(self)

    def ops(self, lp, key):
        si, li = key
        n, d, a, b = self.lines[lp][key]
        ws, pos, q = _tokens(self.lays[lp]["segments"][si]["lines"][li]["text"])
        t = self.texts[n]
        return ws, pos, q, t, a, b, _ops(q, t.letters[a:b])


def load_layouts(layouts: list[Path]) -> dict:
    out = {}
    for lp in layouts:
        lay = json.loads(Path(lp).read_text(encoding="utf-8"))
        if lay.get("extractor") == 3 and not lay.get("error"):
            out[lp] = lay
    return out


def match_book(layouts: list[Path], lib: Path | None) -> Match | None:
    """The book's lines against the typed texts it prints, or None when the
    library has none of them."""
    lib = folder(lib)
    if lib is None:
        return None
    lays = load_layouts(layouts)
    ws: list[str] = []
    for lay in lays.values():
        for _, _, ln in _page_lines(lay):
            ws += _tokens(ln["text"])[0]
    names = identify(ws, lib)
    if not names:
        print("library: none of its texts is this book", flush=True)
        return None
    texts = [Text(n, (lib / n).read_text(encoding="utf-8", errors="ignore")) for n, _ in names]
    m = Match(texts, lays, {lp: match_page(lay, texts) for lp, lay in lays.items()})
    # a text only quoted here and there is not what the book prints
    use = Counter(v[0] for got in m.lines.values() for v in got.values())
    total = sum(1 for lay in lays.values() for _ in _page_lines(lay))
    print(f"library: {sum(use.values())} of {total} lines found in "
          + "; ".join(f"{Path(texts[n].name).stem} ({c})" for n, c in use.most_common(6)), flush=True)
    return m if use else None


# 3. what the reader confuses -------------------------------------------------

def learn_pairs(m: Match) -> dict[str, list[tuple[str, float]]]:
    """{letter read: [(letter of the typed text, share of its readings)]} for
    the confusions of this typeface. Only a letter that stands alone in
    being different counts (the letters on both sides agree): a different
    word is the edition's."""
    seen: Counter = Counter()
    sub: Counter = Counter()
    for lp, got in m.lines.items():
        for key in got:
            _, _, q, t, a, b, ops = m.ops(lp, key)
            ref = t.letters[a:b]
            for k, (kind, i, j) in enumerate(ops):
                if kind in "=s":
                    seen[q[i]] += 1
                if kind == "s" and 0 < k < len(ops) - 1 and ops[k - 1][0] == ops[k + 1][0] == "=":
                    sub[q[i], ref[j]] += 1
    out: dict[str, list[tuple[str, float]]] = {}
    for (a, b), c in sub.most_common():
        r = c / seen[a]
        if c >= PAIR_COUNT and r >= PAIR_RATE and {a, b} != {"ו", "י"}:
            out.setdefault(a, []).append((b, min(r, 0.9)))
    return out


def _words_of(ws, ops):
    """For each word read: (first letter, end, its steps in OPS)."""
    ends, k = [], 0
    for w in ws:
        ends.append((k, k + len(w)))
        k += len(w)
    per = [[] for _ in ws]
    n = 0
    for op in ops:
        while n + 1 < len(ws) and op[1] >= ends[n][1]:
            n += 1
        per[n].append(op)
    return [(a, b, p) for (a, b), p in zip(ends, per)]


def _rate(pairs: dict, a: str, b: str) -> float:
    return next((r for x, r in pairs.get(a, ()) if x == b), 0.0)


def _fix_matched(m: Match, lp, key, pairs: dict, lex: dict[str, int]) -> str:
    ws, pos, q, t, a, _, ops = m.ops(lp, key)
    si, li = key
    line = list(m.lays[lp]["segments"][si]["lines"][li]["text"])
    at = [k for p in pos for k in p]
    for w, (i0, i1, steps) in zip(ws, _words_of(ws, ops)):
        subs = [(i, j) for kind, i, j in steps if kind == "s"]
        if not subs or _NAME.fullmatch(w) or any(kind in "+-" for kind, _, _ in steps):
            continue
        need = KNOWN_RATE if lex.get(w, 0) >= lexicon.MIN_COUNT else PAIR_RATE
        if all(_rate(pairs, q[i], t.letters[a + j]) >= need for i, j in subs):
            for i, j in subs:
                line[at[i]] = t.letters[a + j]
    return "".join(line)


def _merge(pairs: dict, lays: dict) -> dict:
    """PAIRS, and those the book's pages were put right with before (pages
    put right no longer show the confusion; pages added later still do)."""
    out = {a: dict(al) for a, al in pairs.items()}
    for lay in lays.values():
        for a, b, r in (lay.get("library") or {}).get("pairs", ()):
            out.setdefault(a, {})
            out[a][b] = max(r, out[a].get(b, 0))
    return {a: sorted(al.items(), key=lambda x: -x[1]) for a, al in out.items()}


def fix_layouts(layouts: list[Path], lib: Path | None) -> int:
    """Put the typeface's confusions right in a book the library has (see
    the module docstring). Each page records the typed texts it was matched
    to and the pairs ("library"), each matched line its text's number
    ("typed"). Returns the number of lines changed."""
    from . import adapt
    m = match_book(layouts, lib)
    lex = lexicon.load()
    if m is None or lex is None:
        return 0
    pairs = _merge(m.pairs, m.lays)
    if pairs:
        print("library: this typeface is read " + ", ".join(
            f"{a} for {b} {100 * r:.0f}%" for a, al in pairs.items() for b, r in al), flush=True)
    flat = [[a, b, round(r, 4)] for a, al in pairs.items() for b, r in al]
    names = [Path(t.name).stem for t in m.texts]

    def token(g):
        t = g.group(0)
        if _POINT.search(t) or _ABBREV.search(t):
            return t
        return _HEB.sub(lambda x: x.group(0) if _NAME.fullmatch(x.group(0))
                        else adapt.strong_word(x.group(0), pairs, lex), t)
    changed = 0
    for lp, lay in m.lays.items():
        got, n, hit = m.lines[lp], 0, set()
        for si, li, ln in _page_lines(lay):
            if (si, li) in got:
                ln["typed"] = got[si, li][0]
                new = _fix_matched(m, lp, (si, li), pairs, lex)
            else:
                ln.pop("typed", None)
                new = ln["text"] if not pairs or adapt.yiddish_line(ln["text"]) else re.sub(r"\S+", token, ln["text"])
            if new != ln["text"]:
                ln["text"] = new
                hit.add(si)
                n += 1
        for si in hit:
            s = lay["segments"][si]
            s["text"] = join_lines(x["text"] for x in s["lines"] if x["text"])
        if got or n:
            lay["library"] = {"texts": names, "pairs": flat}
            fileio.write_json(lp, lay)
            changed += n
    if changed:
        print(f"library: {changed} lines put right", flush=True)
    return changed


# learning the typeface ------------------------------------------------------

def _label(m: Match, lp, key, lex: dict[str, int]) -> str | None:
    """What a matched line prints, as well as can be told from its reading
    and the typed text together; None when the two differ by more than
    misread letters (another edition's words)."""
    ws, pos, q, t, a, _, ops = m.ops(lp, key)
    si, li = key
    if m.lines[lp][key][1] > LABEL_DIFF * len(q):
        return None
    line = list(m.lays[lp]["segments"][si]["lines"][li]["text"])
    at = [k for p in pos for k in p]
    for k, (kind, i, j) in enumerate(ops):
        if kind in "+-" and k + 1 < len(ops) and ops[k + 1][0] in "+-":
            return None
    for w, (i0, i1, steps) in zip(ws, _words_of(ws, ops)):
        subs = [(i, j) for kind, i, j in steps if kind == "s"]
        if len(subs) * 2 > len(w):
            return None
        known = lex.get(w, 0) >= lexicon.MIN_COUNT
        for kind, i, j in steps:
            ch = q[i] if kind == "-" else t.letters[a + j]
            if kind == "s" and (not known or _rate(m.pairs, q[i], ch)):
                line[at[i]] = ch
            elif kind == "+" and ch not in "וי" and not known and i < len(at):
                line[at[i]] = ch + line[at[i]]
            elif kind == "-" and ch not in "וי" and not known:
                line[at[i]] = ""
    return "".join(line)


def labels(m: Match, lex: dict[str, int]) -> dict:
    """{(page stem, line's box): text or None} for the matched lines."""
    out = {}
    for lp, got in m.lines.items():
        for si, li in got:
            box = tuple(m.lays[lp]["segments"][si]["lines"][li]["bbox"])
            out[Path(lp).stem, box] = _label(m, lp, (si, li), lex)
    return out
