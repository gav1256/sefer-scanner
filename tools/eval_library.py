"""Does the typed library (sefer_ocr/library.py) put a book's letters right?

    python tools/eval_library.py --library DIR WORK [WORK ...]

WORK: work folders read without a library. Nothing is written to them or to
the library. The typed text cannot judge a repair made from itself, so the
score is held out: the typeface's confusions are learned on every other
page and used, with the word list only, on the lines of the pages between,
as if those had no typed text; then the other way round. Printed per book:

* lines: matched / all;
* diff: letters that differ from the typed text in the matched lines before
  -> after the held-out repair (edition differences are in both);
* good / bad: words the held-out repair made the typed word / that were the
  typed word and are no longer;
* lexicon: share of all words in the word list, before -> after the real
  repair (library.fix_layouts, on a copy).
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sefer_ocr import adapt, lexicon, library as L  # noqa: E402


def held_out(m: L.Match, lex: dict) -> dict:
    lps = sorted(m.lines)
    r = {"letters": 0, "before": 0, "after": 0, "good": 0, "bad": 0}
    for half in (0, 1):
        learn = L.Match(m.texts, m.lays, {p: m.lines[p] for p in lps[half::2]}).pairs
        for p in lps[1 - half::2]:
            for key in m.lines[p]:
                ws, _, q, t, a, b, ops = m.ops(p, key)
                line = m.lays[p]["segments"][key[0]]["lines"][key[1]]["text"]
                if adapt.yiddish_line(line):
                    continue
                skip = {L._DROP.sub("", x) for x in line.split() if L._POINT.search(x) or L._ABBREV.search(x)}
                new = [w if w in skip else adapt.strong_word(w, learn, lex) for w in ws]
                ref = t.letters[a:b]
                r["letters"] += len(q)
                r["before"] += L._nearest(q, ref)[0]
                r["after"] += L._nearest("".join(new), ref)[0]
                for w, n, (_, _, steps) in zip(ws, new, L._words_of(ws, ops)):
                    if w != n and not any(k in "+-" for k, _, _ in steps):
                        typed = "".join(ref[j] for _, _, j in steps)
                        r["good"] += n == typed
                        r["bad"] += w == typed
    return r


def lexicon_rate(lays: dict, lex: dict) -> float:
    ws = [w for lay in lays.values() for _, _, ln in L._page_lines(lay) for w in L.words(ln["text"]) if len(w) > 1]
    return 100 * sum(lex.get(w, 0) >= lexicon.MIN_COUNT for w in ws) / max(1, len(ws))


def main(argv: list[str]) -> None:
    lib = None
    if "--library" in argv:
        i = argv.index("--library")
        lib = argv[i + 1]
        del argv[i:i + 2]
    lex = lexicon.load() or {}
    for work in map(Path, argv):
        lps = sorted((work / "layout").glob("*.json"))
        m = L.match_book(lps, lib)
        if m is None:
            continue
        r = held_out(m, lex)
        with tempfile.TemporaryDirectory() as d:
            copies = [Path(shutil.copy(p, d)) for p in lps]
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                changed = L.fix_layouts(copies, lib)
            after = L.load_layouts(copies)
            show = []
            for p, c in zip(lps, copies):
                if p in m.lays:
                    for (_, _, x), (_, _, y) in zip(L._page_lines(m.lays[p]), L._page_lines(after[c])):
                        show += [f"{u}→{v}" for u, v in zip(x["text"].split(), y["text"].split()) if u != v]
        n = sum(1 for lay in m.lays.values() for _ in L._page_lines(lay))
        pct = lambda k: round(100 * r[k] / max(1, r["letters"]), 2)  # noqa: E731
        print(json.dumps({"book": work.name, "lines": f"{sum(map(len, m.lines.values()))}/{n}",
                          "diff": f"{pct('before')} -> {pct('after')}", "good": r["good"], "bad": r["bad"],
                          "lexicon": f"{lexicon_rate(m.lays, lex):.1f} -> {lexicon_rate(after, lex):.1f}",
                          "lines changed": changed}, ensure_ascii=False), flush=True)
        if "SHOW" in __import__("os").environ:
            print(re.sub("^", "   ", " ".join(show[:: max(1, len(show) // 60)])))


if __name__ == "__main__":
    main(sys.argv[1:])
