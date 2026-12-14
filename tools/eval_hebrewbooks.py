"""Score the whole pipeline on pages of HebrewBooks.org scans: books of
every era, printer and layout, many of them old, bitonal and worn
(tools/hebrewbooks_manifest.json lists the pages).

    python tools/eval_hebrewbooks.py --scans DIR [--work DIR] [--books 1000,14278,11932-run] [--score-only] [extract options]

DIR holds the single-page PDFs as HebrewBooks serves them
(hb_<id>_p<page>.pdf: one JBIG2 or JPEG image per page, usually with
HebrewBooks' own OCR as a text layer). They are not kept in this
repository (private repo gav1256/ocr-test-scans, folder hebrewbooks/).

Each book is extracted as one book from its PDFs. A few books also have a
run of 30 consecutive pages (`name` like 11932-run): enough text for the
typeface tuning of old prints (adapt.py), which a handful of pages is not. Per book it prints:

* lexicon: share of words (two letters or more) in the word list. Needs no
  reference, so every book has it; the main number for books Sefaria lacks;
* CER / matched: as in eval_formats.py (order-free 4-word chunks against
  Sefaria's text), for pages whose manifest entry names Sefaria refs
  (`streams` + `chapters`, or `refs`: a list of whole refs), and for books
  whose entry names whole Sefaria texts (`sefaria`: [[title, Hebrew
  version title], ...]: the edition's full text, every page matched to all
  of it);
* layer CER / matched: the same score against the page's own HebrewBooks
  text layer, a rough reference only (that OCR has its own errors: a lower
  number means we agree with it more, not that we are right);
* empty: pages where we found no Hebrew text at all.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_formats import chunks, lexicon_rate, references, ref_text, score  # noqa: E402,F401
from eval_vilna import _fetch, norm  # noqa: E402
from sefer_ocr import lexicon  # noqa: E402
from sefer_ocr.cli import main as cli_main  # noqa: E402
from sefer_ocr.rashi import cache_dir  # noqa: E402

MANIFEST = Path(__file__).resolve().parent / "hebrewbooks_manifest.json"


def pdf_name(book: dict, page: int) -> str:
    return f"hb_{book['id']}_p{page:04d}.pdf"


# Yiddish ligatures as their two letters, so a reader that writes װ and one
# that writes וו score alike (norm keeps the 22 letters only)
LIGATURES = str.maketrans({"\u05f0": "וו", "\u05f1": "וי", "\u05f2": "יי", "\ufb1f": "יי"})


def unligate(lines: list[dict]) -> list[dict]:
    return [{**ln, "text": (ln.get("text") or "").translate(LIGATURES)} for ln in lines]


def layer_text(pdf: Path) -> str:
    """HebrewBooks' own OCR of the page, in logical order (normalised)."""
    import pymupdf
    with pymupdf.open(pdf) as doc:
        t = " ".join(p.get_text() for p in doc).translate(LIGATURES)
    # some text layers are stored in visual (reversed) order: keep the
    # direction that has more words in the word list
    lex = lexicon.load() or {}
    fw = norm(t).split()
    bw = [w[::-1] for w in reversed(fw)]
    hit = lambda ws: sum(lex.get(w, 0) >= lexicon.MIN_COUNT for w in ws)  # noqa: E731
    return " ".join(bw if hit(bw) > hit(fw) else fw)


def sefaria_version(title: str, version: str, d: Path) -> str:
    """A whole Sefaria text in one edition (its plain-text export)."""
    f = d / (re.sub(r"[^A-Za-z0-9.]", "_", f"{title}__{version}") + ".txt")
    if not f.exists():
        url = ("https://www.sefaria.org/download/version/"
               + urllib.parse.quote(f"{title} - he - {version}") + ".txt")
        _fetch(url, f)
    return norm(f.read_text(encoding="utf-8"))


def page_refs(entry: dict, d: Path, book: dict | None = None) -> dict[str, str]:
    out = references(entry, d) if entry.get("streams") else {}
    for i, (title, version) in enumerate((book or {}).get("sefaria", [])):
        t = sefaria_version(title, version, d)
        if t:
            out[f"book{i}"] = t
    for i, r in enumerate(entry.get("refs", [])):
        t = ref_text(r, d)
        if t:
            out[f"ref{i}"] = t
    return out


def main(argv: list[str]) -> None:
    def opt(name, default):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default
    scans = Path(opt("--scans", ""))
    work = Path(opt("--work", str(cache_dir().parent / "hebrewbooks-work")))
    only = opt("--books", "")
    score_only = "--score-only" in argv
    if score_only:
        argv.remove("--score-only")
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    d = cache_dir().parent / "formats-refs"
    d.mkdir(parents=True, exist_ok=True)
    lex = lexicon.load() or {}
    report = {}
    keys = ("err", "chars", "chunks", "matched")
    for book in man["books"]:
        bid = str(book.get("name", book["id"]))
        if only and bid not in only.split(","):
            continue
        wd = work / bid
        pdfs = [scans / pdf_name(book, e["page"]) for e in book["pages"]]
        have = [p for p in pdfs if p.exists()]
        if not have:
            print(f"{bid}: no pages in {scans}, skipped")
            continue
        if not score_only:
            # a book may name its own extract options (e.g. a Yiddish
            # book: ["--hebrew-model", "yiddish"]); the command line's win
            ba = book.get("args", [])
            own = [x for i in range(0, len(ba), 2) if ba[i] not in argv for x in ba[i:i + 2]]
            cli_main(["extract", "-o", str(wd), "--source", "Hebrew", "--target", "English",
                      *own, *argv, *map(str, have)])
        tot = dict.fromkeys(keys, 0)
        lay_tot = dict.fromkeys(keys, 0)
        lk = ln_ = empty = 0
        for e, pdf in zip(book["pages"], pdfs):
            if not pdf.exists():
                continue
            stem = pdf.stem.lower()
            lps = sorted((wd / "layout").glob(f"{stem}_*.json"))
            if not lps:
                continue
            lines = []
            for lp in lps:
                lay = json.loads(lp.read_text(encoding="utf-8"))
                lines += [ln for s in lay["segments"] if s.get("role") not in ("head", "foot")
                          for ln in s["lines"]]
            lines = unligate(lines)
            if not any(any("א" <= c <= "ת" for c in ln.get("text") or "") for ln in lines):
                empty += 1
            r = score(lines, page_refs(e, d, book))
            for k in keys:
                tot[k] += r[k]
            lt = layer_text(pdf)
            if len(lt) > 200:
                r = score(lines, {"layer": lt})
                for k in keys:
                    lay_tot[k] += r[k]
            a, b = lexicon_rate(lines, lex)
            lk += a
            ln_ += b

        def pct(t):
            return (round(100 * t["err"] / t["chars"], 2) if t["chars"] else None,
                    round(100 * t["matched"] / t["chunks"], 1) if t["chunks"] else None)
        c, m = pct(tot)
        lc, lm = pct(lay_tot)
        report[bid] = {"kind": book.get("kind", ""), "year": book.get("year"),
                       "lexicon": round(100 * lk / max(1, ln_), 1), "words": ln_,
                       "CER": c, "matched": m, "layer_CER": lc, "layer_matched": lm, "empty": empty}
        print(bid, json.dumps(report[bid], ensure_ascii=False), flush=True)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
