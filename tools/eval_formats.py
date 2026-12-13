"""Score the whole pipeline on real scans of many kinds of Jewish books:
Mikraot Gedolot, Mishnah with Bartenura and Tosafot Yom Tov, Mishneh Torah
with its commentaries, Shulchan Aruch with Magen Avraham and Taz, a pointed
Tanakh, a siddur, Midrash Rabbah, responsa, a book set in Rashi script and
modern prose (tools/formats_manifest.json: 60 pages, all printed before
1929, from scans on Wikimedia Commons).

    python tools/eval_formats.py --scans DIR [--work DIR] [--families a,b] [--score-only] [extract options]

DIR holds the page images named as in the manifest (fetched by hand: the
scans are not kept in this repository). Each family is extracted as one
book. The reference for a page is Sefaria's text of what the page covers
(the chapter or siman and the ones next to it, every commentary printed
there that Sefaria has; for the modern essays, the Ben Yehuda Project's
text of Ahad Ha'am's essays), so the score is order free, as in eval_vilna.py:
each line is cut into 4-word chunks and each chunk is matched to its best
substring of any reference text.

Per family it prints:

* CER: character error rate of the matched chunks (reading accuracy);
* matched: share of chunks that match some reference within 30%. Text the
  reference lacks (a commentary Sefaria does not have, headings, page
  furniture) is unmatched too, so compare it between runs, not between
  families;
* lexicon: share of words (two letters or more) found in the word list
  (sefer_ocr/data): needs no reference, so it is given for every family,
  including those with none (the Levush, the siddur pages).
"""
from __future__ import annotations

import json
import re
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_vilna import API, _fetch, _flat, best_match, norm, CHUNK, MAX_DIST  # noqa: E402
from sefer_ocr import lexicon  # noqa: E402
from sefer_ocr.cli import main as cli_main  # noqa: E402
from sefer_ocr.rashi import cache_dir  # noqa: E402

MANIFEST = Path(__file__).resolve().parent / "formats_manifest.json"


def ref_text(ref: str, d: Path) -> str:
    f = d / (re.sub(r"[^A-Za-z0-9.]", "_", ref) + ".json")
    if not f.exists():
        try:
            _fetch(API + urllib.parse.quote(ref) + "?version=hebrew&return_format=text_only", f)
        except Exception:  # noqa: BLE001 - a commentary missing on a chapter
            f.write_text("{}", encoding="utf-8")
    j = json.loads(f.read_text(encoding="utf-8"))
    vs = [v for v in j.get("versions") or [] if v.get("language", "he") == "he"]
    return norm(" ".join(_flat(vs[0]["text"]))) if vs else ""


def benyehuda(work_id: int, d: Path) -> str:
    """A public-domain work from the Ben Yehuda Project (plain text)."""
    f = d / f"benyehuda_{work_id}.txt"
    if not f.exists():
        _fetch(f"https://benyehuda.org/download/{work_id}.txt", f)
    return f.read_text(encoding="utf-8")


def references(page: dict, d: Path) -> dict[str, str]:
    """stream name -> text, for every ref pattern of the page and chapter."""
    out: dict[str, str] = {}
    if page.get("benyehuda"):
        out["benyehuda"] = " | ".join(norm(benyehuda(i, d)) for i in page["benyehuda"])
    for stream, pat in page.get("streams", {}).items():
        parts = []
        for ch in page.get("chapters", []):
            t = ref_text(pat.format(c=ch), d)
            if t:
                parts.append(t)
        if parts:
            out[stream] = " | ".join(parts)
    return out


def chunks(text: str) -> list[str]:
    w = norm(text).split()
    parts = [w[i:i + CHUNK] for i in range(0, len(w), CHUNK)]
    if len(parts) > 1 and len(parts[-1]) < 3:
        tail = parts.pop()
        parts[-1] += tail
    return [" ".join(p) for p in parts]


def score(lines: list[dict], gt: dict[str, str]) -> dict:
    r = {"err": 0, "chars": 0, "chunks": 0, "matched": 0}
    if not gt:
        return r
    for ln in lines:
        for p in chunks(ln.get("text") or ""):
            if len(p) < 8:
                continue
            r["chunks"] += 1
            m = best_match(p, gt)
            if m is None or m[0] > MAX_DIST * len(p):
                continue
            r["matched"] += 1
            r["err"] += m[0]
            r["chars"] += m[3] - m[2]
    return r


def lexicon_rate(lines: list[dict], lex: dict) -> tuple[int, int]:
    n = k = 0
    for ln in lines:
        for w in norm(ln.get("text") or "").split():
            if len(w) < 2:
                continue
            n += 1
            k += lex.get(w, 0) >= lexicon.MIN_COUNT
    return k, n


def main(argv: list[str]) -> None:
    def opt(name, default):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default
    scans = Path(opt("--scans", ""))
    work = Path(opt("--work", str(cache_dir().parent / "formats-work")))
    fams = opt("--families", "")
    score_only = "--score-only" in argv
    if score_only:
        argv.remove("--score-only")
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    d = cache_dir().parent / "formats-refs"
    d.mkdir(parents=True, exist_ok=True)
    lex = lexicon.load() or {}
    report = {}
    for fam, pages in man["families"].items():
        if fams and fam not in fams.split(","):
            continue
        wd = work / fam
        imgs = [scans / p["file"] for p in pages]
        if not score_only:
            missing = [str(i) for i in imgs if not i.exists()]
            if missing:
                print(f"{fam}: missing {len(missing)} images, skipped")
                continue
            cli_main(["extract", "-o", str(wd), "--source", "Hebrew", "--target", "English", *argv, *map(str, imgs)])
        tot = {"err": 0, "chars": 0, "chunks": 0, "matched": 0}
        lk = ln_ = 0
        for p in pages:
            lp = wd / "layout" / (Path(p["file"]).stem + ".json")
            if not lp.exists():
                continue
            lay = json.loads(lp.read_text(encoding="utf-8"))
            lines = [ln for s in lay["segments"] if s.get("role") not in ("head", "foot") for ln in s["lines"]]
            r = score(lines, references(p, d))
            for k in tot:
                tot[k] += r[k]
            a, b = lexicon_rate(lines, lex)
            lk += a
            ln_ += b
        report[fam] = {"CER": round(100 * tot["err"] / tot["chars"], 2) if tot["chars"] else None,
                       "matched": round(100 * tot["matched"] / tot["chunks"], 1) if tot["chunks"] else None,
                       "lexicon": round(100 * lk / max(1, ln_), 1), "chunks": tot["chunks"]}
        print(fam, json.dumps(report[fam]), flush=True)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
