"""Score the whole pipeline on real printed Talmud pages: scans of the Romm
Vilna Shas (1880-86, public domain), which Sefaria keeps in a public
Google Cloud bucket, against Sefaria's text of the same daf: the Gemara
(Wikisource Talmud Bavli, CC-BY-SA; square type) and Rashi and Tosafot
(Vilna Edition, public domain; Rashi script). Pages and texts are
downloaded into the cache folder at run time and never committed here.

    python tools/eval_vilna.py [--edition vilna|bomberg] [--work DIR] [--pages N] [--score-only] [extract options]

The reference is a whole daf per stream, not lines, so the score is order
free: each extracted line is matched to its best substring in the Gemara,
Rashi or Tosafot text; a line further than 30% from all three (Ein
Mishpat, Mesorat haShas, running heads, margin notes) is counted as
unmatched. Two modes:

* line: CER of whole lines. A line that ran across a gutter and took in
  part of the next column scores badly here.
* chunk: each line cut into 4-word pieces first, matched on their own:
  close to reading error alone.

Per stream it prints CER, coverage (share of the reference text matched by
some line) and which OCR model read the matched text. "streams" says how
the lines are filed (stream_filing): pages found as Talmud pages, the share
of the text lines of the central and commentary streams that are of their
stream's own text ("purity"), margin notes filed with a text. A daf whose coverage
over all streams is under 50% is reported and left out (a scan filed under
the wrong daf).

Note: Talmud, Rashi and Tosafot text is in the word list lexicon.py uses
(the Wikisource Bavli, and other versions); a unigram list leaks little,
but compare with SEFER_OCR_LEXICON=off when changing it.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sefer_ocr.cli import main as cli_main  # noqa: E402
from sefer_ocr.rashi import cache_dir  # noqa: E402

BUCKET = "https://storage.googleapis.com/sefaria-manuscripts/vilna-romm/"
API = "https://www.sefaria.org/api/v3/texts/"
STREAMS = {"gemara": ("{t}.{d}", "Wikisource Talmud Bavli"),
           "rashi": ("Rashi on {t}.{d}", "Vilna Edition"),
           "tosafot": ("Tosafot on {t}.{d}", "Vilna Edition")}
# 30 dapim across the Shas, none a tractate's first page
PAGES = ["Berakhot 5a", "Berakhot 20b", "Berakhot 40a", "Shabbat 21b", "Shabbat 31a", "Shabbat 75a",
         "Shabbat 120b", "Eruvin 30a", "Pesachim 10b", "Pesachim 50a", "Yoma 40a", "Sukkah 2a",
         "Sukkah 30b", "Beitzah 15a", "Megillah 10b", "Ketubot 20a", "Ketubot 30a", "Gittin 40a",
         "Kiddushin 30b", "Bava Kamma 30a", "Bava Kamma 80b", "Bava Metzia 21a", "Bava Metzia 60b",
         "Bava Batra 50a", "Sanhedrin 20a", "Sanhedrin 60a", "Avodah Zarah 20a", "Chullin 60b",
         "Chullin 100a", "Menachot 40a"]
# --edition bomberg: the Venice printing of Daniel Bomberg (1520-23, public
# domain), an older type and layout; Sefaria keeps high-resolution scans of
# these five tractates (the others are only 1024 px wide). The text is
# scored against the same Vilna-based references, so readings where the two
# printings differ count as errors: compare runs with each other, not with
# the Vilna figures.
MANUSCRIPTS = "https://www.sefaria.org/api/manuscripts/"
BOMBERG_PAGES = ["Yevamot 20a", "Yevamot 45b", "Yevamot 70a", "Yevamot 100b", "Gittin 10b", "Gittin 30a",
                 "Gittin 55b", "Gittin 75a", "Kiddushin 20a", "Kiddushin 45b", "Kiddushin 65a",
                 "Nedarim 25a", "Nedarim 60b", "Bava Batra 15a", "Bava Batra 40b", "Bava Batra 75a",
                 "Bava Batra 110b", "Bava Batra 150a"]
BOMBERG_WIDTH = 2800   # the scans are 5610 px wide: halved, near a phone photo
MAX_DIST = 0.3
RASHBAM = {"Bava Batra"}
SMALL = 0.75   # lines in type under this share of the commentary's are left out
CHUNK = 4


def _fetch(url: str, dst: Path) -> Path:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        dst.write_bytes(data)
    return dst


def _bomberg(page: str, dst: Path) -> Path:
    """The Bomberg scan of PAGE (from Sefaria's manuscript index), halved."""
    if not dst.exists():
        with urllib.request.urlopen(MANUSCRIPTS + urllib.parse.quote(page.replace(" ", "_")), timeout=60) as r:
            pages = json.loads(r.read())
        url = next(x["image_url"] for x in pages if x["manuscript_slug"].startswith("bomberg"))
        url = url.replace("https://manuscripts.sefaria.org/", "https://storage.googleapis.com/sefaria-manuscripts/")
        raw = _fetch(url, dst.with_suffix(".orig.jpg"))
        from PIL import Image
        im = Image.open(raw)
        im.convert("RGB").resize((BOMBERG_WIDTH, round(im.height * BOMBERG_WIDTH / im.width)),
                                 Image.LANCZOS).save(dst, quality=92)
        raw.unlink()
    return dst


def not_cached(edition: str = "vilna", pages: int | None = None) -> list[str]:
    """The pages of EDITION whose scan is not in the cache folder yet (all
    of them, when no run has stored the reference texts' hashes there): what
    a run would have to download."""
    d = cache_dir().parent / f"{edition}-test"
    names = [p.replace(" ", "_") for p in (BOMBERG_PAGES if edition == "bomberg" else PAGES)[:pages]]
    if not (d / "hashes.json").exists() or not (d / "mapping.json").exists():
        return names
    return [n for n in names if not (d / (n + ".jpg")).exists()]


def norm(s: str) -> str:
    """Hebrew letters and spaces; tags, vowel points and short bracketed
    cross-references (added by editors) dropped."""
    s = re.sub("<[^>]+>", " ", s)
    s = re.sub(r"\([^)]{0,40}\)", " ", s)
    # a maqaf (־) joins two words (אֶת־הָאָרֶץ): a space, not nothing
    s = re.sub("[֑-ׇ]", "", unicodedata.normalize("NFC", s).replace("\u05be", " "))
    return " ".join(re.sub("[^א-ת ]", " ", s).split())


def _flat(x) -> list[str]:
    return [y for z in x for y in _flat(z)] if isinstance(x, list) else [x]


def texts(tractate: str, daf: str, d: Path) -> dict[str, str]:
    out = {}
    for k, (ref, version) in STREAMS.items():
        if k == "rashi" and tractate in RASHBAM and int(daf[:-1]) >= 29:
            # (from 29a of Bava Batra on, the commentary beside the Gemara
            # is the Rashbam's, set where Rashi's would be)
            ref = "Rashbam on {t}.{d}"
        r = ref.format(t=tractate, d=daf)
        f = d / (re.sub("[^A-Za-z0-9.]", "_", r) + ".json")
        if not f.exists():
            try:
                _fetch(API + urllib.parse.quote(r) + "?version=" + urllib.parse.quote("hebrew|" + version), f)
            except Exception:  # noqa: BLE001 - e.g. a daf with no Tosafot
                f.write_text("{}", encoding="utf-8")
        j = json.loads(f.read_text(encoding="utf-8"))
        vs = j.get("versions") or []
        out[k] = norm(" ".join(_flat(vs[0]["text"]))) if vs else ""
    return out


def amudim(daf: str, k: int = 3) -> list[str]:
    """DAF, then the amudim around it, nearest first (2a, 2b, 3a...)."""
    n, side = int(daf[:-1]), daf[-1]
    i = 2 * n + (side == "b")
    out = []
    for d in sorted(range(-2 * k, 2 * k + 1), key=abs):
        j = i + d
        if j >= 4:
            out.append(f"{j // 2}{'ab'[j % 2]}")
    return out


def check_hashes(d: Path) -> None:
    """Sefaria's texts carry no version pin: note the hash of each download
    the first time and warn when one changes."""
    hf = d / "hashes.json"
    old = json.loads(hf.read_text(encoding="utf-8")) if hf.exists() else {}
    new = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.glob("*.json")) if f != hf}
    changed = [k for k in new if k in old and old[k] != new[k]]
    if changed:
        print(f"warning: {len(changed)} reference files changed since first download", flush=True)
    hf.write_text(json.dumps({**new, **{k: old[k] for k in old if k in new}}, indent=0), encoding="utf-8")


def best_match(h: str, gt: dict[str, str]):
    """(distance, stream, start, end) of the best substring for H."""
    best = None
    for k, g in gt.items():
        if not g:
            continue
        a = fuzz.partial_ratio_alignment(h, g)
        if a is None:
            continue
        lo, hi = max(0, a.dest_start - 6), min(len(g), a.dest_end + 6)
        for s0 in range(lo, min(lo + 13, hi)):
            for e0 in range(max(s0 + 1, hi - 13), hi + 1):
                dist = Levenshtein.distance(h, g[s0:e0])
                if best is None or dist < best[0]:
                    best = (dist, k, s0, e0)
    return best


def body_lines(lines: list[dict], gt: dict[str, str]) -> list[dict]:
    """The lines in the type of the Gemara, Rashi and Tosafot: lines whose
    letters are under SMALL of the commentary's (Rabbeinu Chananel, Gilyon
    haShas, Mesoret haShas, Hagahot haBach: not in the reference, but they
    quote and paraphrase the Gemara, so some of their pieces match it by
    chance and count as misreadings) are left out. The commentary's size
    is the median of the lines that match Rashi or Tosafot closely."""
    sizes = []
    for ln in lines:
        h = norm(ln.get("text") or "")
        if len(h) >= 20 and ln.get("body"):
            m = best_match(h, {k: v for k, v in gt.items() if k != "gemara"})
            if m is not None and m[0] <= 0.1 * len(h):
                sizes.append(ln["body"])
    if len(sizes) < 5:
        return lines
    ref = sorted(sizes)[len(sizes) // 2]
    return [ln for ln in lines if not ln.get("body") or ln["body"] >= SMALL * ref]


def score_page(lines: list[dict], gt: dict[str, str], chunk: bool) -> tuple[dict, int, dict]:
    res = {k: [0, 0] for k in gt}
    cov = {k: bytearray(len(v)) for k, v in gt.items()}
    by_model: dict = {}
    unmatched = 0
    for ln in lines:
        h = norm(ln.get("text") or "")
        parts = [h]
        if chunk:
            w = h.split()
            parts = [w[i:i + CHUNK] for i in range(0, len(w), CHUNK)]
            if len(parts) > 1 and len(parts[-1]) < 3:
                tail = parts.pop()
                parts[-1] += tail
            parts = [" ".join(p) for p in parts]
        for p in parts:
            if len(p) < 8:
                continue
            m = best_match(p, gt)
            if m is None or m[0] > MAX_DIST * len(p):
                unmatched += 1
                continue
            dist, k, s0, e0 = m
            res[k][0] += dist
            res[k][1] += e0 - s0
            t = by_model.setdefault((k, ln.get("ocr") or "square"), [0, 0])
            t[0] += dist
            t[1] += e0 - s0
            for i in range(s0, e0):
                cov[k][i] = 1
    covered = {k: (sum(cov[k]), len(cov[k])) for k in gt}
    return {k: (*res[k], *covered[k]) for k in gt}, unmatched, by_model


def _line_matches(lay: dict, gt: dict[str, str]) -> list[tuple]:
    """(stream id, paragraph id, letters, match) of every line of 8 letters
    and more, in the order of the page's segments; match is best_match's
    (distance, text, start, end), or None for a line further than MAX_DIST
    from all the texts."""
    out = []
    for sg in lay["segments"]:
        for ln in sg["lines"]:
            h = norm(ln.get("text") or "")
            if len(h) < 8:
                continue
            m = best_match(h, gt)
            if m is None or m[0] > MAX_DIST * len(h):
                m = None
            elif len(h) >= ORDER_MIN and m[0] <= ORDER_DIST * len(h):
                m = (*m, occurrences(h, gt[m[1]], m))
            out.append((sg.get("stream"), sg.get("para"), len(h), m))
    return out


OCCUR_MAX = 6   # places of one line kept for the order score


def occurrences(h: str, g: str, m: tuple) -> tuple[int, ...]:
    """The starts of every place in G (best_match's text) where H stands
    within ORDER_DIST of its letters, the best match M's own first. The
    Gemara repeats the Mishnah's words, and a commentary its catchwords:
    a line whose words come twice may stand at either place, and the order
    score takes the one nearest its neighbours."""
    lim = ORDER_DIST * len(h)
    found = [m[2]]
    todo = [(0, m[2]), (m[3], len(g))]
    while todo and len(found) < OCCUR_MAX:
        lo, hi = todo.pop()
        if hi - lo < 0.8 * len(h):
            continue
        b = best_match(h, {"x": g[lo:hi]})
        if b is None or b[0] > lim:
            continue
        found.append(lo + b[2])
        todo += [(lo, lo + b[2]), (lo + b[3], hi)]
    return (found[0], *sorted(found[1:]))


def stream_filing(lay: dict, gt: dict[str, str], matches: list[tuple] | None = None) -> dict:
    """How the page's lines are filed: for the central text and the
    commentary streams (levels 0 and 1) the lines that match the Gemara,
    Rashi or Tosafot ("text"), how many of them are of their stream's most
    frequent kind ("majority": all of them when each stream holds one
    text), and the lines that match nothing ("notes": margin notes filed
    with a text); "margin": lines of the other streams that match a text
    (short notes match by chance; a whole column would show here)."""
    level = {st["id"]: st.get("level") for st in lay.get("streams", [])}
    by: dict = {}
    for sid, _, _, m in (_line_matches(lay, gt) if matches is None else matches):
        k = "none" if m is None else m[1]
        c = by.setdefault(sid, {})
        c[k] = c.get(k, 0) + 1
    out = {"text": 0, "majority": 0, "notes": 0, "margin": 0,
           "talmud": int("talmud" in (lay.get("page_kinds") or []))}
    for sid, c in by.items():
        real = [v for k, v in c.items() if k != "none"]
        if level.get(sid) in (0, 1):
            out["text"] += sum(real)
            out["majority"] += max(real, default=0)
            out["notes"] += c.get("none", 0)
        else:
            out["margin"] += sum(real)
    return out


ORDER_MIN = 20     # letters of a line whose place in the reference is taken as known ...
ORDER_DIST = 0.15  # ... when it is no further than this from the text there


def _longest_rising(xs: list[int]) -> int:
    """Length of the longest strictly rising subsequence of XS."""
    import bisect
    tails: list[int] = []
    for x in xs:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)


def stream_order(lay: dict, gt: dict[str, str], matches: list[tuple] | None = None) -> dict:
    """The reading order inside the page's text streams, against the
    reference (the daf's text is a sequence). For the central text and each
    commentary stream (levels 0 and 1): its lines as the page gives them
    (the stream's paragraphs in order, each one's lines in order), those
    of ORDER_MIN letters and more that match the stream's most frequent
    text within ORDER_DIST, each at its place in that text. "pairs":
    neighbouring lines so placed; "follow": pairs whose second line stands
    after the first in the reference (a block read out of place breaks one
    or two pairs); "placed" and "in_sequence": the lines, and how many of
    them are in the longest run that keeps the reference's order (a block
    out of place loses all its lines here). A line whose words stand more
    than once in its text (the Gemara repeating its Mishnah) may stand at
    any of those places (occurrences): the pairs take the places nearest
    the line's neighbours, the sequence the longest run any choice gives,
    so the matcher's choice of copy is not counted as the engine's error
    (round 15: on the 30 Vilna pages 18 of 36 lines out of sequence were
    such lines)."""
    level = {st["id"]: st.get("level") for st in lay.get("streams", [])}
    matches = _line_matches(lay, gt) if matches is None else matches
    out = {"pairs": 0, "follow": 0, "placed": 0, "in_sequence": 0}
    for st in lay.get("streams", []):
        if st.get("level") not in (0, 1):
            continue
        rank = {p: i for i, p in enumerate(st.get("paragraphs") or [])}
        mine = [(rank.get(para, len(rank)), i, n, m) for i, (sid, para, n, m) in enumerate(matches) if sid == st["id"]]
        mine.sort(key=lambda t: t[:2])
        kinds: dict = {}
        for _, _, _, m in mine:
            if m is not None:
                kinds[m[1]] = kinds.get(m[1], 0) + 1
        if not kinds:
            continue
        own = max(kinds, key=kinds.get)
        cands = [m[4] if len(m) > 4 else (m[2],) for _, _, n, m in mine
                 if m is not None and m[1] == own and n >= ORDER_MIN and m[0] <= ORDER_DIST * n]
        if len(cands) < 2:
            continue
        pos = _nearest_places(cands)
        out["pairs"] += len(pos) - 1
        out["follow"] += sum(b > a for a, b in zip(pos, pos[1:]))
        out["placed"] += len(pos)
        out["in_sequence"] += _longest_rising_choice(cands)
    return out


def _nearest_places(cands: list[tuple[int, ...]]) -> list[int]:
    """One place for each line out of its CANDS (the best match first): the
    choice with the most pairs that follow, then the least distance between
    neighbours, then the best matches (Viterbi over the lines)."""
    best = [((0, 0, -int(i > 0)), [c]) for i, c in enumerate(cands[0])]
    for opts in cands[1:]:
        nxt = []
        for i, c in enumerate(opts):
            sc, path = max((((s[0] + (c > p[-1]), s[1] - abs(c - p[-1]), s[2] - int(i > 0)), p) for s, p in best),
                           key=lambda t: t[0])
            nxt.append((sc, path + [c]))
        best = nxt
    return max(best, key=lambda t: t[0])[1]


def _longest_rising_choice(cands: list[tuple[int, ...]]) -> int:
    """_longest_rising where each line may stand at any of its places (at
    most one of them counts): a line's places are taken highest first."""
    import bisect
    tails: list[int] = []
    for opts in cands:
        for x in sorted(set(opts), reverse=True):
            i = bisect.bisect_left(tails, x)
            if i == len(tails):
                tails.append(x)
            else:
                tails[i] = x
    return len(tails)


def evaluate(argv: list[str]) -> dict:
    """Read the pages (unless --score-only) and score them: the report main() prints."""
    def opt(name, default):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default
    edition = opt("--edition", "vilna")
    per_page_out = opt("--per-page", "")
    work = Path(opt("--work", str(cache_dir().parent / f"{edition}-work")))
    all_pages = BOMBERG_PAGES if edition == "bomberg" else PAGES
    pages = all_pages[:int(opt("--pages", len(all_pages)))]
    d = cache_dir().parent / f"{edition}-test"
    imgs, gts = [], {}
    for p in pages:
        tractate, daf = p.rsplit(" ", 1)
        name = f"{tractate.replace(' ', '_')}_{daf}"
        if edition == "bomberg":
            imgs.append(_bomberg(p, d / (name + ".jpg")))
        else:
            imgs.append(_fetch(BUCKET + name + ".jpg", d / (name + ".jpg")))
        gts[name] = (tractate, daf)
    check_hashes(d)
    if "--score-only" in argv:   # score the work folder as it is
        argv.remove("--score-only")
    else:
        cli_main(["extract", "-o", str(work), "--source", "Hebrew", "--target", "English", *argv, *map(str, imgs)])
    # Some scans in the bucket are filed under a nearby daf (Shabbat_75a.jpg
    # holds 76b-77a): take the amud, near the file's name, whose text the
    # page matches best (kept in mapping.json)
    mf = d / "mapping.json"
    mapping = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    for name, (tractate, daf) in list(gts.items()):
        lay = json.loads((work / "layout" / (name + ".json")).read_text(encoding="utf-8"))
        lines = [ln for s in lay["segments"] for ln in s["lines"]]
        if name not in mapping:
            best = None
            for a in amudim(daf):
                gt = texts(tractate, a, d)
                res, _, _ = score_page(lines[::3], gt, True)
                c = sum(v[2] for v in res.values()) / max(1, sum(v[3] for v in res.values()))
                if best is None or c > best[0]:
                    best = (c, a)
                if c > 0.2:
                    break
            mapping[name] = best[1]
            mf.write_text(json.dumps(mapping, indent=0), encoding="utf-8")
            if best[1] != daf:
                print(f"{name}: the scan holds {tractate} {best[1]}")
        gts[name] = texts(tractate, mapping[name], d)
    check_hashes(d)
    report: dict = {}
    body: dict = {}
    for mode in ("line", "chunk"):
        tot = {k: [0, 0, 0, 0] for k in STREAMS}
        models: dict = {}
        um = 0
        for name, gt in gts.items():
            lay = json.loads((work / "layout" / (name + ".json")).read_text(encoding="utf-8"))
            lines = [ln for s in lay["segments"] for ln in s["lines"]]
            if mode == "line":
                body[name] = body_lines(lines, gt)
            res, unmatched, by = score_page(body[name], gt, mode == "chunk")
            c = sum(v[2] for v in res.values()) / max(1, sum(v[3] for v in res.values()))
            if c < 0.5:
                if mode == "line":
                    print(f"{name}: only {100 * c:.0f}% of the reference matched; left out (wrong page?)")
                continue
            um += unmatched
            for k, v in res.items():
                for i in range(4):
                    tot[k][i] += v[i]
            for key, v in by.items():
                m = models.setdefault(key, [0, 0])
                m[0] += v[0]
                m[1] += v[1]
        e = sum(t[0] for t in tot.values())
        n = sum(t[1] for t in tot.values())
        report[mode] = {"CER": round(100 * e / max(1, n), 2),
                        **{k: {"CER": round(100 * t[0] / max(1, t[1]), 2),
                               "coverage": round(100 * t[2] / max(1, t[3]), 1)} for k, t in tot.items()},
                        "unmatched": um,
                        "by_model": {f"{k}/{m}": round(100 * v[0] / max(1, v[1]), 2) for (k, m), v in sorted(models.items())}}
    # how the lines are filed, and in which order they are read (the scores
    # above do not see either: they are free of order and stream)
    filing = {"text": 0, "majority": 0, "notes": 0, "margin": 0, "talmud": 0}
    order = {"pairs": 0, "follow": 0, "placed": 0, "in_sequence": 0}
    plain, per_page = [], {}
    for name, gt in gts.items():
        lay = json.loads((work / "layout" / (name + ".json")).read_text(encoding="utf-8"))
        ms = _line_matches(lay, gt)
        f, o = stream_filing(lay, gt, ms), stream_order(lay, gt, ms)
        for k, v in f.items():
            filing[k] += v
        for k, v in o.items():
            order[k] += v
        if not f["talmud"]:
            plain.append(name)
        per_page[name] = {"talmud": f["talmud"], "purity": round(100 * f["majority"] / max(1, f["text"]), 1),
                          "notes": f["notes"], "pairs": o["pairs"], "out_of_order": o["pairs"] - o["follow"],
                          "out_of_sequence": o["placed"] - o["in_sequence"]}
    report["streams"] = {"talmud_pages": filing["talmud"], "of": len(gts),
                         "purity": round(100 * filing["majority"] / max(1, filing["text"]), 1),
                         "notes_in_text_streams": filing["notes"], "text_lines": filing["text"],
                         "text_in_other_streams": filing["margin"], "not_talmud": plain}
    report["order"] = {"follow": round(100 * order["follow"] / max(1, order["pairs"]), 1), "pairs": order["pairs"],
                       "in_sequence": round(100 * order["in_sequence"] / max(1, order["placed"]), 1),
                       "placed": order["placed"]}
    if per_page_out:
        Path(per_page_out).write_text(json.dumps(per_page, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report


def main(argv: list[str]) -> None:
    print(json.dumps(evaluate(argv), ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
