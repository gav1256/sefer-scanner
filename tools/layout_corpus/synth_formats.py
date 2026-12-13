"""More book families for the layout corpus: the page layouts of Jewish
books other than prose, Talmud and Chumash with Rashi (synth.py covers
those). Same page model, degradation and ground truth as synth.py.

    python tools/layout_corpus/synth_formats.py OUT_DIR

Families (a few pages each, text runs on across the pages of a book):

* surround: a main text in square type in the middle of the page with two
  commentaries in Rashi script round it and under it, as Vilna-type
  editions of the Mishnah (Bartenura, Tosafot Yom Tov), Mishneh Torah
  (Maggid Mishneh, Kesef Mishneh) and Shulchan Aruch (Taz, Magen Avraham,
  with Be'er Hetev in two columns at the foot) are printed.
* mikraot: Mikraot Gedolot: pointed verses beside Onkelos, Rashi in two
  columns under them, then Ibn Ezra and Sforno side by side, each with a
  title.
* siddur: pointed prayer text, centred section headings, hymns set as
  centred short lines.
* tanakh: verses with vowels and cantillation in two columns, verse
  letters in bold, chapter headings across both columns.
* rashi_prose: a whole book in Rashi script (a commentary set as prose).
* poetry: pointed poems in centred short lines with stanza gaps; and a
  play in verse (short lines, speaker names), the layout that broke OCR
  of Luzzatto's Migdal Oz.
* modern: modern Hebrew prose (punctuation, dialogue) in David type.

Texts come from Sefaria and from the Ben Yehuda Project (public domain
works only; the API key is read from BENYEHUDA_API_KEY) and are cached
outside the repository.
"""
from __future__ import annotations

import html
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import sefaria as S  # noqa: E402
from synth import (FONTS, H, HEB_NUM, W, Flow, Page, dh_paras, font, running_head,  # noqa: E402
                   wlen)

BY_CACHE = Path(os.environ.get("BENYEHUDA_CACHE", Path.home() / ".cache" / "benyehuda"))
TAAM = re.compile(r"[֑-֯]")


# ------------------------------------------------------------- texts
def benyehuda(work_id: int) -> str:
    """Plain text of a Ben Yehuda Project work (cached)."""
    BY_CACHE.mkdir(parents=True, exist_ok=True)
    p = BY_CACHE / f"{work_id}.txt"
    if not p.exists() or p.stat().st_size == 0:
        url = f"https://benyehuda.org/download/{work_id}.txt"
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    p.write_bytes(r.read())
                break
            except Exception:
                time.sleep(2 + 3 * attempt)
        else:
            raise RuntimeError(url)
    return p.read_text(encoding="utf-8").replace("\r", "")


def by_lines(work_id: int, skip_title=True) -> list[tuple[str, int]]:
    """(line, blank lines before it) for every non-empty line."""
    out, blank = [], 0
    lines = benyehuda(work_id).split("\n")
    for k, l in enumerate(lines):
        l = " ".join(l.replace("־", "־").split())
        if not l:
            blank += 1
            continue
        if not (skip_title and k == 0):
            out.append((l, blank))
        blank = 0
    return out


def tanakh_verses(ref: str) -> list[str]:
    """Verses with vowels and cantillation (paseq and sof pasuq kept as
    printed), maqaf kept."""
    out = []
    for v in S.flat(S.fetch(ref)["text"]):
        v = re.sub("<[^>]+>", "", v)
        v = re.sub(r"\{[^}]*\}", "", html.unescape(v)).replace("\u2009", " ").replace("\u034f", "")
        v = v.replace("\u00a0", " ")
        out.append(" ".join(v.split()))
    return [v for v in out if v]


# ------------------------------------------------------------- layouts
def surround(name, title, main, inner, outer, rng, out, n_pages=3, foot=None, main_size=32,
             main_frac=0.30):
    """main / inner / outer / foot: (stream, column title, paragraphs).
    The main text sits in the middle third of the page, the commentaries
    open above it and take each its half of the page below it."""
    mflow = Flow(main[2])
    iflow, oflow = Flow(inner[2]), Flow(outer[2])
    fflow = Flow(foot[2]) if foot else None
    for n in range(n_pages):
        pg = Page(name, n + 1, rng)
        pg.family = "surround"
        top = running_head(pg, title, 31 + n)
        pg.head_phrase = " ".join(title)
        inner_right = n % 2 == 0
        cl, cr = 150, W - 150
        gw = 0.44 * (cr - cl)
        gx0, gx1 = W / 2 - gw / 2, W / 2 + gw / 2
        side_gap = 30
        cs = rng.choice([22, 23, 24])
        y0 = top + 80
        tf = 26
        icol = (gx1 + side_gap, cr) if inner_right else (cl, gx0 - side_gap)
        ocol = (cl, gx0 - side_gap) if inner_right else (gx1 + side_gap, cr)
        for (stream, t, _), (a, b) in ((inner, icol), (outer, ocol)):
            tw = wlen(t, font("frank_b", tf))
            pg.word_line(t.split(), (a + b) / 2 - tw / 2, (a + b) / 2 + tw / 2, y0, "frank_b", tf, False,
                         "head", "coltitle_" + stream, "coltitle")
        g_top = y0 + 4 * cs * 1.35 + 20
        g_end = mflow.fill(pg, gx0, gx1, g_top + main_size, g_top + main_frac * H, "frank", main_size, 1.45,
                           main[0])
        g_bottom = g_end - main_size * 1.45 + 0.35 * main_size + 24
        bottom = H - 170
        if fflow and not fflow.done():
            bottom = H - 560
            fy = bottom + 60
            pg.d.line([(cl, fy - 40), (cr, fy - 40)], fill=0, width=2)
            tw = wlen(foot[1], font("frank_b", tf))
            pg.word_line(foot[1].split(), W / 2 - tw / 2, W / 2 + tw / 2, fy - 4, "frank_b", tf, False, "head",
                         "coltitle_" + foot[0], "coltitle")
            for a, b in ((W / 2 + 20, cr), (cl, W / 2 - 20)):
                fflow.fill(pg, a, b, fy + 40, H - 170, "rashi", 21, 1.35, foot[0])

        def widen(col, side_right):
            def f(y):
                if y < g_bottom + cs:
                    return col
                return (W / 2 + side_gap / 2, cr) if side_right else (cl, W / 2 - side_gap / 2)
            return f

        iflow.fill(pg, *icol, y0 + 30 + cs, bottom, "rashi", cs, 1.35, inner[0], width_at=widen(icol, inner_right))
        oflow.fill(pg, *ocol, y0 + 30 + cs, bottom, "rashi", cs, 1.35, outer[0],
                   width_at=widen(ocol, not inner_right))
        pg.save(out / f"p{n + 1:03d}.jpg")


def mikraot(name, title, verses, onkelos, rashi, left, right, rng, out, n_pages=3):
    """verses / onkelos: lists per verse; rashi, left, right: (stream,
    title, paragraphs)."""
    vflow = Flow([(f"v{i}", v.split(), 0) for i, v in enumerate(verses)])
    oflow = Flow([(f"o{i}", v.split(), 0) for i, v in enumerate(onkelos)])
    rflow = Flow(rashi[2])
    lflow, rtflow = Flow(left[2]), Flow(right[2])
    for n in range(n_pages):
        pg = Page(name, n + 1, rng)
        pg.family = "mikraot"
        top = running_head(pg, title, 12 + n)
        pg.head_phrase = " ".join(title)
        cl, cr = 150, W - 150
        split = cl + 0.38 * (cr - cl)
        y = top + 90
        y_v = vflow.fill(pg, split + 20, cr, y + 34, y + 560, "frank", 36, 1.8, "verses")
        y_o = oflow.fill(pg, cl, split - 20, y + 28, y_v - 20, "frank", 28, 1.8, "onkelos")
        pg.d.line([(split, y), (split, max(y_v, y_o) - 30)], fill=0, width=1)
        y = max(y_v, y_o) + 10
        pg.d.line([(cl, y - 30), (cr, y - 30)], fill=0, width=2)
        tw = wlen(rashi[1], font("frank_b", 28))
        pg.word_line(rashi[1].split(), W / 2 - tw / 2, W / 2 + tw / 2, y + 8, "frank_b", 28, False, "head",
                     "coltitle_rashi", "coltitle")
        ys = []
        for a, b in ((W / 2 + 22, cr), (cl, W / 2 - 22)):
            ys.append(rflow.fill(pg, a, b, y + 60, y + 600, "rashi", 24, 1.36, "rashi"))
        y = max(ys) + 20
        pg.d.line([(cl, y - 30), (cr, y - 30)], fill=0, width=2)
        for (stream, t, _), fl, (a, b) in ((right, rtflow, (W / 2 + 22, cr)), (left, lflow, (cl, W / 2 - 22))):
            tw = wlen(t, font("frank_b", 28))
            pg.word_line(t.split(), (a + b) / 2 - tw / 2, (a + b) / 2 + tw / 2, y + 8, "frank_b", 28, False,
                         "head", "coltitle_" + stream, "coltitle")
            fl.fill(pg, a, b, y + 60, H - 170, "rashi", 23, 1.36, stream)
        pg.save(out / f"p{n + 1:03d}.jpg")


def centred_book(name, title, items, rng, out, family, n_pages=3, size=36, fname="frank", lead=1.7,
                 heading_size=None):
    """items: ("H", text) a centred bold heading; ("L", text, para) one
    centred short line (a verse of a poem); ("P", text, para) a justified
    paragraph; ("S",) stanza gap."""
    k = 0
    heading_size = heading_size or size + 10
    for n in range(n_pages):
        pg = Page(name, n + 1, rng)
        pg.family = family
        top = running_head(pg, title, 101 + n)
        pg.head_phrase = " ".join(title)
        y = top + 90
        y_max = H - 180
        while k < len(items) and y <= y_max:
            it = items[k]
            if it[0] == "S":
                y += int(size * 0.8)
                k += 1
                continue
            if it[0] == "H":
                if y + heading_size * 3 > y_max:
                    break
                y += int(heading_size * 0.5)
                bold = fname + "_b" if fname + "_b" in FONTS else fname
                pg.word_line(it[1].split(), 150, W - 150, y, bold, heading_size, False, "main", f"H{k}",
                             "heading", align="center")
                y += int(heading_size * 1.8)
                k += 1
                continue
            if it[0] == "L":
                words = it[1].split()
                f = font(fname, size)
                if sum(wlen(w, f) for w in words) > W - 300:  # too long: wrap as a paragraph
                    sub = Flow([(it[2], words, 0)])
                    y = sub.fill(pg, 150, W - 150, y, y_max, fname, size, lead, "main")
                    if not sub.done():
                        items[k] = ("L", " ".join(words[sub.w:]), it[2])
                        break
                else:
                    pg.word_line(words, 150, W - 150, y, fname, size, False, "main", it[2], "body",
                                 align="center")
                    y += size * lead
                k += 1
                continue
            sub = Flow([(it[2], it[1].split(), 0)])
            # the rest of a paragraph carried over from the page before is
            # not indented
            y = sub.fill(pg, 150, W - 150, y, y_max, fname, size, lead, "main",
                         indent=0 if len(it) > 3 else size * 2)
            if not sub.done():
                items[k] = ("P", " ".join(it[1].split()[sub.w:]), it[2], "cont")
                break
            k += 1
        pg.save(out / f"p{n + 1:03d}.jpg")


def tanakh(name, title, chapters, rng, out, n_pages=3):
    """chapters: [(chapter number, verses)]; two columns, verse letter in
    bold at the start of each verse, chapter heading over both columns."""
    paras = []
    for c, vs in chapters:
        paras.append((f"H{c}", ["פרק", HEB_NUM[c]], 0))
        paras += [(f"c{c}v{i}", [HEB_NUM[i + 1]] + v.split(), 1) for i, v in enumerate(vs)]
    flow = Flow(paras)
    size, lead, gutter = 32, 1.75, 50
    mid = W / 2
    for n in range(n_pages):
        pg = Page(name, n + 1, rng)
        pg.family = "tanakh"
        top = running_head(pg, title, 211 + n)
        pg.head_phrase = " ".join(title)
        y0 = top + 90
        pg.d.line([(mid, y0 - 30), (mid, H - 170)], fill=0, width=1)
        for (a, b) in ((mid + gutter / 2, W - 150), (150, mid - gutter / 2)):
            y = y0
            while not flow.done() and y <= H - 180:
                pid, words, _ = flow.paras[flow.i]
                if pid.startswith("H") and flow.w == 0:
                    if y + size * 4 > H - 180:
                        break
                    y += int(size * 0.5) if y > y0 else 0
                    pg.word_line(words, a, b, y, "frank_b", size + 8, False, "main", pid, "heading", align="center")
                    y += int((size + 8) * 1.7)
                    flow.i += 1
                    continue
                nxt = next((k for k in range(flow.i, len(flow.paras)) if flow.paras[k][0].startswith("H")),
                           len(flow.paras))
                sub = Flow(flow.paras[:nxt])
                sub.i, sub.w = flow.i, flow.w
                y = sub.fill(pg, a, b, y, H - 180, "frank", size, lead, "main")
                flow.i, flow.w = sub.i, sub.w
                if flow.i < nxt:
                    break
        pg.save(out / f"p{n + 1:03d}.jpg")


# ------------------------------------------------------------- books
def poem_items(work_id, pid):
    items = [("H", benyehuda(work_id).split("\n")[0].split(" מאת ")[0])]
    for k, (l, blank) in enumerate(by_lines(work_id)):
        if blank >= 2 and len(items) > 1:
            items.append(("S",))
        items.append(("L", l, f"{pid}{k}"))
    return items


def main(out_root: Path, seed=11):
    rng = random.Random(seed)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = []

    def mk(name, source, family):
        p = out_root / name
        p.mkdir(exist_ok=True)
        manifest.append({"book": name, "source": source, "family": family})
        return p

    def P(ref, prefix, version="hebrew"):
        return [(f"{prefix}{i}", t.split(), 0) for i, t in enumerate(S.paragraphs(ref, version))]

    def D(ref, prefix):
        return dh_paras(S.paragraphs(ref), prefix)

    # Mishnah with Bartenura and Tosafot Yom Tov
    for tr, heb, ch in (("Berakhot", "ברכות", 2), ("Shabbat", "שבת", 7)):
        name = f"surround-mishnah-{tr.lower()}-{ch}"
        main_ = [(f"m{i}", [f"({HEB_NUM[i + 1]})"] + t.split(), 1)
                 for i, t in enumerate(S.paragraphs(f"Mishnah {tr} {ch}"))]
        surround(name, ["משניות", "מסכת", heb, "פרק", HEB_NUM[ch]],
                 ("mishnah", "", main_), ("bartenura", "רבינו עובדיה מברטנורה", D(f"Bartenura on Mishnah {tr} {ch}", "b")),
                 ("tyt", "תוספות יום טוב", D(f"Tosafot Yom Tov on Mishnah {tr} {ch}", "t")),
                 rng, mk(name, f"Mishnah {tr} {ch} + Bartenura + Tosafot Yom Tov", "surround"))
    # Mishneh Torah with Maggid Mishneh and Kesef Mishneh
    for hil, heb, ch in (("Sabbath", "שבת", 5), ("Leavened and Unleavened Bread", "חמץ ומצה", 3)):
        name = f"surround-rambam-{hil.split()[0].lower()}-{ch}"
        main_ = [(f"m{i}", [HEB_NUM[i + 1]] + t.split(), 1)
                 for i, t in enumerate(S.paragraphs(f"Mishneh Torah, {hil} {ch}"))]
        surround(name, ["הלכות", *heb.split(), "פרק", HEB_NUM[ch]], ("rambam", "", main_),
                 ("maggid", "מגיד משנה", D(f"Maggid Mishneh on Mishneh Torah, {hil} {ch}", "mm")),
                 ("kesef", "כסף משנה", D(f"Kessef Mishneh on Mishneh Torah, {hil} {ch}", "km")),
                 rng, mk(name, f"Mishneh Torah {hil} {ch} + Maggid Mishneh + Kesef Mishneh", "surround"),
                 main_size=30, main_frac=0.34)
    # Shulchan Aruch with Taz, Magen Avraham, Be'er Hetev at the foot
    for si in (128, 90):
        name = f"surround-sa-oc-{si}"
        main_ = [(f"m{i}", [HEB_NUM[i + 1]] + t.split(), 1)
                 for i, t in enumerate(S.paragraphs(f"Shulchan Arukh, Orach Chayim {si}"))]
        surround(name, ["אורח", "חיים", "סימן", HEB_NUM[si - 100] if si > 100 else HEB_NUM[si]],
                 ("sa", "", main_),
                 ("taz", "טורי זהב", D(f"Turei Zahav on Shulchan Arukh, Orach Chayim {si}", "tz")),
                 ("ma", "מגן אברהם", D(f"Magen Avraham {si}", "ma")), rng,
                 mk(name, f"Shulchan Arukh OC {si} + Taz + Magen Avraham + Ba'er Hetev", "surround"),
                 foot=("bh", "באר היטב", D(f"Ba'er Hetev on Shulchan Arukh, Orach Chayim {si}", "bh")),
                 main_size=30, main_frac=0.22)
    # Mikraot Gedolot
    for book, heb, ch in (("Genesis", "בראשית", 18), ("Exodus", "שמות", 14)):
        name = f"mikraot-{book.lower()}-{ch}"
        verses = S.paragraphs(f"{book} {ch}", keep_nikud=True)
        onk = S.paragraphs(f"Onkelos {book} {ch}", keep_nikud=True)
        mikraot(name, ["מקראות", "גדולות", heb, "פרק", HEB_NUM[ch]], verses, onk,
                ("rashi", "רש\"י", D(f"Rashi on {book} {ch}", "r")),
                ("sforno", "ספורנו", D(f"Sforno on {book} {ch}", "s")),
                ("ibnezra", "אבן עזרא", D(f"Ibn Ezra on {book} {ch}", "ie")),
                rng, mk(name, f"{book} {ch} + Onkelos, Rashi, Ibn Ezra, Sforno", "mikraot"))
    # Siddur: pointed text, headings, hymns in centred lines
    base = "Siddur Ashkenaz, Weekday, Shacharit, "
    items = []
    for sec, heb, hymn in (("Preparatory Prayers, Adon Olam", "אדון עולם", True),
                           ("Preparatory Prayers, Yigdal", "יגדל", True),
                           ("Preparatory Prayers, Morning Blessings", "ברכות השחר", False),
                           ("Pesukei Dezimra, Barukh She'amar", "ברוך שאמר", False),
                           ("Pesukei Dezimra, Ashrei", "אשרי", False)):
        items.append(("H", heb))
        for i, t in enumerate(S.paragraphs(base + sec, keep_nikud=True)):
            items.append(("L" if hymn else "P", t, f"{heb}{i}"))
    name = "siddur-shacharit"
    centred_book(name, ["סדר", "תפלה"], items, rng, mk(name, "Siddur Ashkenaz, Shacharit", "siddur"), "siddur",
                 n_pages=4, size=36, lead=1.75)
    # Tanakh with vowels and cantillation
    for book, heb, chs in (("Psalms", "תהלים", (19, 20, 21, 22)), ("Isaiah", "ישעיה", (40, 41))):
        name = f"tanakh-{book.lower()}"
        tanakh(name, [heb], [(c, tanakh_verses(f"{book} {c}")) for c in chs], rng,
               mk(name, f"{book} {chs[0]}-{chs[-1]} (Miqra according to the Masorah)", "tanakh"))
    # a book wholly in Rashi script
    for ref, heb in (("Kli Yakar on Genesis 18", ["כלי", "יקר", "וירא"]),
                     ("Sforno on Exodus 12", ["ספורנו", "בא"])):
        name = "rashi-prose-" + ref.split()[0].lower()
        items = [("P", " ".join(w), pid) for pid, w, _ in D(ref, "k")]
        centred_book(name, heb, items, rng, mk(name, ref, "rashi_prose"), "rashi_prose", n_pages=3, size=30,
                     fname="rashi", lead=1.45)
    # poems (Bialik) and a play in verse (Luzzatto, Migdal Oz)
    items = poem_items(6243, "a") + poem_items(2103, "b")
    name = "poetry-bialik"
    centred_book(name, ["שירים"], items, rng, mk(name, "Bialik: Al ha-Shechita, Levadi (Ben Yehuda Project)",
                                                  "poetry"), "poetry", n_pages=3, size=36, lead=1.9)
    lines = by_lines(8443)
    start = next(i for i, (l, _) in enumerate(lines) if S.NIKUD.sub("", l).startswith("פי המדבר"))
    items = [("H", "מבוא המשל")]
    for k, (l, blank) in enumerate(lines[start:start + 160]):
        if blank >= 2:
            items.append(("S",))
        if len(l.split()) <= 3 and not re.search("[ְ-ּ]", l):
            items.append(("H", l))  # speaker name (unpointed, short)
        else:
            items.append(("L", l, f"v{k}"))
    name = "poetry-migdal-oz"
    centred_book(name, ["מגדל", "עז"], items, rng, mk(name, "Luzzatto: Migdal Oz (Ben Yehuda Project)", "poetry"),
                 "poetry", n_pages=3, size=34, lead=1.8, heading_size=32)
    # modern prose (Steinberg, Ha-Iveret)
    paras, cur = [], []
    for l, blank in by_lines(10313):
        if blank and cur:
            paras.append(" ".join(cur))
            cur = []
        cur.append(l)
    paras.append(" ".join(cur))
    items = [("H", "א")] + [("P", p, f"p{i}") for i, p in enumerate(paras[1:])]
    name = "modern-steinberg"
    centred_book(name, ["העוורת"], items, rng, mk(name, "Steinberg: Ha-Iveret (Ben Yehuda Project)", "modern"),
                 "modern", n_pages=3, size=34, fname="david", lead=1.5)
    (out_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
