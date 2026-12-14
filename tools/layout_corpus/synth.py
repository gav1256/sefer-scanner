"""Synthetic sefer pages with exact ground truth, from Sefaria text.

Each page is typeset the way printed sefarim are (right to left, justified,
running heads in pieces, a page number at the outer corner, chapter
headings, footnotes, two columns, a Vilna-style Talmud page, Chumash with
Rashi below) and then degraded to about the quality of a vFlat scan (a hair
of skew, blur, noise, paper tone, uneven light, JPEG). The ground truth
records, for every printed line: its text, box, stream, paragraph (ids run
across pages, so a paragraph that goes on over a column or page keeps its
id), and role (head / heading / body / foot / pageno / coltitle).

python tools/layout_corpus/synth.py OUT_DIR -> OUT_DIR/<book>/pNNN.jpg + pNNN.gt.json

Texts are fetched from Sefaria when it runs and cached outside the repo;
no book text or page image is kept in the repository. Fonts: culmus
(Frank Ruehl, David) and Noto Rashi Hebrew (fonts-noto-extra).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
import sefaria as S  # noqa: E402

CULMUS = Path("/usr/share/fonts/truetype/culmus")
NOTO = Path("/usr/share/fonts/truetype/noto")
FONTS = {
    "frank": CULMUS / "FrankRuehlCLM-Medium.ttf",
    "frank_b": CULMUS / "FrankRuehlCLM-Bold.ttf",
    "david": CULMUS / "DavidCLM-Medium.otf",
    "david_b": CULMUS / "DavidCLM-Bold.otf",
    "rashi": NOTO / "NotoRashiHebrew-Regular.ttf",
    "rashi_b": NOTO / "NotoRashiHebrew-Bold.ttf",
    "taamey": CULMUS / "FrankRuehlCLM-Medium.ttf",
}
W, H = 1700, 2400
_fc: dict = {}


def font(name, size):
    k = (name, size)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(str(FONTS[name]), size)
        _fc[k]._fallback = font("frank_b" if name.endswith("_b") else "frank", size) if name.startswith("rashi") else None
    return _fc[k]


def _runs(word, f):
    """Noto Rashi Hebrew has Hebrew letters only: punctuation (quotes,
    brackets, stops) is set in Frank Ruehl at the same size, as the
    printers' Rashi fonts carry it. Returns [(text, font)] in logical
    order."""
    if getattr(f, "_fallback", None) is None:
        return [(word, f)]
    out = []
    for ch in word:
        g = f if "\u0590" <= ch <= "\u05ff" or "\ufb1d" <= ch <= "\ufb4f" else f._fallback
        if out and out[-1][1] is g:
            out[-1] = (out[-1][0] + ch, g)
        else:
            out.append((ch, g))
    return out


# A word may carry a raised note marker after it: "word" + MARK_SEP + "יב"
# (only the note books of notes_corpus() make such words). The marker is
# set small and raised, as a footnote call is.
MARK_SEP = "\ue000"
MARK_SIZE, MARK_RISE = 0.58, 0.40
MARK_GAP = [0.06]      # white between a word and its marker, in type sizes (book_notes sets it per book)


def _mark_font(f):
    name = next(k for k, v in _fc.items() if v is f)[0]
    name = name[:-2] if name.endswith("_b") else name
    return font("frank" if name.startswith("rashi") else name, max(8, round(f.size * MARK_SIZE)))


def wlen(word, f):
    if MARK_SEP in word:
        word, mark = word.split(MARK_SEP)
        return wlen(word, f) + MARK_GAP[0] * f.size + _mark_font(f).getlength(mark, direction="rtl")
    return sum(g.getlength(t, direction="rtl") for t, g in _runs(word, f))


def draw_word(d, x_right, y, word, f):
    """Draw a word right to left ending at x_right (its right edge).
    Returns the box of its raised marker, if it has one."""
    mark = None
    if MARK_SEP in word:
        word, mark = word.split(MARK_SEP)
    x = x_right
    for t, g in _runs(word, f):
        w = g.getlength(t, direction="rtl")
        d.text((x - w, y), t, font=g, fill=0, direction="rtl", anchor="ls")
        x -= w
    if mark:
        g = _mark_font(f)
        w = g.getlength(mark, direction="rtl")
        x -= MARK_GAP[0] * f.size
        yb = y - MARK_RISE * f.size
        d.text((x - w, yb), mark, font=g, fill=0, direction="rtl", anchor="ls")
        return [int(x - w), int(yb - 0.78 * g.size), int(x), int(yb + 0.1 * g.size)]
    return None


class Page:
    def __init__(self, book, no, rng):
        self.book, self.no, self.rng = book, no, rng
        self.im = Image.new("L", (W, H), 255)
        self.d = ImageDraw.Draw(self.im)
        self.lines = []  # ground truth

    def word_line(self, words, x0, x1, y, fname, size, justify, stream, para, role, bold_n=0,
                  align="right"):
        """Draw words right to left between x0 and x1 with baseline y. bold_n:
        that many first words in the bold face."""
        fs = [font(fname + "_b" if i < bold_n and fname + "_b" in FONTS else fname, size)
              for i in range(len(words))]
        ws = [wlen(w, f) for w, f in zip(words, fs)]
        sp = font(fname, size).getlength(" ")
        natural = sum(ws) + sp * (len(words) - 1)
        gap = sp
        if justify and len(words) > 1:
            gap = (x1 - x0 - sum(ws)) / (len(words) - 1)
        if align == "center":
            x = x1 - (x1 - x0 - natural) / 2
        elif align == "left":
            x = x0 + natural
        else:
            x = x1
        right = x
        marks = []
        for i, (w, f, ww) in enumerate(zip(words, fs, ws)):
            mb = draw_word(self.d, x, y, w, f)
            if mb:
                marks.append({"text": w.split(MARK_SEP)[1], "bbox": mb, "after": i})
            x -= ww + gap
        left = x + gap
        asc = int(0.78 * size)
        self.lines.append({"text": " ".join(w.split(MARK_SEP)[0] for w in words),
                           "bbox": [int(left), int(y - asc), int(right), int(y + 0.28 * size)],
                           "stream": stream, "para": para, "role": role, "size": size,
                           "font": fname})
        if marks:
            self.lines[-1]["marks"] = marks

    def save(self, out: Path):
        rng = self.rng
        im = self.im
        # vFlat-like: flat page, a hair of skew, soft focus, sensor noise,
        # paper tone, light falling off to one side, JPEG
        ang = rng.uniform(-0.35, 0.35)
        im = im.rotate(ang, resample=Image.BICUBIC, fillcolor=255)
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.0)))
        a = np.asarray(im, np.float32) / 255.0
        paper = rng.uniform(0.88, 0.97)
        ink = rng.uniform(0.05, 0.18)
        a = ink + (paper - ink) * a
        gx = np.linspace(0, 1, W)[None, :] * rng.uniform(-0.06, 0.06)
        gy = np.linspace(0, 1, H)[:, None] * rng.uniform(-0.04, 0.04)
        a = a + gx + gy + np.random.default_rng(rng.randint(0, 10**6)).normal(0, 0.025, a.shape)
        rgb = np.stack([a * 1.0, a * 0.985, a * 0.95], -1)
        Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(out, quality=88)
        # boxes follow the rotation (about the centre)
        t = np.deg2rad(ang)
        c, s = np.cos(t), np.sin(t)

        def rot(x, y):
            dx, dy = x - W / 2, y - H / 2
            return W / 2 + c * dx + s * dy, H / 2 - s * dx + c * dy

        for l in self.lines + [m for l in self.lines for m in l.get("marks", [])]:
            x0, y0, x1, y1 = l["bbox"]
            pts = [rot(x, y) for x in (x0, x1) for y in (y0, y1)]
            l["bbox"] = [int(min(p[0] for p in pts)), int(min(p[1] for p in pts)),
                         int(max(p[0] for p in pts)), int(max(p[1] for p in pts))]
        gt = {"book": self.book, "page": self.no, "size": [W, H], "lines": self.lines,
              "family": self.family, "head_phrase": self.head_phrase}
        out.with_suffix(".gt.json").write_text(json.dumps(gt, ensure_ascii=False, indent=0), encoding="utf-8")


# ------------------------------------------------------------- text flow
class Flow:
    """Paragraphs to set, consumed as columns fill. Each paragraph is
    (para id, words, number of bold words at its start)."""

    def __init__(self, paras):
        self.paras = list(paras)
        self.i = 0      # paragraph
        self.w = 0      # word within it

    def done(self):
        return self.i >= len(self.paras)

    def fill(self, page, x0, x1, y, y_max, fname, size, lead, stream, indent=0, para_gap=0.0,
             width_at=None):
        """Set lines from y (baseline of first line) down to y_max; returns
        the y after the last line. width_at(y) -> (x0, x1) overrides the
        column edges for a line (text that wraps round a block)."""
        f = font(fname, size)
        sp = f.getlength(" ")
        pitch = size * lead
        while not self.done() and y <= y_max:
            pid, words, bold = self.paras[self.i]
            a, b = width_at(y) if width_at else (x0, x1)
            first = self.w == 0
            right = b - (indent if first and indent else 0)
            line, wsum = [], 0
            k = self.w
            while k < len(words):
                fk = font(fname + "_b", size) if k < bold and fname + "_b" in FONTS else f
                ww = wlen(words[k], fk)
                if line and wsum + sp * len(line) + ww > right - a:
                    break
                line.append(words[k])
                wsum += ww
                k += 1
            if not line:  # one word wider than the column
                line, k = [words[k]], k + 1
            last = k >= len(words)
            page.word_line(line, a, right, y, fname, size, not last, stream, pid, "body",
                           bold_n=max(0, bold - self.w))
            self.w = k
            y += pitch
            if last:
                self.i += 1
                self.w = 0
                y += para_gap * size
        return y


def dh_paras(texts, prefix):
    """Commentary paragraphs: the words before the dash (the dibbur
    hamatchil) in bold."""
    out = []
    for j, t in enumerate(texts):
        words = t.split()
        bold = 0
        for k, w in enumerate(words[:14]):
            if w in ("–", "-", "—") or w.endswith(".") or w.endswith(":"):
                bold = k + 1 if w not in ("–", "-", "—") else k
                break
        out.append((f"{prefix}{j}", [w for w in words if w not in ("–", "-", "—")], bold))
    return out


def _heb(n):
    ones = ["", "א", "ב", "ג", "ד", "ה", "ו", "ז", "ח", "ט"]
    tens = ["", "י", "כ", "ל", "מ", "נ", "ס", "ע", "פ", "צ"]
    t, o = divmod(n, 10)
    s = tens[t] + ones[o]
    return {"יה": "טו", "יו": "טז"}.get(s, s)


HEB_NUM = [_heb(n) for n in range(100)]


def running_head(page, words, pageno, size=40, corner_title=None, fname="frank_b"):
    """Head row: the title words centred (spread out so OCR may see them as
    pieces), the page number at the outer corner, an optional section title
    at the inner corner. Returns the phrase in reading order."""
    y = 130
    outer_left = page.no % 2 == 0  # alternate pages: number left / right
    f = font(fname, size)
    # spread the title: wide gaps between words, as some sefarim set it
    gap = page.rng.choice([1.0, 2.5, 4.0]) * f.getlength(" ")
    widths = [wlen(w, f) for w in words]
    total = sum(widths) + gap * (len(words) - 1)
    x = W / 2 + total / 2
    for w, ww in zip(words, widths):
        page.word_line([w], x - ww, x, y, fname, size, False, "head", "head", "head")
        x -= ww + gap
    num = str(pageno)
    nf = font("frank", size - 6)
    nw = nf.getlength(num, direction="rtl")
    nx = 150 if outer_left else W - 150 - nw
    page.d.text((nx, y), num, font=nf, fill=0, anchor="ls", direction="rtl")
    page.lines.append({"text": num, "bbox": [int(nx), int(y - 0.75 * (size - 6)), int(nx + nw), int(y + 4)],
                       "stream": "head", "para": "pageno", "role": "pageno", "size": size - 6})
    if corner_title:
        cw = sum(wlen(w, font("frank", size - 8)) for w in corner_title) + 12 * len(corner_title)
        if outer_left:
            page.word_line(corner_title, W - 150 - cw, W - 150, y, "frank", size - 8, False, "head", "corner",
                           "head")
        else:
            page.word_line(corner_title, 150, 150 + cw, y, "frank", size - 8, False, "head", "corner", "head")
    rule_y = y + 22
    page.d.line([(140, rule_y), (W - 140, rule_y)], fill=0, width=2)
    return rule_y


# ------------------------------------------------------------- families
def book_prose(name, paras, title, chapter_titles, rng, out, n_pages=4, notes=None, fname="frank",
               indent=True, heb_pageno=False):
    """One column of prose; chapter headings (a paragraph whose id starts
    with "H" is a centred heading); optional footnotes."""
    flow = Flow(paras)
    nflow = Flow(notes) if notes else None
    size = rng.choice([34, 36, 38])
    lead = rng.choice([1.45, 1.55, 1.65])
    for n in range(n_pages):
        pg = Page(name, n + 1, rng)
        pg.family = "prose"
        pageno = ["יז", "יח", "יט", "כ", "כא"][n] if heb_pageno else 17 + n
        top = running_head(pg, title, pageno, corner_title=chapter_titles if rng.random() < 0.5 else None)
        pg.head_phrase = " ".join(title)
        y = top + 90
        foot_top = H - 160
        if nflow and not nflow.done():
            foot_top = H - 520
            pg.d.line([(W - 150 - 500, foot_top - 40), (W - 150, foot_top - 40)], fill=0, width=2)
            nflow.fill(pg, 150, W - 150, foot_top, H - 150, fname, size - 10, 1.4, "notes", para_gap=0.1)
        y_max = foot_top - 60 - size
        while not flow.done() and y <= y_max:
            pid, words, _ = flow.paras[flow.i]
            if pid.startswith("H") and flow.w == 0:
                # a chapter heading: centred, larger, bold, with space round it
                hs = size + 14
                if y + hs * 3 > y_max:
                    break
                y += int(hs * 0.6) if y > top + 120 else 0
                pg.word_line(words, 150, W - 150, y, fname + "_b" if fname + "_b" in FONTS else fname, hs,
                             False, "main", pid, "heading", align="center")
                y += int(hs * 1.9)
                flow.i += 1
                continue
            # body up to the next heading
            nxt = next((k for k in range(flow.i, len(flow.paras)) if flow.paras[k][0].startswith("H")),
                       len(flow.paras))
            sub = Flow(flow.paras[:nxt])
            sub.i, sub.w = flow.i, flow.w
            y = sub.fill(pg, 150, W - 150, y, y_max, fname, size, lead, "main",
                         indent=size * 2 if indent else 0, para_gap=0.0 if indent else 0.5)
            flow.i, flow.w = sub.i, sub.w
            if flow.i < nxt:
                break
        pg.save(out / f"p{n + 1:03d}.jpg")


def book_notes(name, paras, note_texts, title, rng, out, n_pages=4, first=1, digits=False, fname="frank",
               every=(22, 55), gap=0.06):
    """Prose with footnotes called from the text: a raised numeral after a
    word (Hebrew letters, or digits), and at the foot of the same page the
    note that opens with that numeral and a stop. Ground truth: each main
    line's "marks" (text, bbox, the word it follows), and each note's
    lines under the paragraph id "n<number>"."""
    label = (lambda v: str(v)) if digits else _heb_num
    MARK_GAP[0] = gap
    # a marker after a word every so often (not after a heading, nor the last word of a paragraph)
    n, gap, marked = first, rng.randint(*every), []
    for pid, words, bold in paras:
        words = list(words)
        if not pid.startswith("H"):
            for i in range(len(words) - 1):
                gap -= 1
                if gap <= 0 and len(words[i]) >= 2:
                    words[i] += MARK_SEP + label(n)
                    n, gap = n + 1, rng.randint(*every)
        marked.append((pid, words, bold))
    flow = Flow(marked)
    size = rng.choice([34, 36, 38])
    lead = rng.choice([1.5, 1.6])
    nsize, nlead = size - 10, 1.4
    npitch = nsize * nlead
    k = 0
    for pn in range(n_pages):
        pg = Page(name, pn + 1, rng)
        pg.family = "notes"
        top = running_head(pg, title, 31 + pn)
        pg.head_phrase = " ".join(title)
        y = top + 90
        y_max = H - 150 - rng.choice([560, 640, 720])
        while not flow.done() and y <= y_max:
            pid, words, _ = flow.paras[flow.i]
            if pid.startswith("H") and flow.w == 0:
                hs = size + 14
                if y + hs * 3 > y_max:
                    break
                y += int(hs * 0.6) if y > top + 120 else 0
                pg.word_line(words, 150, W - 150, y, fname + "_b", hs, False, "main", pid, "heading", align="center")
                y += int(hs * 1.9)
                flow.i += 1
                continue
            nxt = next((j for j in range(flow.i, len(flow.paras)) if flow.paras[j][0].startswith("H")),
                       len(flow.paras))
            sub = Flow(flow.paras[:nxt])
            sub.i, sub.w = flow.i, flow.w
            y = sub.fill(pg, 150, W - 150, y, y_max, fname, size, lead, "main", indent=size * 2)
            flow.i, flow.w = sub.i, sub.w
            if flow.i < nxt:
                break
        # the notes of the markers set on this page, in the room under the rule
        called = [m["text"] for l in pg.lines for m in l.get("marks", [])]
        foot_top = int(y - size * lead + 0.28 * size) + 110
        pg.d.line([(W - 150 - 500, foot_top - 40), (W - 150, foot_top - 40)], fill=0, width=2)
        room = max(len(called), int((H - 150 - foot_top) / npitch) + 1)
        f = font(fname, nsize)
        per_line = (W - 300) / (f.getlength("מילה ") or 1)
        ny = foot_top
        for j, lab in enumerate(called):
            lines_left = room - (len(called) - j - 1)       # every later note keeps a line
            want = min(lines_left, rng.choice([1, 2, 2, 3]))
            text = note_texts[k % len(note_texts)].split()
            k += 1
            words = [lab + "."] + text[:max(3, int(per_line * (want - rng.uniform(0.2, 0.7))))]
            nf = Flow([(f"n{lab}", words, 1)])
            before = len(pg.lines)
            ny = nf.fill(pg, 150, W - 150, ny, H - 100, fname, nsize, nlead, "notes")
            room -= len(pg.lines) - before
        pg.save(out / f"p{pn + 1:03d}.jpg")


def _heb_num(n):
    """n (1-499) in Hebrew letters."""
    h, r = divmod(n, 100)
    return "".join(["", "ק", "ר", "ש", "ת"][h]) + _heb(r)


def notes_corpus(out_root: Path, seed=11):
    """Books whose footnotes are called by raised numerals in the text, with
    the truth of every marker and note (book_notes). Kept apart from main():
    the regression baseline is made on main()'s books."""
    rng = random.Random(seed)
    out_root.mkdir(parents=True, exist_ok=True)
    notes = [t for c in (20, 21, 22, 23) for t in S.paragraphs(f"Kitzur Shulchan Arukh {c}")]
    manifest = []
    # markers set off from their word (gap 0.12-0.16 of the type size), and set tight against it (0.06)
    for ch, first, digits, fname, gap in ((2, 1, False, "frank", 0.14), (4, 12, False, "david", 0.06),
                                          (6, 154, False, "frank", 0.12), (8, 1, True, "frank", 0.16),
                                          (10, 37, True, "david", 0.12), (13, 88, False, "frank", 0.06)):
        ps = []
        for c in (ch, ch + 1):
            ps.append((f"H{c}", ["פרק", HEB_NUM[c]], 0))
            ps += [(f"c{c}p{i}", t.split(), 0) for i, t in enumerate(S.paragraphs(f"Mesilat Yesharim {c}"))]
        name = f"notes-mesilat-{ch}"
        d = out_root / name
        d.mkdir(exist_ok=True)
        book_notes(name, ps, notes, ["מסילת", "ישרים"], rng, d, first=first, digits=digits, fname=fname, gap=gap)
        manifest.append({"book": name, "source": f"Mesilat Yesharim {ch} + Kitzur notes", "family": "notes",
                         "first_note": first, "digits": digits, "marker_gap": gap})
    (out_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")


def book_twocol(name, paras, title, rng, out, n_pages=4):
    """Two columns, seif letters in bold opening each paragraph; text runs
    from the right column into the left and on to the next page."""
    flow = Flow(paras)
    size = rng.choice([30, 32])
    lead = rng.choice([1.4, 1.5])
    gutter = 50
    mid = W / 2
    for n in range(n_pages):
        pg = Page(name, n + 1, rng)
        pg.family = "twocol"
        top = running_head(pg, title, 41 + n)
        pg.head_phrase = " ".join(title)
        y0 = top + 80
        if rng.random() < 0.5:
            pg.d.line([(mid, y0 - 30), (mid, H - 170)], fill=0, width=1)
        for (a, b) in ((mid + gutter / 2, W - 150), (150, mid - gutter / 2)):  # right column first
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
                y = sub.fill(pg, a, b, y, H - 180, "frank", size, lead, "main", indent=0, para_gap=0.35)
                flow.i, flow.w = sub.i, sub.w
                if flow.i < nxt:
                    break
        pg.save(out / f"p{n + 1:03d}.jpg")


def page_talmud(name, no, daf, rashi, tosafot, gemara, tractate, chapter, rng, out):
    """A Vilna-style page: Gemara in the middle, Rashi on the inner side,
    Tosafot on the outer side, both in Rashi script, opening four lines
    above the Gemara and widening below it. Column titles over the
    commentaries, the daf at the outer corner."""
    pg = Page(name, no, rng)
    pg.family = "talmud"
    amud_b = daf.endswith("b")
    # amud a: the inner side (binding) is on the right
    inner_right = not amud_b
    y_head = 130
    f = font("frank_b", 40)
    head = [chapter, tractate]  # e.g. "פרק ראשון", "ברכות"
    # head phrase pieces spread over the middle
    text_w = sum(wlen(w, f) for w in " ".join(head).split()) + 60
    x = W / 2 + text_w / 2
    phrase = []
    for piece in head:
        ws = piece.split()
        pw = sum(wlen(w, f) for w in ws) + f.getlength(" ") * (len(ws) - 1)
        pg.word_line(ws, x - pw, x, y_head, "frank_b", 40, False, "head", "head", "head")
        phrase += ws
        x -= pw + 60
    pg.head_phrase = " ".join(phrase)
    dafno = daf  # "2a" -> printed as Hebrew daf letter with amud mark; GT keeps "2a" text
    num = HEB_NUM[int(daf[:-1])] + ("." if not amud_b else ":")
    nf = font("frank_b", 40)
    nx = 150 if amud_b else W - 150 - nf.getlength(num, direction="rtl")
    pg.word_line([num], nx, nx + nf.getlength(num, direction="rtl"), y_head, "frank_b", 40, False, "head", "pageno",
                 "pageno")
    # columns
    cl, cr = 150, W - 150
    gw = 0.42 * (cr - cl)
    gx0, gx1 = W / 2 - gw / 2, W / 2 + gw / 2
    side_gap = 30
    rs, gs = 24, 33
    y0 = y_head + 95
    # column titles over the commentaries (small)
    left_title, right_title = ("תוספות", "רש\"י") if inner_right else ("רש\"י", "תוספות")
    tf = font("frank_b", 26)
    for t, (a, b), st in ((right_title, (gx1 + side_gap, cr), "right"), (left_title, (cl, gx0 - side_gap), "left")):
        tw = wlen(t, tf)
        pg.word_line([t], (a + b) / 2 - tw / 2, (a + b) / 2 + tw / 2, y0 - 40, "frank_b", 26, False, "head",
                     "coltitle_" + ("rashi" if (st == "right") == inner_right else "tosafot"), "coltitle")
    g_top = y0 + 4 * rs * 1.35
    mark = len(pg.lines)
    for gs in (33, 31, 29, 27, 25, 23):
        # the Gemara takes at most about two thirds of the page
        del pg.lines[mark:]
        probe = Page(name, no, rng)
        gflow = Flow([(f"g{daf}_{i}", t.split(), 1 if i == 0 else 0) for i, t in enumerate(gemara)])
        gflow.fill(probe, gx0, gx1, g_top + gs, 0.68 * H, "frank", gs, 1.42, "gemara")
        if gflow.done():
            break
    gflow = Flow([(f"g{daf}_{i}", t.split(), 1 if i == 0 else 0) for i, t in enumerate(gemara)])
    g_end = gflow.fill(pg, gx0, gx1, g_top + gs, H - 200, "frank", gs, 1.42, "gemara", para_gap=0.0)
    g_bottom = g_end - gs * 1.42 + 0.35 * gs + 20
    rflow = Flow(dh_paras(rashi, f"r{daf}_"))
    tflow = Flow(dh_paras(tosafot, f"t{daf}_"))
    inner = (gx1 + side_gap, cr) if inner_right else (cl, gx0 - side_gap)
    outer = (cl, gx0 - side_gap) if inner_right else (gx1 + side_gap, cr)

    def widen(col):
        a, b = col
        def f(y):
            if y < g_bottom + rs:
                return a, b
            # below the Gemara each commentary takes its half of the page
            if col == inner:
                return (W / 2 + side_gap / 2, cr) if inner_right else (cl, W / 2 - side_gap / 2)
            return (cl, W / 2 - side_gap / 2) if inner_right else (W / 2 + side_gap / 2, cr)
        return f

    mark = len(pg.lines)
    for rs_try in [r for r in (26, 25, 24, 23, 22, 21, 20, 19, 18, 17) if r <= 0.78 * gs] or [17]:
        del pg.lines[mark:]
        probe = Page(name, no, rng)
        rflow = Flow(dh_paras(rashi, f"r{daf}_"))
        tflow = Flow(dh_paras(tosafot, f"t{daf}_"))
        rflow.fill(probe, *inner, y0 + rs_try, H - 170, "rashi", rs_try, 1.35, "rashi", width_at=widen(inner))
        tflow.fill(probe, *outer, y0 + rs_try, H - 170, "rashi", rs_try, 1.35, "tosafot", width_at=widen(outer))
        if rflow.done() and tflow.done():
            break
    rflow = Flow(dh_paras(rashi, f"r{daf}_"))
    tflow = Flow(dh_paras(tosafot, f"t{daf}_"))
    rflow.fill(pg, *inner, y0 + rs_try, H - 170, "rashi", rs_try, 1.35, "rashi", para_gap=0.0, width_at=widen(inner))
    tflow.fill(pg, *outer, y0 + rs_try, H - 170, "rashi", rs_try, 1.35, "tosafot", para_gap=0.0, width_at=widen(outer))
    pg.continues = {"rashi": not rflow.done(), "tosafot": not tflow.done(), "gemara": not gflow.done()}
    if any(pg.continues.values()):
        print("  (talmud page overflows)", name, daf, pg.continues)
    pg.save(out / f"p{no:03d}.jpg")


def book_chumash(name, verses, rashi, parsha, rng, out, n_pages=3):
    """Pointed verse text on top, Rashi in two columns below."""
    vflow = Flow([(f"v{i}", v.split(), 0) for i, v in enumerate(verses)])
    rflow = Flow(dh_paras(rashi, "r"))
    for n in range(n_pages):
        pg = Page(name, n + 1, rng)
        pg.family = "chumash"
        top = running_head(pg, parsha, 7 + n)
        pg.head_phrase = " ".join(parsha)
        # verses run on as one paragraph block per verse (no indent), ~40% of the page
        y = vflow.fill(pg, 150, W - 150, top + 90, top + 90 + 760, "taamey", 40, 1.75, "verses")
        y_r = y + 40
        pg.d.line([(150, y_r - 30), (W - 150, y_r - 30)], fill=0, width=2)
        for (a, b) in ((W / 2 + 25, W - 150), (150, W / 2 - 25)):
            rflow.fill(pg, a, b, y_r + 26, H - 170, "rashi", 26, 1.38, "rashi")
        pg.save(out / f"p{n + 1:03d}.jpg")


def main(out_root: Path, seed=7):
    rng = random.Random(seed)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = []

    def mk(name):
        p = out_root / name
        p.mkdir(exist_ok=True)
        return p

    # prose: Mesilat Yesharim chapters, with Kitzur notes as footnotes on one book
    for ch in (1, 3, 5, 7, 9, 11):
        ps = []
        for c in (ch, ch + 1):
            ps.append((f"H{c}", ["פרק", HEB_NUM[c]], 0))
            ps += [(f"c{c}p{i}", t.split(), 0) for i, t in enumerate(S.paragraphs(f"Mesilat Yesharim {c}"))]
        notes = None
        if ch in (3, 9):
            ns = S.paragraphs(f"Kitzur Shulchan Arukh {ch}")
            notes = [(f"n{i}", (f"({HEB_NUM[i + 1]}) " + t).split()[:60], 1) for i, t in enumerate(ns[:6])]
        name = f"prose-mesilat-{ch}"
        book_prose(name, ps, ["מסילת", "ישרים"], ["פרק", HEB_NUM[ch]], rng, mk(name), notes=notes,
                   fname=rng.choice(["frank", "david"]), indent=ch % 3 != 0, heb_pageno=ch in (3, 7))
        manifest.append({"book": name, "source": f"Mesilat Yesharim {ch}", "family": "prose"})
    # two columns: Kitzur Shulchan Arukh simanim, seifim numbered in bold
    for si in (2, 6, 10, 14):
        ps = []
        for k in range(si, si + 4):
            ps.append((f"H{k}", ["סימן", HEB_NUM[k]], 0))
            ps += [(f"s{k}_{i}", [HEB_NUM[i + 1] + "."] + t.split(), 1)
                   for i, t in enumerate(S.paragraphs(f"Kitzur Shulchan Arukh {k}"))]
        name = f"twocol-kitzur-{si}"
        book_twocol(name, ps, ["קיצור", "שלחן", "ערוך", "סימן", HEB_NUM[si]], rng, mk(name))
        manifest.append({"book": name, "source": f"Kitzur Shulchan Arukh {si}", "family": "twocol"})
    # Talmud: amudim of Berakhot and Sukkah
    tal = [("Berakhot", "ברכות", "פרק ראשון", ["2a", "2b", "3a", "3b", "4a"]),
           ("Shabbat", "שבת", "פרק ראשון", ["2a", "2b", "3a", "3b"]),
           ("Sukkah", "סוכה", "פרק ראשון", ["2a", "2b", "3a", "3b"]),
           ("Pesachim", "פסחים", "פרק ראשון", ["2a", "2b", "3a"])]
    for tr, heb, chap, dafs in tal:
        name = f"talmud-{tr.lower()}"
        o = mk(name)
        for k, daf in enumerate(dafs, 1):
            g = S.paragraphs(f"{tr}.{daf}", "hebrew|Wikisource Talmud Bavli")
            r = S.paragraphs(f"Rashi on {tr}.{daf}")
            t = S.paragraphs(f"Tosafot on {tr}.{daf}")
            page_talmud(name, k, daf, r, t, g, heb, chap, rng, o)
        manifest.append({"book": name, "source": f"{tr} {dafs[0]}-{dafs[-1]} (Wikisource Gemara, Vilna Rashi/Tosafot)",
                         "family": "talmud"})
    # Chumash with Rashi
    for book, ch, parsha in (("Genesis", 1, ["פרשת", "בראשית"]), ("Exodus", 12, ["פרשת", "בא"]),
                             ("Leviticus", 19, ["פרשת", "קדושים"]), ("Numbers", 6, ["פרשת", "נשא"])):
        verses = S.paragraphs(f"{book} {ch}", keep_nikud=True)
        rashi = S.paragraphs(f"Rashi on {book} {ch}")
        name = f"chumash-{book.lower()}-{ch}"
        book_chumash(name, verses, rashi, parsha, rng, mk(name))
        manifest.append({"book": name, "source": f"{book} {ch} + Rashi", "family": "chumash"})
    (out_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if "--notes" in sys.argv:      # python synth.py OUT --notes: the note-marker books only
        notes_corpus(Path([a for a in sys.argv[1:] if a != "--notes"][0]))
    else:
        main(Path(sys.argv[1]))
