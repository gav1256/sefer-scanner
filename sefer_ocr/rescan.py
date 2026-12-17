"""Which pages should the person photograph again?

After a book is read (extract), this looks over the work folder and lists
the photos worth retaking, each named the two ways a person can find it:
its place in the upload (image 14; page 14 of part2.pdf) and the book's own
printed page number (p. 27), with the reason in plain words:

* missing pages: the printed page numbers jump (pp. 24-25 never came in),
  with where to put the new photo (between image 12 and image 13);
* pages out of order or uploaded twice;
* pages that read badly: blurred, washed out (glare), in shadow, text cut
  off at the edge of the photo, low OCR confidence, many words that are not
  words (Hebrew word list).

Every check compares a page with the rest of the same book (a whole book
printed in small type is not "blurred"), and a check that is only a hint
says "check" rather than "rescan". The person may not be able to rescan
(a library book returned): the report asks, it does not stop the work.

    from sefer_ocr import rescan
    report = rescan.check(Path("work"))      # also writes work/rescan.json
    print(rescan.summary(report))

Nothing here changes the layouts; it only reads them and the page images.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import doubt
from . import fileio
from . import layout as L
from . import lexicon

# ---------------------------------------------------------------- page numbers

_HEB_LETTERS = "אבגדהוזחטיכלמנסעפצקרשתךםןףץ"
_NIQQUD = re.compile(r"[֑-ׇ]")
_NUM_TOKEN = re.compile(r"^[\(\[\-–—•·*]*(\d{1,4})[\)\]\-–—•·*.,]*$")
_HEB_TOKEN = re.compile(rf"^[\(\[\-–—•·*]*([{_HEB_LETTERS}]{{1,4}})[׳״'\"]?([{_HEB_LETTERS}]?)[׳'\"]?[\)\]\-–—•·*.,:]*$")


def _heb_number(tok: str) -> int | None:
    m = _HEB_TOKEN.match(_NIQQUD.sub("", tok))
    if not m:
        return None
    return lexicon.gematria(m.group(1) + m.group(2))


def number_candidates(lines: list[dict], page_box: list[int], head_foot: set[int],
                      hebrew: bool) -> list[tuple[int, float]]:
    """(number, how likely it is the printed page number) for one page.
    lines: the page's OCR lines (bbox, text, conf); head_foot: ids of lines
    found as a running head or foot. A number counts when it stands alone
    or at one end of a line in the top or bottom tenth of the page."""
    x0, y0, x1, y1 = page_box
    H = max(1, y1 - y0)
    out: dict[int, float] = {}
    for ln in lines:
        b = ln["bbox"]
        top = (b[1] - y0) / H
        bot = (y1 - b[3]) / H
        edge = id(ln) in head_foot
        if not edge and top > 0.12 and bot > 0.12:
            continue
        toks = (ln.get("text") or "").split()
        if not toks or len(toks) > 12:
            continue
        for i, t in enumerate(toks):
            at_end = i in (0, len(toks) - 1)
            if not at_end:
                continue
            n, kind = None, ""
            m = _NUM_TOKEN.match(t)
            if m:
                n, kind = int(m.group(1)), "digits"
            elif hebrew:
                n, kind = _heb_number(t), "letters"
            if not n or n > 3000:
                continue
            s = 1.0
            if len(toks) == 1:
                s += 1.0           # a number alone on its line
            if edge:
                s += 0.5
            if min(top, bot) < 0.06:
                s += 0.5           # right at the top or foot
            if kind == "letters":
                s -= 0.6           # a letter is also a word, a chapter, a seif mark
                if len(toks) > 4:
                    s -= 0.4
            if float(ln.get("conf", 50)) < 40:
                s -= 0.5
            if s > out.get(n, 0):
                out[n] = s
    return sorted(out.items(), key=lambda kv: -kv[1])


def guess_step(slots: list[list[tuple[int, float]]]) -> float:
    """1 for books numbered page by page; 0.5 for a folio numbered once per
    leaf (a daf: both sides carry the same number, or only the front)."""
    rd = [(s, cs[0][0]) for s, cs in enumerate(slots) if cs and cs[0][1] >= 1.5]
    page = leaf = 0
    for (s1, n1), (s2, n2) in zip(rd, rd[1:]):
        ds, dn = s2 - s1, n2 - n1
        if (ds, dn) in ((1, 1), (2, 2)):
            page += 1
        elif (ds, dn) in ((1, 0), (2, 1)):
            leaf += 1
    return 0.5 if leaf > page and leaf >= 3 else 1.0


def fit_numbers(slots: list[list[tuple[int, float]]], window: int = 40,
                flex: list[int] | None = None) -> tuple[list, float]:
    """The printed number of each page slot, as one rising sequence.
    slots: number candidates for each page in upload order. Returns
    (chain, step): chain = [(slot, number)] of the readings that fit
    together, step = numbers per page (1, or 0.5 for a folio numbered once
    per leaf, as a daf). A reading that breaks the sequence is left out (an
    OCR slip, or a page out of place: see sequence_problems).
    flex: per slot, 1 where a page may be missing on purpose (a lone page
    photographed from a book of spreads: the other side of the leaf was
    blank, so it was not photographed)."""
    step = guess_step(slots)
    cum = np.cumsum([0] + list(flex or [0] * len(slots)))
    tol = 0.5 if step < 1 else 0
    cands = [(s, n, w) for s, cs in enumerate(slots) for n, w in cs[:4]]
    if not cands:
        return [], step
    score = [0.0] * len(cands)
    prev = [-1] * len(cands)
    for j, (sj, nj, wj) in enumerate(cands):
        score[j] = wj
        for i in range(j - 1, -1, -1):
            si, ni, _ = cands[i]
            if sj - si > window:
                break
            if si >= sj or nj < ni or (nj == ni and (step == 1.0 or sj - si > 1)):
                continue
            d = (nj - ni) - (sj - si) * step
            free = cum[sj + 1] - cum[si]        # blank pages that may lie between
            if abs(d) <= tol or (step == 1.0 and 0 < d <= free):
                link = 2.0
            elif d > 0:
                link = -1.0 - 0.02 * d    # pages missing between
            else:
                link = -1.5               # more pages than numbers
            if score[i] + link + wj > score[j]:
                score[j], prev[j] = score[i] + link + wj, i
    j = int(np.argmax(score))
    chain = []
    while j >= 0:
        chain.append((cands[j][0], cands[j][1]))
        j = prev[j]
    chain.reverse()
    if len(chain) < 3:
        return [], step
    return chain, step


def number_of_slots(n_slots: int, chain: list, step: float) -> list[float | None]:
    """Printed number of every slot, filled in between readings where the
    count of pages agrees with the numbers (blank pages, a chapter opening
    printed without its number)."""
    out: list[float | None] = [None] * n_slots
    for s, n in chain:
        out[s] = n
    for (s1, n1), (s2, n2) in zip(chain, chain[1:]):
        if abs((n2 - n1) - (s2 - s1) * step) <= (0.5 if step < 1 else 0):
            for s in range(s1 + 1, s2):
                out[s] = n1 + (s - s1) * step
    # before the first and after the last reading
    if chain:
        s0, n0 = chain[0]
        for s in range(s0 - 1, -1, -1):
            v = n0 - (s0 - s) * step
            if v < 1:
                break
            out[s] = v
        s9, n9 = chain[-1]
        for s in range(s9 + 1, n_slots):
            out[s] = n9 + (s - s9) * step
    return out


def counted_slots(chain: list, step: float) -> set[int]:
    """Slots without a reading of their own whose number is certain all the
    same: they lie between two readings and the count of pages between
    agrees with the numbers (p. 202 ... p. 204 with one page between is
    p. 203: a section title printed without its number, a number cut off
    at the edge of the photo). Pages before the first or after the last
    reading are only extrapolated, so they are not in this set."""
    out: set[int] = set()
    for (s1, n1), (s2, n2) in zip(chain, chain[1:]):
        if s2 - s1 > 1 and abs((n2 - n1) - (s2 - s1) * step) <= (0.5 if step < 1 else 0):
            out.update(range(s1 + 1, s2))
    return out


def page_label(n: float | None, step: float, hebrew: bool) -> str:
    if n is None:
        return ""
    if step < 1:
        daf = int(n)
        return f"daf {daf}" + ("" if n == daf else "b")
    return f"p. {int(n)}"


def sequence_problems(slots: list[list[tuple[int, float]]], chain: list, step: float,
                      flex: list[int] | None = None) -> list[dict]:
    """Missing, repeated and misplaced pages from the printed numbers."""
    probs: list[dict] = []
    cum = np.cumsum([0] + list(flex or [0] * len(slots)))
    in_chain = {s for s, _ in chain}
    tol = 0.5 if step < 1 else 0
    # pages missing between two readings
    gaps = []
    for (s1, n1), (s2, n2) in zip(chain, chain[1:]):
        d = (n2 - n1) - (s2 - s1) * step
        if step == 1.0:
            d -= min(d, cum[s2 + 1] - cum[s1])
        if d > tol:
            gaps.append((s1, n1, s2, n2, d))
    # a strong reading outside the sequence: the same number as another
    # page (uploaded twice) or a number that belongs in a gap (out of place)
    placed: set[int] = set()
    for s, cs in enumerate(slots):
        if s in in_chain or not cs:
            continue
        n, w = cs[0]
        if w < 1.5:
            continue
        if w < 2.5:
            continue    # only a number standing alone at the head or foot
        # a page out of place leaves one page too many where it stands
        here = next(((a, b) for a, b in zip(chain, chain[1:]) if a[0] < s < b[0]), None)
        if here is None or (here[1][1] - here[0][1]) - (here[1][0] - here[0][0]) * step >= 0:
            continue
        gap = next((g for g in gaps if g[1] < n < g[3]), None)
        if gap and not (gap[0] < s < gap[2]):
            probs.append({"type": "out_of_order", "slot": s, "number": n, "after": gap[0], "before": gap[2]})
            placed.add(n)
        # the same number as a page nearby is most often a misread digit
        # (191 read as 190): pages sent twice are found by their words (check)
    for s1, n1, s2, n2, d in gaps:
        if step < 1:
            lo, hi = int(n1) + 1, int(n2) - 1
            nums = list(range(lo, hi + 1)) if hi >= lo else []
        else:
            nums = [k for k in range(int(n1) + 1, int(n2)) if k not in placed]
            if s2 - s1 > 1:
                # unnumbered pages between: which numbers they hold is unknown
                nums = list(range(int(n1) + 1, int(n2)))
        if nums or step < 1:
            probs.append({"type": "missing", "after": s1, "before": s2, "numbers": nums,
                          "count": 2 * len(nums) if step < 1 else int(d),
                          "exact": s2 - s1 == 1})
    return probs


# ---------------------------------------------------------------- page quality

def _sharpness(gray: np.ndarray, boxes: list, body: float) -> float | None:
    """Edge sharpness of the text: variance of the Laplacian over the text
    lines, with the type scaled to one size and the contrast taken out, so
    big type, small type, grey ink and black ink compare."""
    if not boxes or body <= 0:
        return None
    k = 14.0 / body
    vals = []
    for b in boxes[:80]:
        x0, y0, x1, y1 = (int(v) for v in b)
        crop = gray[max(0, y0):y1, max(0, x0):x1]
        if crop.size < 100 or crop.shape[0] < 4:
            continue
        crop = cv2.resize(crop, (max(8, int(crop.shape[1] * k)), max(8, int(crop.shape[0] * k))),
                          interpolation=cv2.INTER_AREA)
        c = crop.astype(np.float32)
        sd = float(c.std())
        if sd < 8:
            continue
        vals.append(float(cv2.Laplacian(c, cv2.CV_32F).var()) / sd ** 2)
    return float(np.median(vals)) if vals else None


def _contrast(gray: np.ndarray, b) -> tuple[float, float] | None:
    """(ink darkness against the paper, paper brightness) inside a line box."""
    x0, y0, x1, y1 = (int(v) for v in b)
    c = gray[max(0, y0):y1, max(0, x0):x1]
    if c.size < 50:
        return None
    paper = float(np.percentile(c, 90))
    ink = float(np.percentile(c, 3))
    return paper - ink, paper


def _letter_row(row: np.ndarray, paper: float, min_runs: int = 6) -> bool:
    dark = row < 0.6 * paper
    share = float(dark.mean())
    if share < 0.06 or share > 0.85:
        return False
    return int(np.count_nonzero(np.diff(dark.astype(np.int8)) == 1)) >= min_runs


def _letters_at_edge(band: np.ndarray, body: float, min_runs: int = 6) -> bool:
    """Is a line of text cut by this edge of the photo? band: the rows next
    to the edge (row 0 at the edge), across the text block. Cut letters
    leave many short runs of ink in every row for a good part of a line's
    height; the edges of the pages under this one, a shadow or a table
    make a thin band or one long run."""
    if band.size == 0 or band.shape[1] < 20:
        return False
    paper = float(np.percentile(band, 90))
    need = max(4, int(0.6 * body))
    rows = 0
    for r in band[:need + 2]:
        if not _letter_row(r, paper, min_runs):
            break
        rows += 1
    return rows >= need


def _where(box, page_box) -> str:
    x0, y0, x1, y1 = page_box
    cx = ((box[0] + box[2]) / 2 - x0) / max(1, x1 - x0)
    cy = ((box[1] + box[3]) / 2 - y0) / max(1, y1 - y0)
    v = "top" if cy < 0.33 else "bottom" if cy > 0.67 else "middle"
    h = "left" if cx < 0.33 else "right" if cx > 0.67 else ""
    return f"{v} {h}".strip() if h or v != "middle" else "middle"


def _hebrew_words(text: str) -> list[str]:
    out = []
    for t in _NIQQUD.sub("", text).split():
        t = t.strip("()[],.;:\"'׳״!?-–—")
        if len(t) >= 2 and all(c in _HEB_LETTERS for c in t):
            out.append(t)
    return out


_WORD = re.compile(r"^[\W_]*([^\W\d_]{2,})[\W_]*$")


def wordish(line: dict) -> bool:
    """A line of real text, not junk read in a picture: most of its tokens
    are words of letters."""
    toks = (line.get("text") or "").split()
    if len(toks) < 3:
        return False
    # dot leaders, rules and ornaments read as letters: OCR has no faith in
    # them, and the same two letters come again and again ("יה יה יה")
    if "conf" in line and float(line["conf"]) < 20:
        return False
    if len(set(toks)) < 0.5 * len(toks):
        return False
    return sum(1 for t in toks if _WORD.match(t)) >= 0.6 * len(toks)


def page_stats(gray: np.ndarray, lines: list[dict], page_box: list[int], hebrew: bool,
               lex: dict | None, head_foot: set[int] | None = None) -> dict:
    """Measures of one page, compared with the rest of the book later.
    Pictures are left out of every measure: only lines of real words in the
    page's usual type size count (OCR "reads" junk in a picture, and a grey
    caption in small type is printed that way)."""
    x0, y0, x1, y1 = page_box
    hf = head_foot or set()
    text_lines = [l for l in lines if (l.get("text") or "").strip()]
    chars = sum(len(l["text"]) for l in text_lines)
    st: dict = {"lines": len(text_lines), "chars": chars}
    if not text_lines:
        return st
    words = [l for l in text_lines if wordish(l) and id(l) not in hf]
    st["text_lines"] = len(words)
    good = [l for l in words if float(l.get("conf", 0)) >= 70]
    st["good_lines"] = len(good)
    body = float(np.median([l.get("body") or l.get("height", 0) * 0.5 for l in (words or text_lines)]))
    st["body"] = body
    # OCR confidence over the real text (and over everything, for pages OCR
    # could hardly read at all)
    base = words if len(words) >= 5 else text_lines
    w = np.array([len(l["text"]) for l in base], float)
    conf = np.array([float(l.get("conf", 0)) for l in base])
    st["conf"] = float((conf * w).sum() / w.sum())
    st["low_share"] = float(w[conf < 50].sum() / w.sum())
    if len(words) < 5:
        return st
    hs = np.array([float(l.get("height", 0)) for l in words])
    mh = float(np.median(hs))
    main = [l for l, h in zip(words, hs) if 0.75 * mh <= h <= 1.4 * mh]
    st["sharp"] = _sharpness(gray, [l["bbox"] for l in main], body)
    cs = [(_contrast(gray, l["bbox"]), l) for l in main]
    cs = [(c, l) for c, l in cs if c]
    if len(cs) >= 5:
        med = float(np.median([c[0] for c, _ in cs]))
        paper = float(np.median([c[1] for c, _ in cs]))
        st["contrast"] = med
        faded = [(c, l) for c, l in cs if c[0] < 0.45 * med]
        st["faded_share"] = len(faded) / len(cs)
        if faded:
            st["faded_bright"] = float(np.mean([c[1] for c, _ in faded])) >= paper - 5
            st["faded_where"] = _where(_union([l["bbox"] for _, l in faded]), page_box)
        # shadow: lines whose paper is much darker than the page's
        dark = [l for c, l in cs if c[1] < 0.72 * paper]
        st["dark_share"] = len(dark) / len(cs)
        if dark:
            st["dark_where"] = _where(_union([l["bbox"] for l in dark]), page_box)
    # glare that washed the text out so far that no line was found there:
    # inside the text block, areas between the lines found with faint grey
    # strokes and no real ink (blank paper has neither)
    if len(cs) >= 5:
        blk = _union([l["bbox"] for l in words])
        washed = _washed_cells(gray, blk, text_lines, body, paper)
        if washed:
            area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in washed)
            st["washed_share"] = area / max(1, (blk[2] - blk[0]) * (blk[3] - blk[1]))
            st["washed_where"] = _where(_union(washed), page_box)
    # low-confidence lines bunched in one area: something covers that area
    bad = [l for l in words if float(l.get("conf", 0)) < 45]
    if len(bad) >= 3:
        ys = [((l["bbox"][1] + l["bbox"][3]) / 2 - y0) / max(1, y1 - y0) for l in bad]
        if np.std(ys) < 0.18:
            st["bad_where"] = _where(_union([l["bbox"] for l in bad]), page_box)
    # text cut by the edge of the photo (not the fold): a line of the text
    # block that touches the edge, with letters cut there. Junk read in the
    # table or the next page at the edge is not text; a running head or
    # page number close to the edge is not cut.
    W_img, H_img = gray.shape[1], gray.shape[0]
    m = max(3, int(0.004 * max(W_img, H_img)))
    cut = []
    bx0, by0, bx1, by1 = _union([l["bbox"] for l in words])
    pitch = 2.5 * body
    # (a line cut in half is often not read at all: the block's own edge and
    # the letters in the photo's last rows tell)
    depth = int(2 * body) + 4
    if by0 < 4 * pitch and _letters_at_edge(gray[:depth, bx0:bx1], body):
        cut.append("top")
    if by1 > H_img - 4 * pitch and _letters_at_edge(gray[::-1][:depth, bx0:bx1], body):
        cut.append("bottom")
    # lines running off the side: words touch the edge, and the edge
    # columns cross the ink of several lines, a good way in
    if x0 == 0 and any(l["bbox"][0] <= m for l in words) and \
            _letters_at_edge(gray[by0:by1, :depth].T, body, 3):
        cut.append("left")
    if x1 >= W_img and any(l["bbox"][2] >= W_img - m for l in words) and \
            _letters_at_edge(gray[by0:by1, ::-1][:, :depth].T, body, 3):
        cut.append("right")
    if cut:
        st["cut"] = cut
    if hebrew and lex:
        ws = [w for l in words for w in _hebrew_words(l["text"])]
        if len(ws) >= 30:
            st["known"] = sum(1 for w in ws if w in lex) / len(ws)
    st["words"] = sorted({t for l in words for t in re.findall(r"\w{3,}", l["text"].lower())})
    return st


def _washed_cells(gray: np.ndarray, block: list[int], lines: list[dict], body: float,
                  paper: float) -> list[list[int]]:
    """Cells of the text block with no line in them that hold faint strokes
    and no dark ink: text washed out by glare."""
    x0, y0, x1, y1 = block
    ch, cw = int(2.5 * body), max(20, (x1 - x0) // 6)
    if ch < 8:
        return []
    occupied = np.zeros(gray.shape, bool)
    for l in lines:
        b = l["bbox"]
        occupied[max(0, b[1] - 2):b[3] + 2, max(0, b[0] - 2):b[2] + 2] = True
    out = []
    for y in range(y0, y1 - ch + 1, ch):
        for x in range(x0, x1 - cw + 1, cw):
            if occupied[y:y + ch, x:x + cw].mean() > 0.05:
                continue
            c = gray[y:y + ch, x:x + cw].astype(np.int16)
            # glare is shine: the paper there is brighter than the page's
            # paper (a light picture is not)
            bright = float(np.percentile(c, 90))
            if bright < min(250, paper + 8):
                continue
            fm = (c < bright - 10) & (c > bright - 90)
            dark = (c <= bright - 110).mean()
            if fm.mean() < 0.04 or dark >= 0.004:
                continue
            # the faint strokes must be letters (many small marks the size
            # of the type), not the soft shading of a light picture
            n, _, st, _ = cv2.connectedComponentsWithStats(fm.astype(np.uint8), connectivity=8)
            letters = sum(1 for i in range(1, n) if 0.3 * body <= st[i, cv2.CC_STAT_HEIGHT] <= 1.6 * body
                          and st[i, cv2.CC_STAT_WIDTH] <= 2 * body)
            # and lie inside a column of text: lines above and below it
            # (a blank page beside, with the back page's print showing
            # through, has none below)
            cols = [l["bbox"] for l in lines if l["bbox"][0] < x + cw and l["bbox"][2] > x]
            if letters >= 12 and any(b[3] <= y for b in cols) and any(b[1] >= y + ch for b in cols):
                out.append([x, y, x + cw, y + ch])
    return out


def _union(boxes):
    return [int(min(b[0] for b in boxes)), int(min(b[1] for b in boxes)),
            int(max(b[2] for b in boxes)), int(max(b[3] for b in boxes))]


def _good_words(img: np.ndarray, lang: str, d: Path, name: str) -> int:
    """Words tesseract reads with confidence in img (a small crop)."""
    import os
    import subprocess
    p = d / f"{name}.png"
    fileio.imwrite(p, img)
    try:
        out = fileio.run(["tesseract", str(p), "-", "-l", lang, "--psm", "6", "tsv"],
                             capture_output=True, text=True, timeout=60,
                             env={**os.environ, "OMP_THREAD_LIMIT": "1"}, encoding="utf-8", errors="replace").stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    good = 0
    for row in out.splitlines()[1:]:
        f = row.split("\t")
        if len(f) >= 12 and f[0] == "5" and float(f[10]) >= 80 and _WORD.match(f[11].strip()):
            good += 1
    return good


def turn_scores(gray: np.ndarray, page_box: list[int], hebrew: bool) -> dict[int, int]:
    """Words read surely from a square in the middle of the page, for each of
    the four ways it can be turned: {degrees clockwise: words}."""
    import tempfile
    x0, y0, x1, y1 = page_box
    crop = gray[y0:y1, x0:x1]
    h, w = crop.shape
    s = int(0.5 * min(h, w))
    sq = crop[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    if s > 900:
        sq = cv2.resize(sq, (900, 900), interpolation=cv2.INTER_AREA)
    lang = "heb+eng" if hebrew else "eng"
    with tempfile.TemporaryDirectory() as d:
        return {rot: _good_words(np.ascontiguousarray(np.rot90(sq, k=-rot // 90)), lang, Path(d), f"r{rot}")
                for rot in (0, 90, 180, 270)}


def turn_from_scores(score: dict[int, int]) -> int:
    best = max(score, key=score.get)
    return best if best and score[best] >= max(8, 3 * score[0]) else 0


def reads_upright(score: dict[int, int]) -> bool:
    """The page as it stands gives words, and no other way gives nearly as
    many: it is upright, whatever a weaker test says."""
    return score[0] >= 8 and score[0] >= 3 * max(score[r] for r in (90, 180, 270))


def turned(gray: np.ndarray, page_box: list[int], hebrew: bool) -> int:
    """Degrees (clockwise) the page must be turned to read upright, or 0
    (upright, or unsure). Only asked of pages that read badly: a square from
    the middle of the page is read all four ways."""
    return turn_from_scores(turn_scores(gray, page_box, hebrew))


_LEADER = re.compile(r"(\.\s*){4,}|…{2,}")


def _title_page(st: dict) -> bool:
    """A page of a few short lines: a section title, a dedication."""
    return 0 < st.get("text_lines", 0) <= 10 and st.get("chars", 0) < 400


def contents_page(segs: list[dict]) -> bool:
    """A table of contents (or an index): most lines are entries, with a
    row of dots to a page number. OCR reads such lines less surely (the
    dots, the numbers, the short headings between), however clear the
    photo, so low confidence there is no reason to take it again."""
    lines = [(sg, ln) for sg in segs for ln in sg.get("lines", []) if (ln.get("text") or "").strip()
             and sg.get("role") not in ("head", "foot", "pageno")]
    if len(lines) < 6:
        return False
    entries = sum(1 for sg, ln in lines if sg.get("role") == "index" or ln.get("page_ref") is not None
                  or _LEADER.search(ln["text"]))
    return entries >= 0.3 * len(lines)


def _issues(st: dict, book: dict) -> list[dict]:
    """Problems of one page against the book's medians. Each issue:
    {"kind", "level": "rescan" | "check", "text"}."""
    out = []
    if not st.get("lines"):
        return out

    def add(kind, level, text):
        out.append({"kind": kind, "level": level, "text": text})

    if st.get("turned"):
        way = "upside down" if st["turned"] == 180 else "sideways"
        add("turned", "rescan", f"the photo was read {way}, so the text came out as nonsense (turn the "
                                "photo upright, or take it again)")
        return out
    sharp, bs = st.get("sharp"), book.get("sharp")
    blurred = False
    # small print photographed whole has fewer pixels per letter, and the
    # edges measure softer; when OCR reads the page as well as the rest of
    # the book, the photo is sharp enough and is not called blurred
    conf, bc = st.get("conf"), book.get("conf")
    known, bk = st.get("known"), book.get("known")
    reads_well = conf is not None and bc is not None and conf >= bc - 6 and \
        (known is None or bk is None or known >= bk - 0.08)
    # small footnote type reads with less confidence, but when nearly as
    # many of its words are real words as on the rest of the book, the
    # photo was sharp enough (a new one would not read better)
    words_fine = known is not None and bk is not None and known >= bk - 0.04 and \
        conf is not None and bc is not None and conf >= bc - 15
    reads_well = reads_well or words_fine
    if sharp is not None and bs and not reads_well:
        if sharp < 0.4 * bs:
            add("blur", "rescan", "blurred (out of focus or moved)")
            blurred = True
        elif sharp < 0.55 * bs:
            add("blur", "check", "slightly blurred")
            blurred = True
    if st.get("faded_share", 0) >= 0.12 and st.get("lines", 0) >= 5:
        where = st.get("faded_where", "")
        what = "glare (shine on the paper) washes out the text" if st.get("faded_bright") else \
            "the text is faint or in shadow"
        add("glare" if st.get("faded_bright") else "faint", "rescan" if st["faded_share"] >= 0.25 else "check",
            f"{what}{' at the ' + where if where else ''}")
    if st.get("washed_share", 0) >= 0.04:
        add("glare", "rescan", f"glare (shine on the paper) washes out the text at the {st['washed_where']}")
    if st.get("dark_share", 0) >= 0.15:
        where = st.get("dark_where", "")
        add("shadow", "rescan" if st["dark_share"] >= 0.3 else "check",
            f"part of the page is in shadow{' (' + where + ')' if where else ''}")
    if st.get("cut"):
        add("cut", "rescan", "text is cut off at the " + " and ".join(st["cut"]) + " edge of the photo")
    # a cover, a picture or a diagram: little real text, and what OCR "read"
    # in the picture is junk. Not a reason to retake a sharp photo.
    picture = st.get("text_lines", 0) < 5 and not blurred
    if conf is not None and bc is not None and not picture and st.get("contents") and not blurred:
        if conf < bc - 12 and conf < 75:
            add("contents", "check", f"a contents page: OCR is unsure of part of it (confidence {conf:.0f}); "
                                     "the photo is clear, so a new one will not help")
    elif conf is not None and bc is not None and not picture:
        if conf < bc - 20 and conf < 70:
            add("confidence", "rescan", f"OCR is unsure of much of the text (confidence {conf:.0f} vs {bc:.0f} "
                                       "on most pages)")
        elif ((conf < bc - 12 and conf < 75) or st.get("low_share", 0) > max(0.3, book.get("low_share", 0) + 0.2)) \
                and not (known is not None and bk is not None and known >= bk - 0.01):
            add("confidence", "check", f"OCR is unsure of part of the text (confidence {conf:.0f})")
    if st.get("bad_where") and not any(i["kind"] in ("glare", "faint", "cut") for i in out):
        for i in out:
            if i["kind"] == "confidence":
                i["text"] += f", mostly at the {st['bad_where']}"
    if known is not None and not picture and bk is not None and known < bk - 0.2 and known < 0.65:
        add("words", "rescan" if known < bk - 0.3 else "check",
            f"many words read are not words ({100 * (1 - known):.0f}% unknown vs {100 * (1 - bk):.0f}% on most pages)")
    return out


# ---------------------------------------------------------------- the report

def _pdf_page(name: str) -> int | None:
    m = re.search(r"_(\d{3,})\.png$", name)
    return int(m.group(1)) if m else None


def _digit_groups(gray: np.ndarray, y0: int, y1: int, x0: int, x1: int, H: int) -> list:
    """Groups of 1-4 figure-sized blobs side by side, each drawn alone on
    white (so a frame, an oval or a lace border round a page number is
    gone): (distance of the group from the band's centre, images, cut,
    number of blobs).
    images: the whole group, then (2 blobs or more) without its first and
    without its last blob."""
    band = gray[y0:y1, x0:x1]
    if band.size == 0:
        return []
    _, bw = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    cands = sorted((int(x), int(y), int(w), int(h), i) for i, (x, y, w, h, a) in enumerate(st[1:], 1)
                   if 0.010 * H <= h <= 0.04 * H and 0.25 * h <= w <= 2.4 * h and a >= 0.15 * w * h)
    out, used = [], set()
    for k, c in enumerate(cands):
        if k in used:
            continue
        g = [c]
        used.add(k)
        for m in range(k + 1, len(cands)):
            if m in used:
                continue
            x, y, w, h, _ = cands[m]
            lx, ly, lw, lh, _ = g[-1]
            if x - (lx + lw) > 0.8 * lh:
                break
            if abs(h - lh) < 0.25 * lh and abs((y + h) - (ly + lh)) < 0.25 * lh:
                g.append(cands[m])
                used.add(m)
        if len(g) > 4:
            continue
        # a curl of the border can sit against the figures (an ornament
        # before "222"): the group is also read without its first or last blob
        variants = [g] + ([g[1:], g[:-1]] if len(g) >= 2 else [])
        imgs = []
        for v in variants:
            gx0, gx1 = min(c[0] for c in v), max(c[0] + c[2] for c in v)
            gy0, gy1 = min(c[1] for c in v), max(c[1] + c[3] for c in v)
            h = gy1 - gy0
            pad = int(0.6 * h)
            # the figures' own grey (thin strokes of a light print survive),
            # everything else in their box made white
            img = np.full((h + 2 * pad, gx1 - gx0 + 2 * pad), 255, np.uint8)
            # (the figures' blobs grown by a pixel or two, so the thin
            # strokes of a light print that the threshold left out are kept)
            lb = lab[gy0:gy1, gx0:gx1]
            sub = np.isin(lb, [c[4] for c in v])
            grow = max(1, int(round(0.04 * h)))
            sub = cv2.dilate(sub.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) > 0
            sub &= (lb == 0) | np.isin(lb, [c[4] for c in v])
            ink = band[gy0:gy1, gx0:gx1]
            img[pad:pad + h, pad:pad + gx1 - gx0][sub] = ink[sub]
            k = 48.0 / max(1, h)
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
            imgs.append(img)
        gx0, gx1 = min(c[0] for c in g), max(c[0] + c[2] for c in g)
        gy0, gy1 = min(c[1] for c in g), max(c[1] + c[3] for c in g)
        # figures that run into the edge of the photo are cut off: what is
        # read of them is a guess
        cut = gy1 >= band.shape[0] - 2 if y1 >= H else gy0 <= 1
        out.append((abs((gx0 + gx1) / 2 - band.shape[1] / 2), imgs, cut, len(g)))
    return sorted(out, key=lambda t: t[0])[:6]


# letters the general reader gives for figures in a bold or worn face
# (511 read as "Sit", 106 as "1O6")
_DIGIT_LOOKALIKE = str.maketrans({"S": "5", "s": "5", "$": "5", "i": "1", "l": "1", "I": "1", "t": "1",
                                  "|": "1", "!": "1", "]": "1", "[": "1", "j": "1", "O": "0", "o": "0",
                                  "D": "0", "Q": "0", "B": "8", "Z": "2", "z": "2", "g": "9", "q": "9",
                                  "G": "6", "b": "6", "A": "4", "T": "7"})


def _tess_words(img: np.ndarray, psm: str, digits_only: bool) -> list[tuple[str, float]]:
    import os
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "n.png")
        fileio.imwrite(p, img)
        cmd = ["tesseract", p, "-", "-l", "eng", "--psm", psm]
        if digits_only:
            cmd += ["-c", "tessedit_char_whitelist=0123456789"]
        try:
            out = fileio.run(cmd + ["tsv"], capture_output=True, text=True,
                                 timeout=30, env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout
        except (OSError, subprocess.SubprocessError):
            return []
    return [(f[11].strip(), float(f[10])) for f in (r.split("\t") for r in out.splitlines()[1:])
            if len(f) >= 12 and f[0] == "5" and f[11].strip()]


def _read_digits(img: np.ndarray) -> tuple[str, float] | None:
    """A page number drawn alone (from _digit_groups): (figures, confidence).
    The figures-only line reader is tried first; it often gives a right
    reading a confidence of 0, or nothing at all for a bold face, so the
    word reader and the general reader (its look-alike letters turned into
    figures) read it too, and two readers that agree are trusted."""
    first = _tess_words(img, "7", True)
    if len(first) == 1 and first[0][0].isdigit() and first[0][1] >= 60:
        return first[0]
    reads: list[tuple[str, float]] = []
    for toks in (first, _tess_words(img, "8", True), _tess_words(img, "7", False)):
        if len(toks) != 1:
            continue
        t = toks[0][0].translate(_DIGIT_LOOKALIKE).strip(".,'\"-_")
        if t.isdigit() and len(t) <= 4:
            reads.append((t, toks[0][1]))
    if not reads:
        return None
    votes: dict[str, list[float]] = {}
    for t, c in reads:
        votes.setdefault(t, []).append(c)
    t, cs = max(votes.items(), key=lambda kv: (len(kv[1]), max(kv[1])))
    conf = max(cs)
    if len(cs) >= 2:
        conf = max(conf, 80.0)
    return t, conf


def printed_number(gray: np.ndarray, page_box: list[int]) -> list[tuple[int, float]]:
    """The page number as printed at the foot (or head) centre of the page,
    read on its own: a number in an oval or inside a border is often not
    found by the page's OCR. Candidates like number_candidates()."""
    x0, _, x1, _ = page_box
    H = gray.shape[0]
    W = x1 - x0
    out: dict[int, float] = {}
    for y0, y1, at in ((int(0.9 * H), H, "foot"), (0, int(0.1 * H), "head")):
        for _, imgs, cut, blobs in _digit_groups(gray, y0, y1, x0 + int(0.25 * W), x0 + int(0.75 * W), H):
            r = _read_digits(imgs[0])
            weak = False
            if not r or r[1] < 60:
                # the group without a border curl at one end: kept when one
                # figure fewer than the blobs is read
                t = next((x for x in map(_read_digits, imgs[1:])
                          if x and x[1] >= 40 and len(x[0]) == blobs - 1 >= 2), None)
                if t is None and r and len(r[0]) == blobs >= 2:
                    # read unsure, but one figure for each blob: a weak
                    # candidate that the numbers around it can confirm
                    weak = True
                elif t is None:
                    continue
                else:
                    r = t
            n = int(r[0])
            if not 0 < n <= 3000:
                continue
            # one figure alone is often a bit of the border read as a digit
            sc = 1.5 + (0.5 if r[1] >= 85 else 0) if len(r[0]) >= 2 else 1.2
            if weak:
                sc = 0.8
            if cut:
                sc = min(sc, 1.0)
            out[n] = max(out.get(n, 0), sc)
        if out:
            break
    if any(n >= 10 for n in out):
        # a lone figure beside a number read whole is a bit of the border
        out = {n: sc for n, sc in out.items() if n >= 10}
    return sorted(out.items(), key=lambda kv: -kv[1])


def swapped_pairs(slots: list[list[tuple[int, float]]], min_score: float = 2.0) -> list[int]:
    """Neighbours saved in the wrong order (scanner apps that photograph a
    spread can save its two pages the wrong way round: 299, 298, 301,
    300...): the indexes i where slots i and i + 1 should change places.
    When the numbers read show the whole book was saved that way, the pairs
    between them (pages whose number was not read) are turned too."""
    sw = _swaps(slots, min_score, -0.1)
    best = [c[0][0] if c and c[0][1] >= min_score else None for c in slots]
    # a turn is kept only where it puts more pages in step with the pages
    # around them than it takes out: small figures read on contents pages or
    # at the foot of the text (4, 5, 8, 10) run upwards too, and one misread
    # number beside good ones is no reason to turn them
    # (each turn judged with the other turns made)
    sw = _supported(best, sw)
    in_order = sum(1 for j in range(len(best) - 1)
                   if best[j] is not None and best[j + 1] is not None and best[j + 1] == best[j] + 1)
    if len(sw) >= 6 and in_order <= 0.2 * len(sw):
        sw = _swaps(slots, min_score, 0.05)
    return sw


def _supported(best: list, sw: list[int]) -> list[int]:
    """The turns in sw that put more pages in step than they take out,
    each judged with the other kept turns made (until none is dropped)."""
    keep = list(sw)
    while True:
        arr = list(best)
        for i in keep:
            arr[i], arr[i + 1] = arr[i + 1], arr[i]
        drop = None
        for i in keep:
            undone = list(arr)
            undone[i], undone[i + 1] = undone[i + 1], undone[i]
            if _in_step(arr, i) <= _in_step(undone, i):
                drop = i
                break
        if drop is None:
            return keep
        keep.remove(drop)


def _in_step(vals_all: list, i: int, reach: int = 4) -> int:
    """Pairs of pages, one of them slot i or i + 1, whose numbers read
    differ by as many as the pages between them."""
    lo, hi = max(0, i - reach), min(len(vals_all), i + 2 + reach)
    vals = vals_all[lo:hi]
    n = 0
    for a in range(len(vals)):
        for b in range(a + 1, len(vals)):
            if vals[a] is not None and vals[b] is not None and vals[b] - vals[a] == b - a \
                    and (a in (i - lo, i + 1 - lo) or b in (i - lo, i + 1 - lo)):
                n += 1
    return n


def _swaps(slots: list[list[tuple[int, float]]], min_score: float, prior: float) -> list[int]:
    """Neighbours saved in the wrong order (scanner apps that photograph a
    spread can save its two pages the wrong way round: 299, 298, 301,
    300...): the indexes i where slots i and i + 1 should change places.
    Chosen so that the page numbers read with confidence run upwards as
    often as they can, a pair being turned only where numbers read say so."""
    best = [c[0][0] if c and c[0][1] >= min_score else None for c in slots]
    n = len(best)

    def steps(last, v, pos):
        # last: (number, position) of the last page with a number read.
        # Each way to take the reading v: (score, new last)
        if v is None:
            return [(0.0, last)]
        if last is None:
            return [(0.0, (v, pos))]
        p, at = last
        if v - p == pos - at:
            return [(1.0, (v, pos))]       # as many pages between as numbers
        # a reading out of the sequence may be a misread figure (125 for
        # 135, a stray 925): it can be passed over at a small cost, so that
        # one bad reading does not turn its good neighbours round
        skip = (-0.6, last)
        if p < v <= p + 8:
            return [(0.5, (v, pos)), skip]
        return [((-2.0 if v < p else -0.3), (v, pos)), skip]

    memo: list[dict | None] = [None] * (n + 2)
    memo[0] = {None: (0.0, ())}
    for i in range(n):
        cur = memo[i]
        if not cur:
            continue
        if len(cur) > 6:
            cur = dict(sorted(cur.items(), key=lambda kv: -kv[1][0])[:6])
        for last, (sc, sw) in cur.items():
            nxt = memo[i + 1] or {}
            for d, l in steps(last, best[i], i):
                if l not in nxt or nxt[l][0] < sc + d:
                    nxt[l] = (sc + d, sw)
            memo[i + 1] = nxt
            if i + 1 < n and (prior > 0 or best[i] is not None or best[i + 1] is not None):
                nxt = memo[i + 2] or {}
                for d1, l1 in steps(last, best[i + 1], i):
                    for d2, l2 in steps(l1, best[i], i + 1):
                        tot = sc + d1 + d2 + prior    # a turn needs evidence, unless the book says so
                        if l2 not in nxt or nxt[l2][0] < tot:
                            nxt[l2] = (tot, sw + (i,))
                memo[i + 2] = nxt
    return list(max(memo[n].values(), key=lambda t: t[0])[1]) if memo[n] else []


def check(work: Path, write: bool = True, upload_names: dict[str, str] | None = None,
          debug: bool = False) -> dict:
    """Look over a read book (work/layout/*.json, work/pages/) and list the
    photos to retake. upload_names: layout stem -> how the person knows the
    file (the app's own names are p001, p002...); default: the layout's
    'source'. Writes work/rescan.json unless write is False."""
    work = Path(work)
    lays = sorted((work / "layout").glob("*.json"))
    lex = None
    # page numbers read on their own at the foot, kept between checks
    cache_p = work / "rescan" / "numbers.json"
    try:
        cache = json.loads(cache_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    fresh: dict = {}
    # page numbers the person typed for pages where none could be read:
    # work/page_numbers.json {"<page key>" or "<page key>:<0|1>": number}
    try:
        typed = json.loads((work / "page_numbers.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        typed = {}

    def cands_of(key, pi, lines, box, hfs, hebrew, gray):
        t = typed.get(f"{key}:{pi}", typed.get(key) if pi == 0 else None)
        if isinstance(t, (int, float)) and t > 0:
            return [(int(t), 9.0)]
        c = number_candidates(lines, box, hfs, hebrew)
        if gray is None:
            return c
        lp_ = work / "layout" / f"{key}.json"
        ck = f"{key}:{pi}"
        stamp = lp_.stat().st_mtime if lp_.exists() else 0
        hit = cache.get(ck)
        if hit and hit.get("stamp") == stamp:
            extra = [tuple(x) for x in hit["cands"]]
        else:
            extra = printed_number(gray, box)
        fresh[ck] = {"stamp": stamp, "cands": [list(x) for x in extra]}
        whole = [n for n, sc in extra if n >= 10 and sc >= 1.5]
        if whole:
            # the number read alone at the foot beats what the page's OCR made
            # of the same corner: a lone figure (a curl of the border, a note
            # marker) or the number with a bit of its oval ("1330" for 330)
            c = [(n, sc) for n, sc in c if n >= 10 and not any(n != m and str(m) in str(n) for m in whole)]
        merged = dict(c)
        for n, sc in extra:
            # read alone, cleaned of its frame: the better reading of the two
            merged[n] = max(merged.get(n, 0), sc + (0.6 if sc >= 2.0 else 0))
        return sorted(merged.items(), key=lambda kv: -kv[1])

    slots: list[dict] = []          # one per printed page (two per spread photo)
    for img_no, lp in enumerate(lays, 1):
        lay = json.loads(lp.read_text(encoding="utf-8"))
        W, H = lay.get("size", [0, 0])
        hebrew = lay.get("source_lang", lay.get("source")) == "Hebrew" or lay.get("direction") == "rtl"
        if hebrew and lex is None:
            lex = lexicon.load() or {}
        rtl = lay.get("direction") == "rtl"
        g = lay.get("gutter")
        parts = [(0, g), (g, W)] if g else [(0, W)]
        if rtl:
            parts = parts[::-1]
        page_of = {st["id"]: st.get("page", 0) for st in lay.get("streams", [])}
        per: dict[int, list] = {i: [] for i in range(len(parts))}
        segs_of: dict[int, list] = {i: [] for i in range(len(parts))}
        hf: dict[int, set] = {i: set() for i in range(len(parts))}
        for sg in lay.get("segments", []):
            pi = page_of.get(sg.get("stream"))
            if pi is None:
                cx = (sg["bbox"][0] + sg["bbox"][2]) / 2
                pi = next((i for i, (a, b) in enumerate(parts) if a <= cx < b), 0)
            pi = min(pi, len(parts) - 1)
            segs_of[pi].append(sg)
            for ln in sg.get("lines", []):
                per[pi].append(ln)
                if sg.get("role") in ("head", "foot", "pageno"):
                    hf[pi].add(id(ln))
        img = work / "pages" / lay.get("image", lp.stem + ".png")
        gray = None
        if img.exists():
            with Image.open(img) as im:
                gray = np.array(im.convert("L"))
            if gray.shape[1] != W and W:
                gray = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)
        src = lay.get("source", "")
        name = (upload_names or {}).get(lp.stem) or src or lp.stem
        for pi, (a, b) in enumerate(parts):
            box = [a, 0, b, H]
            st = page_stats(gray, per[pi], box, hebrew, lex, hf[pi]) if gray is not None else {"lines": len(per[pi])}
            if lay.get("error"):     # the reader failed on this page (extract._read_page)
                st["error"] = str(lay["error"])
            if lay.get("network"):   # read with the local OCR alone: a web reader was out of reach
                st["network"] = str(lay["network"])
            st["contents"] = contents_page(segs_of[pi])
            side = ""
            if len(parts) == 2:
                side = ("right" if pi == 0 else "left") if rtl else ("left" if pi == 0 else "right")
            slots.append({"image": img_no, "key": lp.stem, "file": name,
                          "pdf_page": _pdf_page(lay.get("image", "")) if src.lower().endswith(".pdf") else None,
                          "side": side, "spread": len(parts) == 2, "hebrew": hebrew,
                          "cands": cands_of(lp.stem, pi, per[pi], box, hf[pi], hebrew, gray), "stats": st,
                          "gray": gray, "box": box, "segs": segs_of[pi]})
    if write and fresh != {k: v for k, v in cache.items() if k in fresh}:
        cache_p.parent.mkdir(exist_ok=True)
        fileio.write_text(cache_p, json.dumps(fresh))
    # the book's usual values
    book: dict = {}
    for k in ("sharp", "conf", "low_share", "known"):
        vals = [s["stats"][k] for s in slots if s["stats"].get(k) is not None and s["stats"].get("lines", 0) >= 5]
        if len(vals) >= 3:
            book[k] = float(np.median(vals))
    # a lone page in a book photographed as spreads: its blank other side
    # was not photographed (no request to add it)
    spreads = sum(1 for s in slots if s["spread"]) >= 0.6 * len(slots)
    # single pages saved in swapped pairs: put them right for the checks
    # below, and say which (the app puts them in order)
    swapped = []
    if not spreads:
        for i in swapped_pairs([s["cands"] for s in slots]):
            swapped.append([_ref(slots[i] | {"printed": ""}), _ref(slots[i + 1] | {"printed": ""})])
            slots[i], slots[i + 1] = slots[i + 1], slots[i]
    flex = [1 if spreads and not s["spread"] else 0 for s in slots]
    chain, step = fit_numbers([s["cands"] for s in slots], flex=flex)
    nums = number_of_slots(len(slots), chain, step)
    hebrew = any(s["hebrew"] for s in slots)
    read_at = {si for si, _ in chain}
    counted = counted_slots(chain, step)
    for si, (s, n) in enumerate(zip(slots, nums)):
        s["printed"] = page_label(n, step, hebrew)
        # a number not read on the page: counted for certain between two
        # pages that were read ("counted"), or only guessed past the first or
        # last reading ("assumed", for the person to check)
        s["counted"] = bool(s["printed"]) and si in counted
        s["assumed"] = bool(s["printed"]) and si not in read_at and si not in counted
        s["typed"] = bool(s["cands"]) and s["cands"][0][1] >= 9.0
    if write:
        _write_page_numbers(work, slots, nums, read_at, counted)
    if debug:  # measures of every page, for tuning
        for s in slots:
            print(s["image"], s["side"], s["printed"], s["cands"][:3],
                  {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s["stats"].items() if k != "words"})
        print("book", book)
    pages = []
    offline: list[dict] = []       # pages a web reader could not help with (net.py)
    for s in slots:
        iss = _issues(s["stats"], book)
        if any(i["kind"] in ("confidence", "cut", "words") and i["level"] == "rescan" for i in iss) \
                and s.get("gray") is not None:
            s["stats"]["turned"] = turned(s["gray"], s["box"], s["hebrew"])
            if s["stats"]["turned"]:
                iss = _issues(s["stats"], book)
        if s["stats"].get("error"):
            from .net import looks_like_network
            if looks_like_network(s["stats"]["error"]):
                # the photo is not at fault: the connection is (offline, or certificates)
                offline.append({**_ref(s), "read": False, "why": s["stats"]["error"]})
                continue
            iss = [{"kind": "error", "level": "rescan",
                    "text": f"the page could not be read ({_short(s['stats']['error'])})"}]
        if s["stats"].get("network"):
            offline.append({**_ref(s), "read": True, "why": s["stats"]["network"]})
        if iss:
            pages.append({"image": s["image"], "key": s["key"], "file": s["file"], "pdf_page": s["pdf_page"],
                          "side": s["side"], "printed": s["printed"], "issues": iss,
                          "turn": s["stats"].get("turned", 0)})
    # spots read badly on pages that are otherwise fine: a crop of each, for
    # the person (or, if they allow it, an AI model) to read
    spots = []
    # a book printed with vowel points reads with lower confidence all
    # through: a spot is unclear against the book's own usual boxes
    sc = [_seg_conf(sg) for s in slots for sg in s["segs"] if sg.get("kind") != "keep" and
          len((sg.get("text") or "").strip()) >= 8 and sg.get("role") not in ("head", "foot", "pageno")]
    seg_limit = min(62.0, float(np.median(sc)) - 20) if len(sc) >= 10 else 62.0
    word_spots: list[dict] = []
    retake = {(p["key"], p["side"]) for p in pages if any(i["level"] == "rescan" for i in p["issues"])}
    for s in slots:
        if (s["key"], s["side"]) in retake or s.get("gray") is None or s["stats"].get("text_lines", 0) < 5:
            continue
        clean = _without_ornaments(s["gray"], s["segs"])
        found = unclear_segments(clean, s["hebrew"], lex, max_conf=seg_limit)
        if len(found) > max(4, 0.4 * len(s["segs"])):
            continue    # the whole page is the problem, not a spot
        # single doubtful words in the boxes that read well otherwise
        uw = unclear_words(clean, s["hebrew"], lex, {sg["id"] for sg in found})
        for u in sorted(uw, key=lambda u: (-u["doubt"], u["conf"]))[:WORDS_PER_PAGE]:
            u["where"] = _ref(s)
            u["crop"] = _save_word_crop(work, s["key"], u, s["gray"]) if write else ""
            word_spots.append(u)
        for sg in found:
            crop = _save_crop(work, s["key"], sg, s["gray"]) if write else ""
            body = float(np.median([l.get("body") or l.get("height", 20) * 0.5 for l in sg["lines"]]))
            sh = _sharpness(s["gray"], [l["bbox"] for l in sg["lines"]], body)
            spots.append({"where": _ref(s), "seg": sg["id"], "crop": crop, "ocr": sg.get("text", ""),
                          "bbox": sg["bbox"], "conf": round(_seg_conf(sg), 1),
                          # a sharp photo that OCR still misread (an unusual typeface): a
                          # new photo will not help, typing it (or the AI reader) will
                          "clear": bool(sh is not None and book.get("sharp") and sh >= 0.8 * book["sharp"])})
    seq = sequence_problems([s["cands"] for s in slots], chain, step, flex)
    # the same page twice (by its words), whether or not it is numbered
    for i in range(1, len(slots)):
        for j in range(max(0, i - 3), i):
            a, b = set(slots[i]["stats"].get("words", [])), set(slots[j]["stats"].get("words", []))
            if len(a) >= 40 and len(b) >= 40 and len(a & b) / len(a | b) > 0.7 and \
                    slots[i]["image"] != slots[j]["image"]:
                if not any(p["type"] == "duplicate" and p["slot"] == i for p in seq):
                    seq.append({"type": "duplicate", "slot": i, "same_as": j, "number": None})
    problems = []
    for p in seq:
        if p["type"] == "missing":
            a, b = slots[p["after"]], slots[p["before"]]
            q = {"type": "missing", "numbers": p["numbers"], "count": p["count"], "exact": p["exact"],
                 "after": _ref(a), "before": _ref(b), "folio": step < 1}
            # one page short beside a section title page printed without a
            # number: most likely the title's blank back, left out on purpose
            title = next((slots[k] for k in range(p["after"], p["before"] + 1)
                          if _title_page(slots[k]["stats"]) and not slots[k]["cands"]), None)
            if p["count"] == 1 and step == 1.0 and title is not None:
                q["blank"] = _ref(title)
            problems.append(q)
        else:
            s = slots[p["slot"]]
            q = {"type": p["type"], "where": _ref(s), "number": p.get("number")}
            if p["type"] == "out_of_order":
                q["after"], q["before"] = _ref(slots[p["after"]]), _ref(slots[p["before"]])
            else:
                q["same_as"] = _ref(slots[p["same_as"]])
            problems.append(q)
    report = {"version": 1, "images": len(lays), "pages": len(slots),
              "numbering": {"found": len(chain), "step": step,
                            "first": slots[chain[0][0]]["printed"] if chain else "",
                            "last": slots[chain[-1][0]]["printed"] if chain else ""},
              "book": {k: round(v, 3) for k, v in book.items()},
              "sequence": problems, "pages_to_check": pages, "unclear": spots, "unclear_words": word_spots,
              "swapped": swapped,
              # one entry per photo read without a web reader that was out of reach
              "offline": list({o["key"]: o for o in offline}.values()),
              # every image in reading order with its page number, and whether that
              # number was read on the page or assumed from the pages around it
              "page_numbers": [{**_ref(s), "slot": i} for i, s in enumerate(slots)]}
    report["rescan"] = rescan_list(report)
    if write:
        fileio.write_json(work / "rescan.json", report)
    return report


def _write_page_numbers(work: Path, slots: list[dict], nums: list, read_at: set, counted: set) -> int:
    """Put the page number fitted over the whole book into each layout:

      "page_numbers": [{"side", "number", "label", "how"}]   one per printed page of the image

    how: "read" (on this page, and it fits the book's sequence), "typed" (by
    the person), "counted" (not read here, but certain between two pages
    that were), "assumed" (guessed past the first or last reading), "none".
    The page's `pageno` segment (when it has just one) also gets "page_number".
    What OCR read stays as it is: the segment's text is not touched, since the
    number may be printed in Hebrew letters or with ornaments round it.
    A layout is written only when its numbers changed, and keeps its file
    time (the foot-number cache and the app tell a re-read page by it).
    Returns the layouts written."""
    import os
    by_key: dict[str, list] = {}
    for si, (s, n) in enumerate(zip(slots, nums)):
        how = "none" if n is None else "typed" if s.get("typed") and si in read_at else "read" if si in read_at \
            else "counted" if si in counted else "assumed"
        num = None if n is None else int(n) if float(n) == int(n) else float(n)
        seg = [sg.get("id") for sg in s["segs"] if sg.get("role") == "pageno"]
        by_key.setdefault(s["key"], []).append(
            ({"side": s["side"], "number": num, "label": s["printed"], "how": how}, seg[0] if len(seg) == 1 else None))
    written = 0
    for key, rows in by_key.items():
        lp = work / "layout" / f"{key}.json"
        try:
            lay = json.loads(lp.read_text(encoding="utf-8"))
            st = lp.stat()
        except (OSError, ValueError):
            continue
        want = [r for r, _ in rows]
        seg_no = {sid: r["number"] for r, sid in rows if sid is not None and r["number"] is not None}
        have = {sg.get("id"): sg["page_number"] for sg in lay.get("segments", []) if "page_number" in sg}
        if lay.get("page_numbers") == want and have == seg_no:
            continue
        lay["page_numbers"] = want
        for sg in lay.get("segments", []):
            if sg.get("id") in seg_no:
                sg["page_number"] = seg_no[sg["id"]]
            else:
                sg.pop("page_number", None)
        fileio.write_json(lp, lay)
        try:
            os.utime(lp, ns=(st.st_atime_ns, st.st_mtime_ns))
        except OSError:
            pass
        written += 1
    return written


def _ornament(gray: np.ndarray, line: dict) -> bool:
    """A border, a divider or a row of dots read as a line of text: its ink
    repeats one pattern along the line (letters do not)."""
    x0, y0, x1, y1 = (int(v) for v in line["bbox"])
    c = gray[max(0, y0):y1, max(0, x0):x1]
    h = y1 - y0
    if c.size < 100 or h <= 0 or (x1 - x0) < 4 * h:
        return False
    paper = float(np.percentile(c, 90))
    prof = (c < 0.6 * paper).astype(np.float32).mean(0)
    prof -= prof.mean()
    if float(prof.std()) < 1e-6:
        return False
    n = len(prof)
    ac = np.correlate(prof, prof, "full")[n - 1:]
    ac /= ac[0]
    body = float(line.get("body") or h / 2)
    lo, hi = max(4, int(0.5 * body)), min(n // 3, int(8 * body))
    return hi > lo and float(ac[lo:hi].max()) >= 0.6


def _without_ornaments(gray: np.ndarray, segs: list[dict]) -> list[dict]:
    """The page's text boxes with border and divider lines taken out (a box
    of nothing else is left out)."""
    out = []
    for sg in segs:
        ls = sg.get("lines") or []
        keep = [l for l in ls if float(l.get("conf", 0)) >= 85 or not _ornament(gray, l)]
        if len(keep) == len(ls):
            out.append(sg)
        elif keep:
            out.append({**sg, "lines": keep, "bbox": _union([l["bbox"] for l in keep]),
                        "text": " ".join(l["text"] for l in keep if l.get("text"))})
    return out


def _seg_conf(sg: dict) -> float:
    ls = [l for l in sg.get("lines", []) if (l.get("text") or "").strip()]
    w = sum(len(l["text"]) for l in ls)
    return sum(float(l.get("conf", 0)) * len(l["text"]) for l in ls) / w if w else 0.0


SURE_CONF = 88.0    # a box read this surely is not unclear for its unknown words alone


def unclear_segments(segs: list[dict], hebrew: bool, lex: dict | None, max_conf: float = 62) -> list[dict]:
    """Text boxes OCR read badly: low confidence, or (Hebrew) mostly words
    not in the word list. Running heads, page numbers, junk read in
    pictures, and boxes the person (or the AI reader) already fixed are left out."""
    out = []
    for sg in segs:
        if sg.get("role") in ("head", "foot", "pageno") or sg.get("fixed_by") or not sg.get("id") \
                or sg.get("kind") == "keep":    # kept as printed (a verse in the target language)
            continue
        text = sg.get("text") or ""
        if len(text.strip()) < 8 or not any(wordish(l) for l in sg.get("lines", [])):
            continue
        bad = _seg_conf(sg) < max_conf
        ws = _hebrew_words(text) if hebrew and lex else []
        if bad and len(ws) >= 3 and sum(1 for w in ws if w in lex) >= 0.75 * len(ws):
            bad = False     # unsure, but the words it read are real words
        elif bad and len(ws) == 2 and all(w in lex for w in ws) and \
                not re.search(r"[^\s\w\"'׳״()\[\].,:;\-–]", text):
            bad = False     # a short title (פרשת תרומה תשס"ז): both words real, nothing stray
        if not bad and ws and _seg_conf(sg) < SURE_CONF:
            # words not in the list, read with high confidence, are words the
            # list lacks (Yiddish, names, modern Hebrew), not misreads
            bad = len(ws) >= 4 and sum(1 for w in ws if w not in lex) > 0.5 * len(ws)
        if bad:
            out.append(sg)
    return out


WORDS_PER_PAGE = 12  # unclear words listed for one page at most (the most doubtful first)
# Which single words are unclear is decided by doubt.py: one doubt score a
# word (0-100) from a rule trained per reader on words whose truth is known,
# and a limit per reader (data/doubt.json). Text without a word list (not
# Hebrew) goes by confidence alone: under WORD_BAD.
WORD_BAD = 20


def _fixed_word(ln: dict, w: dict) -> bool:
    """Did a person (or a reader they allowed) already settle this word?"""
    if w.get("x0") is None:
        return False
    for f in ln.get("word_fixes", []):
        if min(w["x1"], f["x1"]) - max(w["x0"], f["x0"]) > 0.5 * min(w["x1"] - w["x0"], f["x1"] - f["x0"]):
            return True
    return False


def unclear_words(segs: list[dict], hebrew: bool, lex: dict | None, skip: set | None = None,
                  limit: float | None = None) -> list[dict]:
    """Single words OCR read badly inside boxes that are otherwise fine (one
    doubtful word in a long paragraph): words whose doubt (doubt.py: the
    reader's confidence against its line and page, the word list, the
    word's shape) reaches the limit of the reader that read the line
    (LIMIT overrides it). SEGS: the page's boxes (the page's usual
    confidence is taken from them). Needs the words OCR kept with each line
    (layout.line_words); lines without them give nothing. Boxes in SKIP
    (already unclear as a whole), running heads, page numbers, kept text and
    boxes or words already fixed are left out. Each word:
    {"seg", "line", "word" (index among the line's words), "text", "bbox",
    "line_bbox", "conf", "doubt"}."""
    out = []
    page = doubt.page_level(segs)
    for sg in segs:
        if sg.get("role") in ("head", "foot", "pageno") or sg.get("fixed_by") or not sg.get("id") \
                or sg.get("kind") == "keep" or (skip and sg["id"] in skip):
            continue
        for li, ln in enumerate(sg.get("lines", [])):
            ws = L.line_words(ln)
            if not ws or not wordish(ln):
                continue
            ds = doubt.line(ln, ws, lex, hebrew, page)
            lim = doubt.limit(ln, hebrew, lex) if limit is None else limit
            for wi, (w, d) in enumerate(zip(ws, ds)):
                if d is None or d < lim or w["x0"] is None or _fixed_word(ln, w):
                    continue
                t = w["text"]
                if sum(ch.isalpha() for ch in t) < 2:
                    continue    # a stop, a lone letter, a number: read unsurely as a rule
                out.append({"seg": sg["id"], "line": li, "word": wi, "text": t, "bbox": L.word_box(ln, w),
                            "line_bbox": list(ln["bbox"]), "conf": w["conf"], "doubt": d})
    return out


def _save_word_crop(work: Path, key: str, u: dict, gray: np.ndarray) -> str:
    """work/rescan/<page>_<box>_<line>_<word>.png: the word with its
    neighbours on the line (two line heights each side), so it can be read
    in context."""
    x0, y0, x1, y1 = u["bbox"]
    lx0, ly0, lx1, ly1 = u["line_bbox"]
    h = max(8, ly1 - ly0)
    H, W = gray.shape
    a, b = max(0, max(lx0, x0 - 2 * h) - h // 3), min(W, min(lx1, x1 + 2 * h) + h // 3)
    crop = gray[max(0, ly0 - h // 3):min(H, ly1 + h // 3), a:max(b, a + 1)]
    d = work / "rescan"
    d.mkdir(exist_ok=True)
    rel = f"rescan/{key}_{u['seg']}_{u['line']}_{u['word']}.png"
    fileio.imwrite(work / rel, crop)
    return rel


def _save_crop(work: Path, key: str, sg: dict, gray: np.ndarray) -> str:
    """work/rescan/<page>_<box>.png: the box with a little margin. Returns
    its path inside the work folder."""
    x0, y0, x1, y1 = sg["bbox"]
    pad = int(0.6 * max([l.get("height", 20) for l in sg.get("lines", [])] or [20]))
    H, W = gray.shape
    crop = gray[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
    d = work / "rescan"
    d.mkdir(exist_ok=True)
    rel = f"rescan/{key}_{sg['id']}.png"
    fileio.imwrite(work / rel, crop)
    return rel


def _ref(s: dict) -> dict:
    return {"image": s["image"], "key": s["key"], "file": s["file"], "pdf_page": s["pdf_page"],
            "side": s["side"], "printed": s["printed"], "assumed": s.get("assumed", False),
            "counted": s.get("counted", False), "typed": s.get("typed", False)}


def describe(ref: dict, with_side: bool = True) -> str:
    """'image 14 (page 14 of part2.pdf), left page, p. 27'."""
    t = f"image {ref['image']}"
    if ref.get("pdf_page"):
        t += f" (page {ref['pdf_page']} of {ref['file']})"
    elif ref.get("file") and ref["file"] != ref.get("key"):
        t += f" ({ref['file']})"
    if with_side and ref.get("side"):
        t += f", {ref['side']} page"
    if ref.get("printed"):
        t += f", {ref['printed']}" + (" (assumed)" if ref.get("assumed") else "")
    return t


def _numbers(nums: list[int], folio: bool) -> str:
    if not nums:
        return ""
    unit = "daf" if folio else ("p." if len(nums) == 1 else "pp.")
    runs, start = [], nums[0]
    for a, b in zip(nums, nums[1:] + [None]):
        if b != a + 1:
            runs.append(f"{start}" if start == a else f"{start}–{a}")
            start = b
    return f"{unit} {', '.join(runs)}"


def rescan_list(report: dict) -> list[dict]:
    """One entry per thing to ask for, most important first:
    {"action": "add" | "retake" | "move" | "remove" | "check", "text", ...refs}."""
    out = []
    sw = report.get("swapped") or []
    if sw:
        ex = sw[0]
        out.append({"action": "order", "pairs": sw,
                    "text": f"{len(sw)} pair{'s' if len(sw) > 1 else ''} of facing pages {'were' if len(sw) > 1 else 'was'} "
                            f"saved in the wrong order (e.g. {describe(ex[0], False)} and {describe(ex[1], False)}); "
                            "they are put back in order."})
    assumed = [r for r in report.get("page_numbers", []) if r.get("assumed")]
    if assumed:
        out.append({"action": "assumed", "pages": assumed,
                    "text": f"{len(assumed)} page number{'s were' if len(assumed) > 1 else ' was'} not readable and "
                            "assumed from the pages around them: please double-check those pages."})
    for p in report["sequence"]:
        if p["type"] == "missing":
            what = _numbers(p["numbers"], p.get("folio")) or f"{p['count']} page{'s' if p['count'] > 1 else ''}"
            if not p["exact"] and p["numbers"]:
                what = f"{p['count']} of {what}"
            if p.get("blank"):
                out.append({"action": "add", "after": p["after"], "before": p["before"], "blank": p["blank"],
                            "text": f"Missing {what}: most likely the blank back of the section title page "
                                    f"({describe(p['blank'], False)}). Only if it has print on it, photograph "
                                    f"it and add it between {describe(p['after'], False)} and "
                                    f"{describe(p['before'], False)}."})
                continue
            out.append({"action": "add", "after": p["after"], "before": p["before"],
                        "text": f"Missing {what}: photograph and add {'them' if p['count'] > 1 else 'it'} between "
                                f"{describe(p['after'], False)} and {describe(p['before'], False)}."})
        elif p["type"] == "out_of_order":
            out.append({"action": "move", "where": p["where"],
                        "text": f"{describe(p['where'])} looks out of place: it belongs between "
                                f"{describe(p['after'], False)} and {describe(p['before'], False)}."})
        elif p["type"] == "duplicate":
            out.append({"action": "remove", "where": p["where"],
                        "text": f"{describe(p['where'])} looks like the same page as {describe(p['same_as'])} "
                                "(uploaded twice?)."})
    by_image: dict[int, list] = {}
    for pg in report["pages_to_check"]:
        by_image.setdefault(pg["image"], []).append(pg)
    for img, pgs in sorted(by_image.items(), key=lambda kv: kv[0]):
        level = "rescan" if any(i["level"] == "rescan" for p in pgs for i in p["issues"]) else "check"
        reasons = []
        for p in pgs:
            why = "; ".join(i["text"] for i in p["issues"])
            who = ", ".join(x for x in (f"{p['side']} page" if p["side"] else "", p["printed"]) if x)
            reasons.append(f"{who}: {why}" if who else why)
        ref = {k: pgs[0][k] for k in ("image", "key", "file", "pdf_page")}
        ref.update(side="", printed=", ".join(p["printed"] for p in pgs if p["printed"]))
        verb = "Retake" if level == "rescan" else "Check"
        out.append({"action": "retake" if level == "rescan" else "check", "where": ref,
                    "text": f"{verb} {describe({**ref, 'printed': ''})}: " + "; ".join(reasons) + "."})
    off = report.get("offline") or []
    if off:
        unread = [o for o in off if not o.get("read")]
        why = _short(off[0].get("why", ""), 90)
        text = (f"{len(off)} photo{'s were' if len(off) > 1 else ' was'} read without the online reader"
                f"{'' if not unread else f' ({len(unread)} not read at all)'}, because it could not be "
                f"reached ({why}). The photos are fine: nothing needs to be photographed again. Check the "
                "internet connection, then read the pages again for the best text.")
        out.append({"action": "network", "pages": off, "text": text})
    for u in report.get("unclear", []):
        out.append({"action": "unclear", "where": u["where"], "seg": u["seg"], "crop": u["crop"], "ocr": u["ocr"],
                    "clear": u.get("clear", False),
                    "text": f"OCR misread a spot on {describe(u['where'])} (the photo is clear; the type is "
                            f"hard for OCR): it read “{_short(u['ocr'])}”. Type the text, or let the AI "
                            "reader try." if u.get("clear") else
                            f"Unclear spot on {describe(u['where'])}: OCR read “{_short(u['ocr'])}”. Send a "
                            "clear close-up photo of it, or type the text."})
    order = {"network": -1, "order": 0, "add": 1, "retake": 2, "move": 3, "remove": 4, "unclear": 5, "check": 6,
             "assumed": 7}
    # a page that is most likely blank comes after the photos to check
    out.sort(key=lambda e: 6.5 if e.get("blank") else order[e["action"]])
    return out


def _short(t: str, n: int = 60) -> str:
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n - 1] + "…"


def set_text(work: Path, key: str, seg_id: str, text: str, how: str) -> None:
    """Put text read by the person (how='typed' or 'photo') or an AI model
    ('ai') into box seg_id of page key. The page's translation is dropped,
    so it is translated again with the right text."""
    lp = Path(work) / "layout" / f"{key}.json"
    lay = json.loads(lp.read_text(encoding="utf-8"))
    sg = next((x for x in lay["segments"] if x.get("id") == seg_id), None)
    if sg is None:
        raise KeyError(f"no box {seg_id!r} on page {key!r}")
    sg["ocr_text"] = sg.get("ocr_text", sg.get("text", ""))
    sg["text"] = " ".join(text.split())
    sg["fixed_by"] = how
    fileio.write_json(lp, lay)
    for f in (Path(work) / "translations" / f"{key}.json", Path(work) / "out" / f"{key}.jpg"):
        if f.exists():
            f.unlink()


def _iou(a: list, b: list) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    both = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / both if both > 0 else 0.0


def _put_word(ln: dict, wi: int, text: str, how: str) -> bool:
    """Word WI of the line's text becomes TEXT; the fix is noted on the line
    ("word_fixes": where the word stands, what it was, who settled it)."""
    ws = L.line_words(ln)
    toks = (ln.get("text") or "").split()
    text = " ".join(text.split())
    if not ws or not 0 <= wi < len(toks) or not text or ws[wi]["x0"] is None:
        return False
    ln.setdefault("ocr_text", ln["text"])
    was, toks[wi] = toks[wi], text
    ln["text"] = " ".join(toks)
    ln.setdefault("word_fixes", []).append({"x0": ws[wi]["x0"], "x1": ws[wi]["x1"], "text": text,
                                            "was": was, "by": how})
    return True


def set_word(work: Path, key: str, seg_id: str, line: int, word: int, text: str, how: str) -> None:
    """Put the right reading of ONE word (an entry of the report's
    "unclear_words": its "seg", "line", "word") into the layout of page key:
    typed by the person (how='typed'), or read by another reader. The same
    text as OCR's says "it is right as read". The rest of the box is left as
    it is; the page's translation is dropped, as in set_text."""
    lp = Path(work) / "layout" / f"{key}.json"
    lay = json.loads(lp.read_text(encoding="utf-8"))
    sg = next((x for x in lay["segments"] if x.get("id") == seg_id), None)
    if sg is None or not 0 <= line < len(sg.get("lines", [])):
        raise KeyError(f"no line {line} in box {seg_id!r} on page {key!r}")
    if not _put_word(sg["lines"][line], word, text, how):
        raise KeyError(f"no word {word} in line {line} of box {seg_id!r} on page {key!r}")
    sg["text"] = L.join_lines(ln["text"] for ln in sg["lines"] if ln.get("text"))
    fileio.write_json(lp, lay)
    for f in (Path(work) / "translations" / f"{key}.json", Path(work) / "out" / f"{key}.jpg"):
        if f.exists():
            f.unlink()


def _carry_word_fixes(old: dict, lay: dict) -> int:
    """Single words a person settled (set_word) are put into the lines of
    the new reading that lie in the same place."""
    n = 0
    new_lines = [(sg, ln) for sg in lay.get("segments", []) if not sg.get("fixed_by") for ln in sg.get("lines", [])]
    for osg in old.get("segments", []):
        for oln in osg.get("lines", []):
            for f in oln.get("word_fixes", []):
                hit = max(new_lines, key=lambda x: _iou(oln["bbox"], x[1]["bbox"]), default=None)
                if hit is None or _iou(oln["bbox"], hit[1]["bbox"]) < 0.5:
                    continue
                sg, ln = hit
                ws = L.line_words(ln) or []
                wi = next((i for i, w in enumerate(ws) if w["x0"] is not None and
                           min(w["x1"], f["x1"]) - max(w["x0"], f["x0"]) > 0.5 * (f["x1"] - f["x0"])), None)
                if wi is None:
                    continue
                if ws[wi]["text"] == f["text"]:
                    ln.setdefault("word_fixes", []).append(dict(f))
                elif not _put_word(ln, wi, f["text"], f["by"]):
                    continue
                sg["text"] = L.join_lines(l["text"] for l in sg["lines"] if l.get("text"))
                n += 1
    return n


def carry_fixes(old: dict, lp: Path) -> int:
    """A page read a second time (with the reader tuned to the book): the
    boxes of the first reading whose text was settled (fixed_by: typed by
    the person, read from a close-up, settled by other readers) keep that
    text in the new layout at lp. A box is the same box when it lies in the
    same place (the two share at least half their area). Returns the number
    of boxes carried over; the layout is rewritten if any."""
    fixed = [x for x in old.get("segments", []) if x.get("fixed_by") and x.get("bbox")]
    words = any(ln.get("word_fixes") for x in old.get("segments", []) for ln in x.get("lines", []))
    if not fixed and not words:
        return 0
    lay = json.loads(Path(lp).read_text(encoding="utf-8"))
    n = _carry_word_fixes(old, lay) if words else 0
    for x in fixed:
        new = max((y for y in lay.get("segments", []) if y.get("bbox") and not y.get("fixed_by")),
                  key=lambda y: _iou(x["bbox"], y["bbox"]), default=None)
        if new is None or _iou(x["bbox"], new["bbox"]) < 0.5:
            continue
        new["ocr_text"] = new.get("text", "")
        new["text"], new["fixed_by"] = x["text"], x["fixed_by"]
        n += 1
    if n:
        fileio.write_json(Path(lp), lay)
    return n


def summary(report: dict) -> str:
    """The report in plain words for the person."""
    items = report.get("rescan") or []
    n = report.get("numbering", {})
    head = f"{report['images']} images, {report['pages']} pages"
    if n.get("found"):
        head += f"; printed numbers found from {n['first']} to {n['last']}"
    if not items:
        return head + ". Every page read well; nothing to rescan."
    lines = [head + ". If you can, please rescan or fix these:"]
    for i, e in enumerate(items, 1):
        lines.append(f"{i}. {e['text']}")
    return "\n".join(lines)


def read_closeup(photo: Path, hebrew: bool) -> str:
    """Text of a close-up photo of one unclear spot, sent by the person (they
    see it, and can correct it, before it is used)."""
    import os
    import subprocess
    from . import models
    tessdata, heb = models.hebrew_setup("rivok", None) if hebrew else (None, "heb")
    lang = heb if hebrew else "eng"
    cmd = ["tesseract", str(photo), "-"] + (["--tessdata-dir", str(tessdata)] if tessdata else []) + \
        ["-l", lang, "--psm", "6"]
    try:
        out = fileio.run(cmd, capture_output=True, text=True, timeout=300,
                             env={**os.environ, "OMP_THREAD_LIMIT": "1"}, encoding="utf-8", errors="replace").stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    return " ".join(out.split())
