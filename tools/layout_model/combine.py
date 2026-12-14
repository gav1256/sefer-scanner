"""Combine the learned layout detector with the rules engine, page by page and
across the book (Fable review, 2026-12-14).

- text blocks, headings, ornaments, pictures, frames: the detector
- drop caps: the detector, kept only where a drop cap can sit (beside the top
  of a text block, at least two lines high, off the page edge)
- running heads: the rules engine's heads near the top, plus the detector's
  short boxes above the head band; head text voted across the book
- page numbers: by location agreement between the rules engine and the
  detector, the number read straight from its cartouche, then checked
  against the book's page sequence (digits or Hebrew letters)

python tools/layout_model/combine.py PRED.json SIZES.json RULES_WORK IMAGES -o OUT.json
(PRED = raw predict.py output; RULES_WORK = `sefer_ocr extract` work folder)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import postrules  # noqa: E402

TOP_CUT = 0.3          # detector cut-off for boxes in the head zone


# ---------------------------------------------------------------- page numbers

def _gate(b, W, H, centre=None):
    """Page-number geometry: top or bottom 10%, narrow, near the usual spot."""
    x, y, w, h = b
    if not (y + h < 0.1 * H or y > 0.9 * H) or w > 0.1 * W:
        return False
    cx = centre if centre is not None else W / 2
    return abs(x + w / 2 - cx) < 0.08 * W


def read_cartouche(image, box):
    """Digits inside a page-number box: grow the box, upscale, threshold, drop
    ink touching the crop border (the cartouche's oval), one tesseract word.
    The detector's box is often a little off, so two sizes are tried.
    Returns (text, conf) or (None, 0)."""
    best = (None, 0.0)
    for grow in (1.0, 1.4):
        r = _read_crop(image, box, grow)
        if r[1] > best[1]:
            best = r
        if best[1] >= 85:
            break
    return best


def _read_crop(image, box, grow):
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    W, H = image.size
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    half_w, half_h = 1.2 * max(w, h) * grow, 0.8 * h * grow
    crop = image.convert("L").crop((max(0, int(cx - half_w)), max(0, int(cy - half_h)),
                                    min(W, int(cx + half_w)), min(H, int(cy + half_h))))
    crop = crop.resize((crop.width * 3, crop.height * 3), Image.LANCZOS)
    a = np.asarray(crop)
    hist = np.bincount(a.ravel(), minlength=256).astype(float)
    p = hist / hist.sum()
    om, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu[-1] * om - mu) ** 2 / (om * (1 - om))
    # printed digits are near black; the oval's grey rim and the band's
    # shading must not join them into one blob touching the border
    t = min(int(np.nanargmax(sb)), int(np.percentile(a, 2)) + 40)
    ink = a <= t
    lab, n = ndimage.label(ink)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    for e in edge:
        ink[lab == e] = False
    out = Image.fromarray(np.where(ink, 0, 255).astype("uint8"))
    best = (None, 0.0)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "c.png"
        out.save(f)
        for psm in ("8", "7"):
            try:
                tsv = subprocess.run(["tesseract", str(f), "-", "--psm", psm, "-c",
                                      "tessedit_char_whitelist=0123456789", "tsv"],
                                     capture_output=True, text=True, timeout=120).stdout
            except subprocess.TimeoutExpired:
                continue
            for line in tsv.splitlines()[1:]:
                c = line.split("\t")
                if len(c) >= 12 and re.fullmatch(r"\d{1,4}", c[11].strip()) and float(c[10]) > best[1]:
                    best = (c[11].strip(), float(c[10]))
            if best[1] >= 80:
                break
    return best


def _centre_close(a, b, W, H):
    return (abs(a[0] + a[2] / 2 - b[0] - b[2] / 2) < 0.04 * W
            and abs(a[1] + a[3] / 2 - b[1] - b[3] / 2) < 0.03 * H)


def page_number(lay, model, image, centre=None):
    """One page's page-number candidate: {bbox, text, conf, source} or None.
    `model` boxes are in image pixels."""
    W, H = image.size
    rules = []
    for s in lay.get("segments", []):
        if s.get("role") == "pageno":
            x0, y0, x1, y1 = s["bbox"]
            b = [x0, y0, x1 - x0, y1 - y0]
            if _gate(b, W, H, centre):
                rules.append((b, (s.get("text") or "").strip()))
    mbox = [b for b in model if b["category"] == "page_number"]
    if not mbox:
        found = postrules.read_page_number(image, None, [b for b in model if b["category"] in
                                                         ("text", "commentary", "footnote")])
        mbox = [found] if found else []
    mb = max(mbox, key=lambda b: b["score"])["bbox"] if mbox else None
    if mb is not None:
        txt, conf = read_cartouche(image, mb)
        txt0 = next((b.get("text") for b in mbox if b.get("text")), None)
        agree = [r for r in rules if _centre_close(r[0], mb, W, H)]
        if agree and agree[0][1]:
            rt = agree[0][1]
            if txt and txt != rt and conf >= 80:
                return {"bbox": mb, "text": txt, "conf": conf / 100, "source": "cartouche over rules"}
            return {"bbox": mb, "text": rt, "conf": 0.9 if rt in (txt, txt0) else 0.7, "source": "rules+model"}
        if txt or txt0:
            t = txt or txt0
            return {"bbox": mb, "text": t, "conf": max(conf / 100, 0.6 if txt0 == t else 0), "source": "model"}
        return {"bbox": mb, "text": None, "conf": 0.0, "source": "model box"}
    if rules:
        b, t = rules[0]
        return {"bbox": b, "text": t or None, "conf": 0.4, "source": "rules only"}
    return None


# ------------------------------------------------------------- Hebrew numerals

GEM = {"א": 1, "ב": 2, "ג": 3, "ד": 4, "ה": 5, "ו": 6, "ז": 7, "ח": 8, "ט": 9, "י": 10,
       "כ": 20, "ך": 20, "ל": 30, "מ": 40, "ם": 40, "נ": 50, "ן": 50, "ס": 60, "ע": 70,
       "פ": 80, "ף": 80, "צ": 90, "ץ": 90, "ק": 100, "ר": 200, "ש": 300, "ת": 400}
LOOKALIKE = {"ה": "ח", "ח": "ה", "ו": "ז", "ז": "ו", "ד": "ר", "ר": "ד", "ב": "כ", "כ": "ב"}


def gematria(s: str) -> int | None:
    s = re.sub("[\"'׳״\\s.]", "", s or "")
    if not s or any(c not in GEM for c in s):
        return None
    return sum(GEM[c] for c in s)


def to_hebrew(n: int) -> str:
    out = ""
    for v, c in ((400, "ת"), (300, "ש"), (200, "ר"), (100, "ק")):
        while n >= v:
            out, n = out + c, n - v
    if n in (15, 16):
        return out + ("טו" if n == 15 else "טז")
    for v, c in ((90, "צ"), (80, "פ"), (70, "ע"), (60, "ס"), (50, "נ"), (40, "מ"), (30, "ל"),
                 (20, "כ"), (10, "י"), (9, "ט"), (8, "ח"), (7, "ז"), (6, "ו"), (5, "ה"),
                 (4, "ד"), (3, "ג"), (2, "ב"), (1, "א")):
        while n >= v:
            out, n = out + c, n - v
    return out


def values(text: str) -> list[int]:
    """Possible numbers for a page-number reading: digits, or Hebrew letters
    with their look-alike alternates (one letter swapped)."""
    if not text:
        return []
    if re.fullmatch(r"\d{1,4}", text):
        return [int(text)]
    v = gematria(text)
    if v is None:
        return []
    alts = {v}
    s = re.sub("[\"'׳״\\s.]", "", text)
    for i, c in enumerate(s):
        if c in LOOKALIKE:
            a = gematria(s[:i] + LOOKALIKE[c] + s[i + 1:])
            if a:
                alts.add(a)
    return [v] + sorted(alts - {v})


def fit_sequence(cands: dict[int, dict], window: int = 6) -> dict[int, dict]:
    """cands: image index -> candidate. Offset = printed - index, voted per
    page parity over nearby confident pages (vFlat swaps facing pairs, so
    parities can differ). Fills gaps and overrules weak readings that
    disagree. Returns index -> {value, source}."""
    idx = sorted(cands)
    obs = {i: values(cands[i].get("text") or "") for i in idx}
    out = {}
    for i in idx:
        votes = Counter()
        for j in idx:
            if j == i or abs(j - i) > 2 * window or (j - i) % 2 or not obs[j]:
                continue
            votes[obs[j][0] - j] += cands[j]["conf"] + 0.1
        own = obs[i]
        if votes:
            off, w = votes.most_common(1)[0]
            want = i + off
            if own and want in own:
                out[i] = {"value": want, "source": "read, sequence agrees"}
            elif own and cands[i]["conf"] >= 0.85 and w < 1.5:
                out[i] = {"value": own[0], "source": "read"}
            elif w >= 1.0:
                out[i] = {"value": want, "source": "sequence" + (" (overrules %s)" % cands[i]["text"] if own else "")}
            elif own:
                out[i] = {"value": own[0], "source": "read, unconfirmed"}
        elif own:
            out[i] = {"value": own[0], "source": "read, unconfirmed"}
    return out


# --------------------------------------------------------------- running heads

def running_heads(lay, raw, W, H):
    heads = []
    for s in lay.get("segments", []):
        if s.get("role") == "head":
            x0, y0, x1, y1 = s["bbox"]
            letters = len(re.findall(r"[\u05d0-\u05ea]", s.get("text") or ""))
            # a head of one or two letters across a wide box is the band misread
            if y1 < 0.06 * H and letters >= 3 or (letters and (x1 - x0) < 2 * (y1 - y0)):
                heads.append({"category": "running_head", "bbox": [x0, y0, x1 - x0, y1 - y0],
                              "text": s.get("text"), "source": "rules"})
    bands = [b for b in raw if b["category"] == "ornament" and b["bbox"][2] > 0.6 * W
             and b["bbox"][1] < 0.1 * H and b["score"] >= TOP_CUT]
    limit = min((b["bbox"][1] + b["bbox"][3] / 2 for b in bands), default=0.05 * H)
    for b in raw:
        x, y, w, h = b["bbox"]
        if b["score"] < TOP_CUT or b["category"] not in ("heading", "running_head", "ornament", "text"):
            continue
        if y + h / 2 > limit + 0.01 * H or h > 0.035 * H or w > 0.8 * W:
            continue
        if any(postrules._iou(b["bbox"], k["bbox"]) > 0.3 or _inside(k["bbox"], b["bbox"]) for k in heads):
            continue
        heads.append({"category": "running_head", "bbox": [x, y, w, h], "source": "model"})
    return heads


def _inside(a, b):
    """share of box b inside box a"""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, b[2] * b[3]) > 0.6


def _dist(a, b):
    import difflib
    return (1 - difflib.SequenceMatcher(None, a, b).ratio()) * max(len(a), len(b))


def vote_head_text(pages: dict[str, list[dict]]):
    """Book-level vote: head strings within edit distance 2 of a more common
    one take its spelling (OCR slips in the book title)."""
    texts = Counter(h["text"].strip() for v in pages.values() for h in v
                    if h.get("text") and len(h["text"].strip()) > 3)
    for v in pages.values():
        for h in v:
            t = (h.get("text") or "").strip()
            if not t:
                continue
            best = max((c for c in texts if texts[c] > texts[t] and _dist(c, t) <= max(2, 0.3 * len(c))),
                       key=lambda c: texts[c], default=None)
            if best:
                h["text_read"], h["text"] = t, best


# -------------------------------------------------------------------- drop caps

def drop_caps(boxes, W, H, cut=0.85):
    texts = [b for b in boxes if b["category"] in ("text", "commentary", "footnote")]
    line_h = 0.012 * H
    keep = []
    for b in boxes:
        if b["category"] != "initial" or b["score"] < cut:
            continue
        x, y, w, h = b["bbox"]
        if x < 0.01 * W or x + w > 0.99 * W or y < 0.01 * H or y + h > 0.99 * H:
            continue
        if h < 2 * line_h:
            continue
        # top-right corner of a text block (Hebrew starts on the right)
        if not any(abs(t["bbox"][1] - y) < 2.5 * line_h and abs((t["bbox"][0] + t["bbox"][2]) - (x + w)) < 0.04 * W
                   and t["bbox"][2] > 2 * w for t in texts) and b["score"] < 0.9:
            continue
        keep.append(b)
    return keep


# ------------------------------------------------------------------------ page

def combine_page(lay, raw, image):
    """raw: detector boxes in image pixels. Returns the page's boxes."""
    W, H = image.size
    post = postrules.apply(raw, (W, H), None)
    out = [dict(b, source="model") for b in post
           if b["category"] not in ("running_head", "page_number", "initial")]
    # the detector's own heads (after post-rules) when it found any; the
    # rules engine's heads only fill pages where it found none
    mheads = [dict(b, source="model") for b in post if b["category"] == "running_head"]
    heads = mheads or running_heads(lay, raw, W, H)
    # boxes now taken as heads are not ornaments or headings
    out = [b for b in out if not any(_inside(h["bbox"], b["bbox"]) or postrules._iou(h["bbox"], b["bbox"]) > 0.5
                                     for h in heads if h["source"] == "model")]
    out += heads
    postrules.retitle(out, W, H)
    out += [dict(b, source="model") for b in drop_caps(raw, W, H)]
    return out, page_number(lay, post, image)


def rules_titles(lay, boxes, W, H):
    """Short title lines the rules engine set apart (column titles, small
    headings) where the detector drew nothing: the detector misses most
    small column titles, the rules engine has many of them."""
    out = []
    for sg in lay.get("segments", []):
        role = sg.get("role") or ""
        level = str(sg.get("stream", "")).split(":")[-1]
        if role not in ("coltitle", "heading", "title") and level != "t":
            continue
        x0, y0, x1, y1 = sg["bbox"]
        b = [x0, y0, x1 - x0, y1 - y0]
        if b[3] > 0.025 * H or b[2] > 0.15 * W or b[3] < 0.006 * H:
            continue
        if any(postrules._iou(b, k["bbox"]) > 0.05 or _inside(k["bbox"], b) for k in boxes + out):
            continue
        out.append({"category": "column_title" if role == "coltitle" or level == "t" else "heading",
                    "bbox": b, "source": "rules", "score": 0.5})
    return out


def _scale(boxes, s):
    return [dict(b, bbox=[v * s for v in b["bbox"]]) for b in boxes]


def main(argv=None):
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("sizes")
    ap.add_argument("rules_work")
    ap.add_argument("images")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    pred = json.loads(Path(a.pred).read_text(encoding="utf-8"))
    sizes = json.loads(Path(a.sizes).read_text(encoding="utf-8"))
    pages, pns = {}, {}
    for k in sorted(pred):
        im = next((Image.open(p) for p in (Path(a.images) / (k + e) for e in (".jpg", ".png", ".jpeg"))
                   if p.exists()), None)
        lp = Path(a.rules_work) / "layout" / (k + ".json")
        if im is None or not lp.exists():
            continue
        lay = json.loads(lp.read_text(encoding="utf-8"))
        raw = _scale(pred[k], im.size[0] / sizes[k][0])
        pages[k], pn = combine_page(lay, raw, im)
        if pn:
            pns[k] = pn
    vote_head_text(pages)
    num = {int(re.sub(r"\D", "", k) or 0): k for k in pns}
    seq = fit_sequence({i: pns[k] for i, k in num.items()})
    for i, k in num.items():
        pn = dict(pns[k], category="page_number")
        if i in seq:
            pn.update(seq[i])
        pages[k].append(pn)
    Path(a.out).write_text(json.dumps(pages, ensure_ascii=False, indent=0), encoding="utf-8")
    for k in sorted(pages):
        p = next((b for b in pages[k] if b["category"] == "page_number"), {})
        h = [b.get("text") or b["source"] for b in pages[k] if b["category"] == "running_head"]
        ini = sum(b["category"] == "initial" for b in pages[k])
        print(k, "pn", p.get("value"), p.get("text"), p.get("source"), "| heads", h, "| initials", ini)


if __name__ == "__main__":
    main()
