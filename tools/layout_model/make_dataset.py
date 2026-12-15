"""Training pages for the learned layout detector (COCO boxes).

Runs the layout-corpus generators (tools/layout_corpus/synth.py and
synth_formats.py: Sefaria / Ben Yehuda text set as prose, two columns,
Talmud, Chumash with Rashi, Mikraot Gedolot, Mishnah/Rambam/Shulchan Aruch
surrounds, siddur, Tanakh, poetry, modern prose) once per seed, and before
each page is degraded adds the furniture real books carry: lace and floral
ornament bands, fleurons, frames and shaded bars round headings, page-number
cartouches, decorated drop caps (tools/initials/synth_initials.py), boxed
cards, and photos (some with letters printed inside them). Boxes of text
regions are built from the generators' line ground truth.

python tools/layout_model/make_dataset.py OUT_DIR --seeds 1-20 [--val-seeds 90-91] [--fonts DIR ...]

OUT_DIR/images/<seed>_<book>_<page>.jpg, OUT_DIR/train.json, OUT_DIR/val.json
(COCO; val pages come from other seeds), OUT_DIR/classes.json.
No book text is kept: Sefaria texts are cached outside the repository.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layout_corpus"))
sys.path.insert(0, str(HERE.parent / "initials"))
import synth  # noqa: E402
import synth_initials as SI  # noqa: E402

CLASSES = ["text", "commentary", "footnote", "heading", "running_head", "page_number", "column_title",
           "ornament", "initial", "frame", "picture"]
MAIN_STREAMS = {"main", "gemara", "mishnah", "rambam", "sa", "verses"}

_fonts: list[str] = []


# ------------------------------------------------------------ decorations
def _blank(im, box):
    x0, y0, x1, y1 = [int(v) for v in box]
    if x0 < 0 or y0 < 0 or x1 > im.width or y1 > im.height or x1 <= x0 or y1 <= y0:
        return False
    return np.asarray(im.crop((x0, y0, x1, y1))).min() > 200


def _occupied(lines, box, pad=4):
    x0, y0, x1, y1 = box
    for l in lines:
        a = l["bbox"]
        if a[0] < x1 + pad and a[2] > x0 - pad and a[1] < y1 + pad and a[3] > y0 - pad:
            return True
    return False


def band(rng, w, h):
    """A horizontal ornament band: a repeated lace / floral / rope motif,
    sometimes printed light grey and soft (halftone lace in modern books)."""
    im = _band(rng, w, h)
    if rng.random() < 0.4:
        a = np.asarray(im.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.6))), np.float32)
        tone = rng.uniform(0.25, 0.6)
        im = Image.fromarray((255 - (255 - a) * tone).astype(np.uint8))
    return im


def _band(rng, w, h):
    kind = rng.choice(["lace", "floral", "rope", "dots", "zigzag"])
    im = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(im)
    if kind == "floral":
        a = SI.floral(rng, w, h, rng.uniform(0.8, 1.6), scale=0.6)
        im = Image.fromarray(a)
    else:
        step = rng.randint(int(h * 0.8), int(h * 1.6))
        lw = rng.randint(1, 3)
        for x in range(0, w + step, step):
            if kind == "lace":
                d.arc([x - step / 2, 2, x + step / 2, h - 2], 0, 180, fill=0, width=lw)
                d.arc([x, 2, x + step, h - 2], 180, 360, fill=0, width=lw)
                r = h / 8
                d.ellipse([x - r, h / 2 - r, x + r, h / 2 + r], outline=0, width=1)
            elif kind == "rope":
                d.line([(x, h - 2), (x + step, 2)], fill=0, width=lw + 1)
                d.line([(x + step / 3, h - 2), (x + step + step / 3, 2)], fill=0, width=1)
            elif kind == "dots":
                r = h / 4
                d.ellipse([x - r, h / 2 - r, x + r, h / 2 + r], fill=0)
                d.ellipse([x + step / 2 - r / 2, h / 2 - r / 2, x + step / 2 + r / 2, h / 2 + r / 2], fill=0)
            else:
                d.line([(x, h - 3), (x + step / 2, 3), (x + step, h - 3)], fill=0, width=lw)
        if rng.random() < 0.6:
            d.line([(0, 0), (w, 0)], fill=0, width=1)
            d.line([(0, h - 1), (w, h - 1)], fill=0, width=1)
    return im


def fleuron(rng, w, h):
    """A centred divider ornament: a flower or knot with tendrils."""
    a = np.full((h, w), 255, np.uint8)
    m = SI.fleuron(rng)
    fl = Image.fromarray((~m).astype(np.uint8) * 255).resize((h, h))
    a[:, (w - h) // 2:(w - h) // 2 + h] = np.minimum(a[:, (w - h) // 2:(w - h) // 2 + h], np.asarray(fl))
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    for side in (-1, 1):
        cx = w / 2 + side * h * 0.6
        pts = [(cx + side * t * (w / 2 - h * 0.7), h / 2 + math.sin(t * 6) * h * 0.25) for t in np.linspace(0, 1, 20)]
        d.line(pts, fill=0, width=rng.randint(1, 3))
    return im


def photo(rng, w, h, with_text):
    """A photo-like grey patch: smooth shapes, gradients, texture; sometimes
    with letters on it (a sign, a banner) that must not be read as text."""
    g = np.random.default_rng(rng.randint(0, 1 << 30))
    small = g.normal(128, 50, (max(2, h // 40), max(2, w // 40)))
    a = np.asarray(Image.fromarray(np.clip(small, 0, 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), np.float32)
    a += g.normal(0, 12, (h, w))
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(rng.randint(2, 8)):
        x, y, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(10, min(w, h) / 3)
        d.ellipse([x - r, y - r, x + r, y + r * rng.uniform(0.5, 1.5)], fill=rng.randint(20, 235))
    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(1, 4)))
    if with_text:
        f = synth.font(rng.choice(["frank_b", "david_b"]), rng.randint(24, 60))
        d = ImageDraw.Draw(im)
        txt = " ".join(rng.choice(SI.SNIPPET_WORDS) for _ in range(rng.randint(1, 3)))
        d.text((rng.uniform(w * 0.4, w * 0.9), rng.uniform(h * 0.2, h * 0.8)), txt, font=f,
               fill=rng.choice([0, 255]), anchor="rm", direction="rtl")
    if rng.random() < 0.7:
        ImageDraw.Draw(im).rectangle([0, 0, w - 1, h - 1], outline=0, width=rng.randint(1, 3))
    return im


def initial(rng, size):
    for _ in range(10):
        cls = rng.randrange(22)
        a = SI.render(rng, cls, _fonts)
        if a is not None:
            im = Image.fromarray(a)
            w = int(size * rng.uniform(0.75, 1.0))
            return im.resize((w, size), Image.BILINEAR), SI.CLASSES[cls]
    return None, None


def decorate(page):
    """Add furniture to a clean synth.Page before it is degraded. Elements
    go into page.lines with role 'element' (save() rotates their boxes like
    the text's); make_coco splits them out."""
    rng = page.rng
    im, lines = page.im, page.lines
    W, H = im.size
    text = [l for l in lines if l["role"] != "element"]
    if not text:
        return
    tx0 = min(l["bbox"][0] for l in text)
    tx1 = max(l["bbox"][2] for l in text)
    ty0 = min(l["bbox"][1] for l in text)
    ty1 = max(l["bbox"][3] for l in text)
    els = []

    def put(kind, box, patch=None, mode="min", **extra):
        x0, y0 = int(box[0]), int(box[1])
        if patch is not None:
            region = im.crop((x0, y0, x0 + patch.width, y0 + patch.height))
            if mode == "min":
                merged = Image.fromarray(np.minimum(np.asarray(region), np.asarray(patch)))
            else:
                merged = patch
            im.paste(merged, (x0, y0))
        els.append({"text": "", "bbox": [int(v) for v in box], "stream": "element", "para": kind,
                    "role": "element", "element": kind, **extra})

    # 1. ornament band over the running head and/or at the foot
    if rng.random() < 0.45:
        h = rng.randint(18, 40)
        heads = [l for l in text if l["role"] in ("head", "pageno")]
        hy = min((l["bbox"][1] for l in heads), default=ty0)
        top = hy - h - rng.randint(8, 25)
        if heads and rng.random() < 0.5:
            top = -1    # band under the head row (head above the band, as in many modern books)
        if top > 15:
            box = (tx0, top, tx1, top + h)
            put("ornament", box, band(rng, tx1 - tx0, h))
        elif heads:
            hb = max(l["bbox"][3] for l in heads)
            box = (tx0, hb + 6, tx1, hb + 6 + h)
            if not _occupied(text, box) and box[3] < H:
                put("ornament", box, band(rng, tx1 - tx0, h))
    if rng.random() < 0.35:
        h = rng.randint(18, 40)
        y = ty1 + rng.randint(15, 40)
        if y + h < H - 10:
            put("ornament", (tx0, y, tx1, y + h), band(rng, tx1 - tx0, h))
    # 2. headings: frame, shaded bar, or a fleuron above
    for l in text:
        if l["role"] != "heading":
            continue
        x0, y0, x1, y1 = l["bbox"]
        r = rng.random()
        if r < 0.3:
            pad = rng.randint(8, 20)
            box = (x0 - pad * 2, y0 - pad, x1 + pad * 2, y1 + pad)
            if not _occupied([t for t in text if t is not l], box, 2) and box[0] > 0 and box[2] < W:
                d = ImageDraw.Draw(im)
                d.rectangle(box, outline=0, width=rng.randint(1, 4))
                if rng.random() < 0.4:
                    d.rectangle((box[0] + 5, box[1] + 5, box[2] - 5, box[3] - 5), outline=0, width=1)
                put("frame", box)
                l["framed"] = True
        elif r < 0.5:
            pad = rng.randint(6, 14)
            box = (tx0, y0 - pad, tx1, y1 + pad)
            if not _occupied([t for t in text if t is not l], box, 2):
                sub = np.asarray(im.crop(box)).astype(np.int16)
                shade = rng.randint(150, 215)
                im.paste(Image.fromarray(np.minimum(sub, shade).astype(np.uint8)), (box[0], box[1]))
                if rng.random() < 0.5:
                    ImageDraw.Draw(im).rectangle(box, outline=0, width=rng.randint(1, 3))
                put("frame", box, shaded=True)
        elif r < 0.75:
            fh = rng.randint(24, 44)
            fw = rng.randint(3, 7) * fh
            cx = (tx0 + tx1) / 2
            box = (int(cx - fw / 2), y0 - fh - rng.randint(10, 25), int(cx + fw / 2), 0)
            box = (box[0], box[1], box[2], box[1] + fh)
            if box[1] > 0 and not _occupied(text, box) and _blank(im, box):
                put("ornament", box, fleuron(rng, fw, fh))
    # 2b. short headings flanked by small fleurons (the heading box takes them in)
    for l in text:
        if l["role"] != "heading" or l.get("framed") or rng.random() > 0.3:
            continue
        x0, y0, x1, y1 = l["bbox"]
        hh = y1 - y0
        if x1 - x0 > 6 * hh:
            continue
        fw = int(hh * rng.uniform(1.2, 2.2))
        boxes = [(x0 - fw - 6, y0, x0 - 6, y1), (x1 + 6, y0, x1 + fw + 6, y1)]
        if all(not _occupied([t for t in text if t is not l], b, 1) and _blank(im, b) for b in boxes):
            for b in boxes:
                put("_flank", b, fleuron(rng, fw, hh))
            els.pop()
            els.pop()
            l["bbox"] = [boxes[0][0], y0, boxes[1][2], y1]
    # 3a. page number in a cartouche inside a foot band across the page
    by1 = max((t["bbox"][3] for t in text if t["role"] not in ("pageno", "head")), default=ty1)
    # many books print the number at the foot: move it there (centre or outer corner)
    for l in text:
        if l["role"] == "pageno" and l["bbox"][1] < ty0 + 5 and rng.random() < 0.45:
            x0, y0, x1, y1 = l["bbox"]
            patch = im.crop((x0, y0, x1, y1))
            nx = int((tx0 + tx1) / 2 - (x1 - x0) / 2) if rng.random() < 0.7 else rng.choice([tx0, tx1 - (x1 - x0)])
            ny = by1 + rng.randint(25, 60)
            if ny + (y1 - y0) < H - 15 and _blank(im, (nx, ny, nx + x1 - x0, ny + y1 - y0)):
                ImageDraw.Draw(im).rectangle((x0, y0, x1, y1), fill=255)
                im.paste(patch, (nx, ny))
                l["bbox"] = [nx, ny, nx + x1 - x0, ny + y1 - y0]
    for l in text:
        if l["role"] == "pageno" and l["bbox"][1] > by1 and rng.random() < 0.5:
            x0, y0, x1, y1 = l["bbox"]
            h = max(y1 - y0 + 12, rng.randint(20, 34))
            cy = (y0 + y1) / 2
            bx = (tx0, int(cy - h / 2), tx1, int(cy + h / 2))
            if bx[3] >= H - 2 or _occupied([t for t in text if t is not l], bx, 0):
                continue
            patch = band(rng, tx1 - tx0, h)
            pad = rng.randint(10, 20)
            ov = (x0 - pad * 2 - tx0, 0, x1 + pad * 2 - tx0, h - 1)
            d = ImageDraw.Draw(patch)
            d.ellipse(ov, fill=255, outline=0, width=rng.randint(1, 3))
            put("ornament", bx, patch)
            l["cartouche"] = [int(ov[0] + tx0), bx[1], int(ov[2] + tx0), bx[3]]
            l["in_band"] = True
    # 3. page number in a cartouche
    for l in text:
        if l["role"] == "pageno" and not l.get("in_band") and rng.random() < 0.4:
            x0, y0, x1, y1 = l["bbox"]
            pad = rng.randint(8, 18)
            box = (x0 - pad * 2, y0 - pad, x1 + pad * 2, y1 + pad)
            if not _occupied([t for t in text if t is not l], box, 0):
                d = ImageDraw.Draw(im)
                if rng.random() < 0.5:
                    d.ellipse(box, outline=0, width=rng.randint(1, 3))
                else:
                    d.rounded_rectangle(box, radius=pad, outline=0, width=rng.randint(1, 3))
                l["cartouche"] = [int(v) for v in box]
    # 4. drop caps in the margin beside a paragraph's first main-text line
    firsts = {}
    for l in text:
        if l["role"] == "body" and l["stream"] in MAIN_STREAMS and l["para"] not in firsts:
            firsts[l["para"]] = l
    cand = list(firsts.values())
    rng.shuffle(cand)
    for l in cand[:rng.choice([0, 0, 1, 1, 2])]:
        lh = l["bbox"][3] - l["bbox"][1]
        size = int(lh * rng.uniform(2.0, 3.2))
        patch, letter = initial(rng, size)
        if patch is None:
            continue
        x1 = l["bbox"][2] + rng.randint(8, 20)
        box = (x1, l["bbox"][1], x1 + patch.width, l["bbox"][1] + patch.height)
        if box[2] < W - 5 and box[3] < H - 5 and not _occupied(text, box) and _blank(im, box):
            put("initial", box, patch, mode="paste", letter=letter)
    # 5. a photo in empty space (foot of the page), maybe a boxed card
    if rng.random() < 0.25:
        ph = rng.randint(150, 400)
        pw = int(ph * rng.uniform(0.8, 1.8))
        y = ty1 + rng.randint(30, 60)
        x = rng.randint(tx0, max(tx0, tx1 - pw))
        box = (x, y, x + pw, y + ph)
        if box[3] < H - 10 and box[2] < W - 10:
            put("picture", box, photo(rng, pw, ph, rng.random() < 0.4), mode="paste")
    # 6. a woodcut border round the whole text block (title and opening pages)
    if rng.random() < 0.06:
        bw = rng.randint(30, 70)
        box = (tx0 - bw - 10, ty0 - bw - 10, tx1 + bw + 10, ty1 + bw + 10)
        if box[0] > 0 and box[1] > 0 and box[2] < W and box[3] < H:
            for side in ("t", "b", "l", "r"):
                if side in "tb":
                    pb = band(rng, box[2] - box[0], bw)
                    y = box[1] if side == "t" else box[3] - bw
                    put("_border", (box[0], y, box[2], y + bw), pb)
                else:
                    pb = band(rng, box[3] - box[1] - 2 * bw, bw).rotate(90, expand=True)
                    x = box[0] if side == "l" else box[2] - bw
                    put("_border", (x, box[1] + bw, x + bw, box[3] - bw), pb)
            del els[-4:]
            put("frame", box, woodcut=True)
    # 7. a catchword under the last line (a lone word that is not a page number)
    body = [t for t in text if t["role"] == "body"]
    if body and rng.random() < 0.25:
        last = max(body, key=lambda t: t["bbox"][3])
        lh = last["bbox"][3] - last["bbox"][1]
        ww = int(lh * rng.uniform(2, 4))
        src = last["bbox"]
        if src[2] - src[0] > ww + 4:
            sx = rng.randint(src[0], src[2] - ww)
            patch = im.crop((sx, src[1], sx + ww, src[3]))
            x = tx0 + rng.randint(0, 20)
            y = src[3] + int(lh * 0.6)
            if y + lh < H - 5 and _blank(im, (x, y, x + ww, y + lh)):
                im.paste(patch, (x, y))
    lines.extend([e for e in els if not e["element"].startswith("_")])
    # 8. scan wear: neighbour-page sliver or dark binding at a side edge,
    # a finger, foxing blotches, broken letters, bleed-through
    a = np.asarray(im).astype(np.int16)
    g = np.random.default_rng(rng.randint(0, 1 << 30))
    if rng.random() < 0.2:
        w = rng.randint(8, 60)
        ramp = np.linspace(rng.randint(20, 120), 255, w)[None, :]
        if rng.random() < 0.5:
            a[:, :w] = np.minimum(a[:, :w], ramp)
        else:
            a[:, W - w:] = np.minimum(a[:, W - w:], ramp[:, ::-1])
    if rng.random() < 0.08:
        r = rng.randint(60, 140)
        cx, cy = rng.choice([0, W]), rng.randint(int(H * 0.6), H)
        yy, xx = np.ogrid[:H, :W]
        m = ((xx - cx) / (r * 0.7)) ** 2 + ((yy - cy) / r) ** 2 < 1
        a[m] = rng.randint(90, 170)
    if rng.random() < 0.25:
        for _ in range(rng.randint(2, 12)):
            r = rng.uniform(5, 40)
            cx, cy = rng.uniform(0, W), rng.uniform(0, H)
            x0, x1, y0, y1 = int(max(0, cx - r)), int(min(W, cx + r)), int(max(0, cy - r)), int(min(H, cy + r))
            if x1 > x0 and y1 > y0:
                a[y0:y1, x0:x1] = np.minimum(a[y0:y1, x0:x1], rng.randint(150, 225))
    if rng.random() < 0.2:
        a = np.maximum(a, (g.random(a.shape) < rng.uniform(0.05, 0.25)) * 255)
    if rng.random() < 0.15:
        a = np.minimum(a, 255 - (255 - a[:, ::-1]) * rng.uniform(0.1, 0.25))
    page.im = im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _install():
    orig = synth.Page.save

    def save(self, out):
        try:
            decorate(self)
        except Exception as e:  # noqa: BLE001 - a failed decoration must not lose the page
            print("decorate failed", out, e, flush=True)
        return orig(self, out)

    synth.Page.save = save


# ------------------------------------------------------------ regions
def _cls(l):
    r, s = l["role"], l["stream"]
    if r == "element":
        return l["element"]
    if r == "head":
        return "running_head"
    if r == "pageno":
        return "page_number"
    if r == "coltitle":
        return "column_title"
    if r == "heading":
        return "heading"
    if s == "notes" or r == "footnote":
        return "footnote"
    return "text" if s in MAIN_STREAMS else "commentary"


def regions(gt):
    """Boxes per class: text lines of a class are joined into blocks
    (overlapping in x, gap under 1.6 line heights); each heading, page
    number and element is its own box; the running head is one box per
    row without its page number."""
    out = []
    groups: dict = {}
    for l in gt["lines"]:
        c = _cls(l)
        if c in ("ornament", "initial", "frame", "picture"):
            out.append((c, l["bbox"]))
        elif c == "page_number":
            out.append((c, l.get("cartouche") or l["bbox"]))
        else:
            key = (c, l["stream"]) if c in ("commentary",) else (c,)
            groups.setdefault(key, []).append(l["bbox"])
    for key, boxes in groups.items():
        c = key[0]
        boxes = sorted(boxes, key=lambda b: b[1])
        blocks: list[list[int]] = []
        for b in boxes:
            lh = b[3] - b[1]
            for k in blocks:
                ov = min(k[2], b[2]) - max(k[0], b[0])
                gap = b[1] - k[3]
                if c == "running_head":
                    same = abs((k[1] + k[3]) / 2 - (b[1] + b[3]) / 2) < lh
                    near = max(k[0], b[0]) - min(k[2], b[2]) < 2.5 * lh
                    if same and near:
                        k[:] = [min(k[0], b[0]), min(k[1], b[1]), max(k[2], b[2]), max(k[3], b[3])]
                        break
                    continue
                if ov > 0.3 * min(k[2] - k[0], b[2] - b[0]) and -lh < gap < 1.6 * lh:
                    k[:] = [min(k[0], b[0]), min(k[1], b[1]), max(k[2], b[2]), max(k[3], b[3])]
                    break
            else:
                blocks.append(list(b))
        out += [(c, b) for b in blocks]
    return out


def make_coco(pages, img_dir, out_json):
    coco = {"images": [], "annotations": [], "categories": [{"id": i, "name": c} for i, c in enumerate(CLASSES)]}
    aid = 0
    for i, (img, gt) in enumerate(pages):
        W, H = gt["size"]
        coco["images"].append({"id": i, "file_name": img, "width": W, "height": H, "family": gt.get("family", "")})
        for c, (x0, y0, x1, y1) in regions(gt):
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            coco["annotations"].append({"id": aid, "image_id": i, "category_id": CLASSES.index(c),
                                        "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0),
                                        "iscrowd": 0})
            aid += 1
    Path(out_json).write_text(json.dumps(coco), encoding="utf-8")
    return coco


def _shrink(src, dst, gt, max_side):
    """Store the page grey and at most max_side px; scale every box."""
    im = Image.open(src).convert("L")
    f = min(1.0, max_side / max(im.size))
    if f < 1.0:
        im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
    im.save(dst, quality=85)
    for l in gt["lines"]:
        l["bbox"] = [round(v * f) for v in l["bbox"]]
        if "cartouche" in l:
            l["cartouche"] = [round(v * f) for v in l["cartouche"]]
    gt["size"] = [im.width, im.height]
    src.unlink()


def _seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds", default="1-20")
    ap.add_argument("--val-seeds", default="90-91")
    ap.add_argument("--fonts", nargs="*", default=None)
    ap.add_argument("--families", default="base,formats")
    ap.add_argument("--max-side", type=int, default=1280, help="pages are stored grey at most this size (0: as made)")
    a = ap.parse_args(argv)
    global _fonts
    dirs = a.fonts or ["/usr/share/fonts/truetype/culmus", "/usr/share/fonts/truetype/noto"]
    _fonts = SI.find_fonts(dirs)
    _install()
    import synth_formats
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp"
    split = {"train": _seeds(a.seeds), "val": _seeds(a.val_seeds)}
    for name, seeds in split.items():
        pages = []
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            if tmp.exists():
                shutil.rmtree(tmp)
            if "base" in a.families:
                synth.main(tmp / "base", seed=seed)
            if "formats" in a.families:
                synth_formats.main(tmp / "formats", seed=seed + 1000)
            for gtp in sorted(tmp.glob("*/*/*.gt.json")):
                gt = json.loads(gtp.read_text(encoding="utf-8"))
                img = f"{seed}_{gtp.parent.name}_{gtp.stem.split('.')[0]}.jpg"
                src = gtp.with_name(gtp.name.replace(".gt.json", ".jpg"))
                if a.max_side:
                    _shrink(src, out / "images" / img, gt, a.max_side)
                else:
                    shutil.move(str(src), out / "images" / img)
                (out / "images" / img).with_suffix(".gt.json").write_text(json.dumps(gt, ensure_ascii=False),
                                                                          encoding="utf-8")
                pages.append((img, gt))
            print(name, "seed", seed, "pages", len(pages), flush=True)
        coco = make_coco(pages, out / "images", out / f"{name}.json")
        print(name, len(coco["images"]), "images", len(coco["annotations"]), "boxes", flush=True)
    if tmp.exists():
        shutil.rmtree(tmp)
    (out / "classes.json").write_text(json.dumps(CLASSES), encoding="utf-8")


if __name__ == "__main__":
    main()
