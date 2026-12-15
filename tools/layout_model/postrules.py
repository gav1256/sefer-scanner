"""Simple rules on top of the layout detector's boxes (Fable, 2026-12-14:
fix what real pages show with rules before training again).

1. A score cut-off per region type (drop caps need 0.9: below that the
   model marks margin letters, specks and page edges).
2. Two boxes of different types over the same place (IoU >= 0.7): keep the
   one with the higher score.
3. No running head found: a heading (or short text line) in the top 12%
   of the page, not taller than 5% of it, becomes the running head.
4. No page number found: a small box in the top or bottom 10% of the page
   (heading, text, initial) no wider than 12% of the page becomes the page
   number.

python tools/layout_model/postrules.py PREDICTIONS.json SIZES.json -o OUT.json

PREDICTIONS.json: predict.py output ({page: [{category, score, bbox}]}).
SIZES.json: {page: [width, height]} (predict.py writes it as sizes.json).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# frame 0.35 for detector_v4 (set on non-test Pninei pages: a real shaded box at 0.375,
# a tinted heading band at 0.31); v3 was set at 0.5.
CUT = {"initial": 0.9, "picture": 0.5, "frame": 0.35}
DEFAULT_CUT = 0.4


def _iou(a, b):
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0, min(ay1, by1) - max(a[1], b[1]))
    i = iw * ih
    return i / max(1e-9, a[2] * a[3] + b[2] * b[3] - i)


def apply(boxes: list[dict], size, image=None) -> list[dict]:
    W, H = size
    bs = [dict(b) for b in boxes if b["score"] >= CUT.get(b["category"], DEFAULT_CUT)]
    # a heading and an ornament box over the same spot at the very top: the
    # head row of the page, so the heading reading goes first
    for b in bs:
        if b["category"] == "heading" and b["bbox"][1] < 0.05 * H:
            b["score"] += 1.0
    for b in bs:
        if b["category"] == "footnote" and b["bbox"][1] > 0.7 * H:
            b["score"] += 0.3      # notes sit at the foot; body labels there are the usual mistake
    bs.sort(key=lambda b: -b["score"])
    keep: list[dict] = []
    for b in bs:
        # a frame shares its box with what it frames, so it is never dropped for it
        if b["category"] not in ("frame",) and any(
                k["category"] != b["category"] and k["category"] != "frame"
                and _iou(k["bbox"], b["bbox"]) >= 0.7 for k in keep):
            continue
        # the same thing found twice (thin bands come out as a stack of boxes)
        if any(k["category"] == b["category"] and _iou(k["bbox"], b["bbox"]) >= 0.5 for k in keep):
            continue
        keep.append(b)
    cats = {b["category"] for b in keep}
    # running head: every short heading-like box at the very top (pieces of
    # one head row); if none is that high, the topmost one in the top 12%
    top = [b for b in keep if b["category"] in ("heading", "text") and b["bbox"][3] <= 0.04 * H
           and b["bbox"][1] < 0.05 * H]
    if not top and "running_head" not in cats:
        cand = [b for b in keep if b["category"] in ("heading", "text") and b["bbox"][1] < 0.08 * H
                and b["bbox"][3] <= 0.05 * H]
        top = [min(cand, key=lambda b: b["bbox"][1])] if cand else []
    if not top and "running_head" not in cats:
        # the head row read as an ornament: a short box at the very top that
        # is too narrow for a band across the page
        top = [b for b in keep if b["category"] == "ornament" and b["bbox"][1] < 0.04 * H
               and b["bbox"][3] <= 0.035 * H and b["bbox"][2] < 0.65 * W]
    for t in top:
        t["category"], t["rule"] = "running_head", "top heading"
    retitle(keep, W, H)
    if "page_number" not in cats:
        small = [b for b in keep if b["category"] in ("heading", "text", "initial")
                 and b["bbox"][2] <= 0.12 * W and b["bbox"][3] <= 0.05 * H
                 and (b["bbox"][1] + b["bbox"][3] > 0.9 * H or b["bbox"][1] < 0.1 * H)]
        if small:
            s = max(small, key=lambda b: b["score"])
            s["category"], s["rule"] = "page_number", "small edge box"
    if image is not None:
        pn = read_page_number(image, size, [k for k in keep if k["category"] in ("text", "commentary", "footnote")])
        if pn:
            # a confident printed number wins over the small-box guess
            keep = [k for k in keep if not (k.get("rule") == "small edge box"
                                            and _iou(k["bbox"], pn["bbox"]) < 0.1)]
            same = [k for k in keep if k["category"] == "page_number" and _iou(k["bbox"], pn["bbox"]) >= 0.1]
            if same:
                same[0]["text"] = pn["text"]
            else:
                keep.append(pn)
    return keep


TITLES = ("heading", "running_head", "column_title")


def retitle(keep, W, H):
    """Title lines are found well but often given the wrong title class, so
    the class comes from the place on the page (Fable review, round 3):
    above every body block at the top -> running head; sitting right above a
    narrow body column and no wider than it -> column title; else heading."""
    body = [b for b in keep if b["category"] in ("text", "commentary", "footnote")]
    if not body:
        return
    top_body = min(b["bbox"][1] for b in body)
    for t in keep:
        if t["category"] not in TITLES or t.get("rule") == "top heading":
            continue
        if t["category"] == "column_title" and t.get("score", 0) >= 0.5:   # the model is sure
            continue
        x, y, w, h = t["bbox"]
        cx = x + w / 2
        if y + h <= top_body + 0.3 * h and y < 0.1 * H and h <= 0.04 * H:
            new = "running_head"
        else:
            below = [b for b in body if b["bbox"][0] - 0.02 * W <= cx <= b["bbox"][0] + b["bbox"][2] + 0.02 * W
                     and -0.5 * h <= b["bbox"][1] - (y + h) <= 2.5 * h]
            col = [b for b in below if b["bbox"][2] < 0.6 * W and w <= b["bbox"][2] * 1.05]
            # column titles are set small; a bold heading over a column stays a heading
            if col and w < 0.6 * col[0]["bbox"][2] and (h <= 0.0185 * H or t["category"] == "column_title"):
                new = "column_title"
            elif below:
                new = "heading"
            else:
                new = t["category"] if t["category"] != "running_head" else "heading"
        if new != t["category"]:
            t["category"], t["rule"] = new, "title by position"


def _ocr_digits(crop):
    """tesseract sparse-text digits on a crop: (text, conf, [x, y, w, h])."""
    import re
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "c.png"
        crop.save(f)
        try:
            out = subprocess.run(["tesseract", str(f), "-", "--psm", "11", "-c",
                                  "tessedit_char_whitelist=0123456789", "tsv"],
                                 capture_output=True, text=True, timeout=120).stdout
        except subprocess.TimeoutExpired:
            return
    for line in out.splitlines()[1:]:
        f = line.split("\t")
        if len(f) >= 12 and re.fullmatch(r"\d{1,4}", f[11].strip()):
            yield f[11].strip(), float(f[10]), [int(v) for v in f[6:10]]


def read_page_number(image, size=None, text_boxes=(), min_conf=80.0):
    """Find a printed digit page number at the foot or head of the page (in a
    cartouche of an ornament band, a corner or the middle), from the
    full-resolution page image. A number standing in a row with other ink
    (inside a text box: a contents-page entry, a reference) is not a page number. Returns a
    page_number box in `size` coordinates, or None. Hebrew-letter page numbers
    are not read here."""
    from PIL import ImageOps
    W, H = image.size
    g = image.convert("L")
    sx, sy = (size[0] / W, size[1] / H) if size else (1.0, 1.0)
    cands = []
    for y0, y1 in ((int(H * 0.88), H), (0, int(H * 0.1))):
        for x0, x1 in ((0.3, 0.7), (0.0, 0.25), (0.75, 1.0), (0.0, 1.0)):
            c = ImageOps.autocontrast(g.crop((int(W * x0), y0, int(W * x1), y1)))
            for s in (1.0, 0.5):
                cc = c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))))
                for t, cf, (bx, by, bw, bh) in _ocr_digits(cc):
                    if cf < min_conf or not 0.006 * H <= bh / s <= 0.05 * H:
                        continue
                    box = [int(W * x0 + bx / s), int(y0 + by / s), int(bw / s), int(bh / s)]
                    x, y, w, h = box
                    cy = (y + h / 2) * sy
                    if any(t["bbox"][1] <= cy <= t["bbox"][1] + t["bbox"][3]
                           and t["bbox"][2] > 3 * w * sx for t in text_boxes):
                        continue               # part of a text line
                    cands.append((cf, t, box))
    if not cands:
        return None
    cf, t, (x, y, w, h) = max(cands)
    return {"category": "page_number", "score": round(cf / 100, 3), "text": t,
            "bbox": [round(x * sx), round(y * sy), round(w * sx), round(h * sy)], "rule": "printed digits"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("sizes")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--images", help="folder of the page images (name.jpg/png): enables digits-in-band page numbers")
    a = ap.parse_args(argv)
    pred = json.loads(Path(a.pred).read_text(encoding="utf-8"))
    sizes = json.loads(Path(a.sizes).read_text(encoding="utf-8"))
    from PIL import Image

    def img(k):
        if not a.images:
            return None
        for ext in (".jpg", ".png", ".jpeg"):
            p = Path(a.images) / (k + ext)
            if p.exists():
                im = Image.open(p)
                return im
        return None
    out = {k: apply(v, sizes[k], img(k)) for k, v in pred.items() if k in sizes}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    print(len(out), "pages")


if __name__ == "__main__":
    main()
