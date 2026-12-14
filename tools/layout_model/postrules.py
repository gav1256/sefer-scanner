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

CUT = {"initial": 0.9, "picture": 0.5, "frame": 0.5}
DEFAULT_CUT = 0.4


def _iou(a, b):
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0, min(ay1, by1) - max(a[1], b[1]))
    i = iw * ih
    return i / max(1e-9, a[2] * a[3] + b[2] * b[3] - i)


def apply(boxes: list[dict], size) -> list[dict]:
    W, H = size
    bs = [dict(b) for b in boxes if b["score"] >= CUT.get(b["category"], DEFAULT_CUT)]
    bs.sort(key=lambda b: -b["score"])
    keep: list[dict] = []
    for b in bs:
        if any(k["category"] != b["category"] and _iou(k["bbox"], b["bbox"]) >= 0.7 for k in keep):
            continue
        keep.append(b)
    cats = {b["category"] for b in keep}
    if "running_head" not in cats:
        tops = [b for b in keep if b["category"] in ("heading", "text") and b["bbox"][1] < 0.12 * H
                and b["bbox"][3] <= 0.05 * H]
        if tops:
            t = min(tops, key=lambda b: b["bbox"][1])
            t["category"], t["rule"] = "running_head", "top heading"
    if "page_number" not in cats:
        small = [b for b in keep if b["category"] in ("heading", "text", "initial")
                 and b["bbox"][2] <= 0.12 * W and b["bbox"][3] <= 0.05 * H
                 and (b["bbox"][1] + b["bbox"][3] > 0.9 * H or b["bbox"][1] < 0.1 * H)]
        if small:
            s = max(small, key=lambda b: b["score"])
            s["category"], s["rule"] = "page_number", "small edge box"
    return keep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("sizes")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    pred = json.loads(Path(a.pred).read_text(encoding="utf-8"))
    sizes = json.loads(Path(a.sizes).read_text(encoding="utf-8"))
    out = {k: apply(v, sizes[k]) for k, v in pred.items() if k in sizes}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    print(len(out), "pages")


if __name__ == "__main__":
    main()
