"""The rule engine's layout as region boxes, to score it with score.py
against the same truth as the learned detector.

python tools/layout_model/rules_regions.py TRUTH.json WORK_DIR [WORK_DIR ...] -o PRED.json

WORK_DIR: `sefer_ocr extract` work folders (layout/*.json), run on the
pages listed in TRUTH.json. Segments become text / commentary / footnote /
heading / running_head / page_number / column_title boxes (the union of
their lines' boxes, joined per stream like the truth's blocks); schema-2
elements become ornament / initial / frame / picture boxes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROLE = {"head": "running_head", "pageno": "page_number", "heading": "heading", "title": "heading",
        "footnote": "footnote", "coltitle": "column_title", "caption": "text", "index": "text"}
ELEMENT = {"ornament": "ornament", "band": "ornament", "initial": "initial", "frame": "frame",
           "box": "frame", "shade": "frame", "picture": "picture"}


def regions(lay: dict) -> list[tuple[str, list[float]]]:
    out = []
    streams = {}
    heads = []
    for s in lay.get("segments", []):
        if s.get("kind", "text") != "text" and not s.get("lines"):
            continue
        role = s.get("role") or ""
        st = str(s.get("stream", "0:0"))
        level = st.split(":")[-1]          # page:level, e.g. 0:0 main, 0:1r commentary, 0:n notes
        if role in ROLE:
            c = ROLE[role]
        elif level == "t":
            c = "column_title"
        elif level == "n":
            c = "footnote"
        elif level == "h":
            c = "running_head"
        else:
            c = "text" if level == "0" else "commentary"
        bb = s.get("bbox")
        if not bb:
            continue
        if c in ("text", "commentary", "footnote"):
            streams.setdefault((c, s.get("stream")), []).append(list(bb))
        elif c == "running_head":
            heads.append(list(bb))
        else:
            out.append((c, list(bb)))
    for (c, _), boxes in streams.items():
        boxes.sort(key=lambda b: b[1])
        blocks = []
        for b in boxes:
            for k in blocks:
                ov = min(k[2], b[2]) - max(k[0], b[0])
                lh = 40
                if ov > 0.3 * min(k[2] - k[0], b[2] - b[0]) and b[1] - k[3] < 2 * lh:
                    k[:] = [min(k[0], b[0]), min(k[1], b[1]), max(k[2], b[2]), max(k[3], b[3])]
                    break
            else:
                blocks.append(b)
        out += [(c, b) for b in blocks]
    # the running head: one box per row (as the truth has it)
    rows = []
    for b in sorted(heads, key=lambda b: b[1]):
        for r in rows:
            if abs((r[1] + r[3]) / 2 - (b[1] + b[3]) / 2) < max(10, 0.6 * (b[3] - b[1])):
                r[:] = [min(r[0], b[0]), min(r[1], b[1]), max(r[2], b[2]), max(r[3], b[3])]
                break
        else:
            rows.append(b)
    out += [("running_head", r) for r in rows]
    for e in lay.get("elements", []):
        c = ELEMENT.get(e.get("type"))
        if c and e.get("bbox"):
            out.append((c, list(e["bbox"])))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("truth")
    ap.add_argument("work", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    truth = json.load(open(a.truth, encoding="utf-8"))
    classes = [c["name"] for c in truth["categories"]]
    by_stem = {Path(im["file_name"]).stem: im for im in truth["images"]}
    preds = []
    seen = set()
    for w in a.work:
        for lp in sorted(Path(w).glob("layout/*.json")):
            lay = json.loads(lp.read_text(encoding="utf-8"))
            stem = Path(lay.get("image", lp.stem)).stem
            im = by_stem.get(stem)
            if im is None:
                continue
            seen.add(im["id"])
            lw, lh = lay.get("size") or (im["width"], im["height"])
            fx, fy = im["width"] / lw, im["height"] / lh
            for c, (x0, y0, x1, y1) in regions(lay):
                preds.append({"image_id": im["id"], "category_id": classes.index(c), "score": 1.0,
                              "bbox": [x0 * fx, y0 * fy, (x1 - x0) * fx, (y1 - y0) * fy]})
    sub = dict(truth, images=[i for i in truth["images"] if i["id"] in seen],
               annotations=[x for x in truth["annotations"] if x["image_id"] in seen])
    Path(a.out).write_text(json.dumps(preds), encoding="utf-8")
    Path(a.out).with_suffix(".truth.json").write_text(json.dumps(sub), encoding="utf-8")
    print(len(seen), "pages,", len(preds), "boxes ->", a.out, "(truth subset:", Path(a.out).with_suffix(".truth.json"), ")")


if __name__ == "__main__":
    main()
