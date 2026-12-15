"""Layout-only score: per-class region precision / recall / F1.

A predicted box matches a true box of the same class when IoU >= 0.5
(greedy, highest score first). Small classes (page number, initial,
column title) also accept a match when the smaller box lies 80% inside the
other, because a page number's box may be the digits or the cartouche.

python tools/layout_model/score.py TRUTH.json PRED.json [--min-score 0.3]

TRUTH.json: COCO (make_dataset.py). PRED.json: a list of
{"image_id", "category_id", "bbox": [x, y, w, h], "score"} (COCO results),
or {"file_name": [...]} keyed by file name.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

SMALL = {"page_number", "initial", "column_title"}


def iou(a, b):
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    if inter == 0:
        return 0.0, 0.0
    small = min(a[2] * a[3], b[2] * b[3])
    return inter / (a[2] * a[3] + b[2] * b[3] - inter), inter / max(1, small)


def score(truth: dict, preds: list[dict], min_score=0.3) -> dict:
    names = {c["id"]: c["name"] for c in truth["categories"]}
    gt = defaultdict(list)
    for a in truth["annotations"]:
        gt[(a["image_id"], a["category_id"])].append(a["bbox"])
    pr = defaultdict(list)
    for p in preds:
        if p.get("score", 1.0) >= min_score:
            pr[(p["image_id"], p["category_id"])].append(p)
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    for key in set(gt) | set(pr):
        name = names[key[1]]
        g = list(gt.get(key, []))
        used = [False] * len(g)
        for p in sorted(pr.get(key, []), key=lambda p: -p.get("score", 1.0)):
            best, bi = 0.0, -1
            for i, b in enumerate(g):
                if used[i]:
                    continue
                v, inside = iou(p["bbox"], b)
                if name in SMALL and inside >= 0.8:
                    v = max(v, 0.5)
                if v > best:
                    best, bi = v, i
            if best >= 0.5:
                used[bi] = True
                tp[name] += 1
            else:
                fp[name] += 1
        fn[name] += used.count(False)
    out = {}
    for n in sorted(set(tp) | set(fp) | set(fn)):
        p = tp[n] / max(1, tp[n] + fp[n])
        r = tp[n] / max(1, tp[n] + fn[n])
        out[n] = {"P": round(p, 3), "R": round(r, 3), "F1": round(2 * p * r / max(1e-9, p + r), 3),
                  "true": tp[n] + fn[n]}
    f1s = [v["F1"] for v in out.values()]
    out["_macro_F1"] = round(sum(f1s) / max(1, len(f1s)), 3)
    T, P, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
    out["_micro_F1"] = round(2 * T / max(1, 2 * T + P + N), 3)
    big = [v["F1"] for v in out.values() if isinstance(v, dict) and v["true"] >= 15]
    out["_macro15_F1"] = round(sum(big) / max(1, len(big)), 3)
    return out


def bootstrap(truth: dict, preds: list[dict], min_score=0.3, n=300, seed=0) -> dict:
    """95% interval of micro F1 and macro-over-big-classes F1, resampling
    pages with replacement (a test set of a few dozen pages is noisy)."""
    import random
    rng = random.Random(seed)
    ids = [im["id"] for im in truth["images"]]
    by_t = defaultdict(list)
    for a in truth["annotations"]:
        by_t[a["image_id"]].append(a)
    by_p = defaultdict(list)
    for p in preds:
        by_p[p["image_id"]].append(p)
    micro, macro = [], []
    for _ in range(n):
        pick = [rng.choice(ids) for _ in ids]
        T, P = [], []
        for j, i in enumerate(pick):
            T += [dict(a, image_id=j) for a in by_t[i]]
            P += [dict(p, image_id=j) for p in by_p[i]]
        r = score(dict(truth, annotations=T), P, min_score)
        micro.append(r["_micro_F1"])
        macro.append(r["_macro15_F1"])
    q = lambda v: (round(sorted(v)[int(0.025 * n)], 3), round(sorted(v)[int(0.975 * n) - 1], 3))  # noqa: E731
    return {"micro_F1_95": q(micro), "macro15_F1_95": q(macro)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("truth")
    ap.add_argument("pred")
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=0, help="page resamples for a 95%% interval")
    ap.add_argument("--merge-body", action="store_true",
                    help="count text, commentary and footnote as one class (layout without stream roles)")
    a = ap.parse_args(argv)
    truth = json.load(open(a.truth, encoding="utf-8"))
    preds = json.load(open(a.pred, encoding="utf-8"))
    if isinstance(preds, dict):
        ids = {im["file_name"]: im["id"] for im in truth["images"]}
        preds = [dict(p, image_id=ids[f]) for f, ps in preds.items() if f in ids for p in ps]
    if a.merge_body:
        names = {c["id"]: c["name"] for c in truth["categories"]}
        tid = next(i for i, n in names.items() if n == "text")
        body = {i for i, n in names.items() if n in ("text", "commentary", "footnote")}
        truth = dict(truth, annotations=[dict(x, category_id=tid if x["category_id"] in body else x["category_id"])
                                         for x in truth["annotations"]])
        preds = [dict(p, category_id=tid if p["category_id"] in body else p["category_id"]) for p in preds]
    res = score(truth, preds, a.min_score)
    print(json.dumps(res, indent=1) if a.json else
          "\n".join(f"{k:14s} F1 {v['F1']:.3f}  P {v['P']:.3f}  R {v['R']:.3f}  n={v['true']}"
                    for k, v in res.items() if not k.startswith("_")) + f"\nmacro F1 {res['_macro_F1']}"
          f"  micro F1 {res['_micro_F1']}  macro(n>=15) F1 {res['_macro15_F1']}")
    if a.bootstrap:
        print("95% interval:", bootstrap(truth, preds, a.min_score, a.bootstrap))


if __name__ == "__main__":
    main()
