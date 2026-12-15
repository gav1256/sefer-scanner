"""Train the word-doubt rule (sefer_ocr/doubt.py) on words whose truth is
known, and say how it does against the hand limits it replaces.

    python tools/train_doubt.py --dicta WORK --vilna WORK --synth WORK SYNTH [--synth WORK2 SYNTH2] [--write]

The work folders are those of tools/eval_word_flags.py. One logistic rule
per reader ("line": lines a line reader read; "page": the page reader),
L2-regularised, fitted by Newton steps in numpy. Every number printed is
held out by page: each page is scored by a rule fitted without it (5
folds). Compared: the hand limits of rounds 5 and 6 (confidence under 20 /
30, word-list and abbreviation limits), all flags and the 12 a page a
person is shown. --write stores rules fitted on everything in
sefer_ocr/data/doubt.json (no page image, no text: coefficients only).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_word_flags as F  # noqa: E402
from sefer_ocr import doubt, lexicon  # noqa: E402

PER_PAGE = 12
_QUOTES = re.compile("[\"'׳״“”]")
_HEBW = "אבגדהוזחטיכלמנסעפצקרשתךםןףץ"


def hand_rule(ln: dict, w: dict, lex: dict, unknown: float) -> bool:
    """rescan.unclear_words as it was before the trained rule (rounds 5 and 6)."""
    c, t = w["conf"], w["text"]
    if c is None or w["x0"] is None or sum(ch.isalpha() for ch in t) < 2:
        return False
    own = bool(ln.get("ocr"))
    if c < (30 if own else 20):
        return True
    if _QUOTES.search(t):
        return own and c < 70
    if c < unknown + (10 if own else 0):
        hw = [x.strip("()[],.;:\"'׳״!?-–—") for x in re.sub("[֑-ׇ]", "", t).split()]
        hw = [x for x in hw if len(x) >= 2 and all(ch in _HEBW for ch in x)]
        return bool(hw) and any(lex.get(x, 0) < lexicon.MIN_COUNT for x in hw)
    return False


def gather(kind: str, work: Path, synth: Path | None, lex: dict, tag: str) -> list[dict]:
    rows = []
    data = list(F.labelled(kind, work, synth))
    level, unknown = {}, {}
    wc = [w[3] for lay in {id(d[0]): d[0] for d in data}.values() for sg in lay["segments"] if sg.get("kind") != "keep"
          for l in sg.get("lines", []) for w in l.get("words", []) if w[3] is not None]
    book_limit = min(80.0, float(np.median(wc)) - 12) if len(wc) >= 50 else 80.0
    for lay, sg, li, ln, ws, wrong in data:
        if id(lay) not in level:
            level[id(lay)] = doubt.page_level(lay["segments"])
        X = doubt.features(ws, lex, True, level[id(lay)])
        for i, b in wrong.items():
            w = ws[i]
            if w["conf"] is None or w["x0"] is None or sum(ch.isalpha() for ch in w["text"]) < 2:
                continue
            rows.append({"x": X[i], "y": int(b), "page": f"{tag}:{lay.get('_key') or lay.get('image')}", "reader": doubt.reader(ln), "set": tag,
                         "conf": w["conf"], "hand": hand_rule(ln, w, lex, book_limit), "text": w["text"]})
    return rows


def fit(X: np.ndarray, y: np.ndarray, sw: np.ndarray, l2: float = 1.0) -> np.ndarray:
    w = np.zeros(X.shape[1])
    R = l2 * np.eye(X.shape[1])
    R[0, 0] = 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (sw * (p - y)) + R @ w
        H = (X * (sw * p * (1 - p))[:, None]).T @ X + R + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def held_out(rows: list[dict], folds: int = 5, l2: float = 1.0) -> np.ndarray:
    pages = sorted({r["page"] for r in rows})
    rng = np.random.default_rng(0)
    rng.shuffle(pages)
    fold = {p: k % folds for k, p in enumerate(pages)}
    X = np.array([r["x"] for r in rows])
    y = np.array([r["y"] for r in rows], float)
    f = np.array([fold[r["page"]] for r in rows])
    sw = weights(rows)
    p = np.zeros(len(rows))
    for k in range(folds):
        w = fit(X[f != k], y[f != k], sw[f != k], l2)
        p[f == k] = 1 / (1 + np.exp(-np.clip(X[f == k] @ w, -30, 30)))
    return p


def weights(rows: list[dict]) -> np.ndarray:
    """The sets count more nearly the same in the fit than their sizes would have it
    (a word of a small set weighs at most three times one of a large set)."""
    n = {}
    for r in rows:
        n[r["set"]] = n.get(r["set"], 0) + 1
    m = float(np.mean(list(n.values())))
    return np.array([min(3.0, max(1 / 3, m / n[r["set"]])) for r in rows])


def report(name: str, rows: list[dict], score: list[float], flag: list[bool]) -> dict:
    wrong = sum(r["y"] for r in rows)
    fl = [k for k in range(len(rows)) if flag[k]]
    top = []
    for pg in {rows[k]["page"] for k in fl}:
        top += sorted((k for k in fl if rows[k]["page"] == pg), key=lambda k: -score[k])[:PER_PAGE]
    hit, thit = sum(rows[k]["y"] for k in fl), sum(rows[k]["y"] for k in top)
    out = {"rule": name, "flags": len(fl), "right": hit, "precision": round(100 * hit / max(1, len(fl)), 1),
           "recall": round(100 * hit / max(1, wrong), 1), "shown": len(top), "shown right": thit,
           "shown precision": round(100 * thit / max(1, len(top)), 1), "shown recall": round(100 * thit / max(1, wrong), 1)}
    print("   ", json.dumps(out, ensure_ascii=False))
    return out


def auc(y, s) -> float:
    y, s = np.asarray(y), np.asarray(s, float)
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):          # ties share their mean rank
        m = s == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    pos = y.sum()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / max(1, pos * (len(y) - pos)))


def main(argv: list[str]) -> None:
    lex = lexicon.load()
    rows: list[dict] = []
    write = "--write" in argv
    l2 = float(argv[argv.index("--l2") + 1]) if "--l2" in argv else 1.0
    limits = {"line": 20.0, "page": 40.0}
    if "--limit" in argv:
        a, b = argv[argv.index("--limit") + 1].split(",")
        limits = {"line": float(a), "page": float(b)}
    i = 0
    while i < len(argv):
        if argv[i] in ("--dicta", "--vilna"):
            rows += gather(argv[i][2:], Path(argv[i + 1]), None, lex, argv[i][2:])
            i += 2
        elif argv[i] == "--synth":
            rows += gather("synth", Path(argv[i + 1]), Path(argv[i + 2]), lex, "synth:" + Path(argv[i + 1]).name)
            i += 3
        else:
            i += 1
    out = {"names": doubt.NAMES, "limit": limits, "trained_on": {}}
    kept = ((doubt.model() or {}).get("trained_on") or {}).get("page_reread")
    if kept:
        out["trained_on"]["page_reread"] = kept
    for rd in ("line", "page"):
        mine = [r for r in rows if r["reader"] == rd]
        if sum(r["y"] for r in mine) < 30:
            print(rd, ": too few wrong words to fit", len(mine))
            continue
        p = held_out(mine, l2=l2)
        y = [r["y"] for r in mine]
        print(f"{rd}: {len(mine)} words, {sum(y)} wrong; held-out AUC {auc(y, p):.3f} (confidence alone "
              f"{auc(y, [-r['conf'] for r in mine]):.3f})")
        for st in sorted({r["set"] for r in mine}) + ["all"]:
            idx = [k for k, r in enumerate(mine) if st in ("all", r["set"])]
            sub = [mine[k] for k in idx]
            print(f"  {st}: {len(sub)} words, {sum(r['y'] for r in sub)} wrong, {len({r['page'] for r in sub})} pages; "
                  f"AUC {auc([r['y'] for r in sub], [p[k] for k in idx]):.3f} (confidence alone "
                  f"{auc([r['y'] for r in sub], [-r['conf'] for r in sub]):.3f})")
            report("hand limits", sub, [-r["conf"] for r in sub], [r["hand"] for r in sub])
            for lim in sorted({limits[rd], 20.0, 30.0, 40.0, 50.0}):
                report(f"doubt >= {lim:.0f}", sub, [p[k] for k in idx], [100 * p[k] >= lim for k in idx])
            # the same number of flags as the hand limits make, by doubt
            n = sum(r["hand"] for r in sub)
            cut = sorted((p[k] for k in idx), reverse=True)[n - 1] if n else 2
            report(f"doubt, as many flags as by hand ({n})", sub, [p[k] for k in idx], [p[k] >= cut for k in idx])
        X = np.array([r["x"] for r in mine])
        w = fit(X, np.array(y, float), weights(mine), l2)
        # The two weights of the second line reading (sefer_ocr/reread.py) were fitted on top of the
        # others, on pages read again line by line (round 10). Work folders read before that carry
        # no such marks: their columns are all zero here and the stored weights are kept.
        old = (doubt.model() or {}).get(rd, {}).get("w", [])
        for k, name in enumerate(doubt.NAMES):
            if name in ("reads_otherwise", "reads_same") and not X[:, k].any() and k < len(old):
                w[k] = old[k]
        out[rd] = {"w": [round(float(v), 4) for v in w]}
        sets = {}
        for r in mine:
            s = sets.setdefault(r["set"], {"words": 0, "wrong": 0})
            s["words"] += 1
            s["wrong"] += r["y"]
        out["trained_on"][rd] = sets
        print("  ", {n: round(float(v), 2) for n, v in zip(doubt.NAMES, w)})
    if write:
        doubt.DATA.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("wrote", doubt.DATA)


if __name__ == "__main__":
    main(sys.argv[1:])
