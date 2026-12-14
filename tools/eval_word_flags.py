"""Score the single-word "unclear" flags (rescan.unclear_words) and the
per-word confidences kept in the layouts against real text: which words the
readers got wrong, and whether the flags and the confidences find them.

    python tools/eval_word_flags.py dicta WORK     # a work folder of tools/eval_dicta_rashi.py (expert transcription)
    python tools/eval_word_flags.py vilna WORK     # a work folder of tools/eval_vilna.py (Sefaria's text: not exact)

A word is wrong when, with the line's words aligned to the reference
words (letters only), it is not one of the words that match. Lines that do
not align (under 60% of their words) are left out. Printed: words, wrong
words, the flags' precision and recall, and the same for plain confidence
limits, by which reader read the line.
"""
from __future__ import annotations

import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sefer_ocr import layout as L  # noqa: E402
from sefer_ocr import lexicon, rescan  # noqa: E402


def wrong_words(toks: list[str], ref: list[str]) -> list[bool] | None:
    """For each token, True when the reference does not have it there."""
    sm = SequenceMatcher(None, toks, ref, autojunk=False)
    ok = [False] * len(toks)
    for i, _, n in sm.get_matching_blocks():
        for k in range(n):
            ok[i + k] = True
    if not toks or sum(ok) < 0.6 * len(toks):
        return None
    return [not x for x in ok]


def dicta_refs(work: Path):
    import eval_dicta_rashi as E
    gt, _ = E.test_set()
    for img in sorted({g["image"] for g in gt}):
        lay = json.loads((work / "layout" / (Path(img).stem + ".json")).read_text(encoding="utf-8"))
        mine = [g for g in gt if g["image"] == img]
        boxes = [[g["bbox"][0], g["bbox"][1], g["bbox"][0] + g["bbox"][2], g["bbox"][1] + g["bbox"][3]] for g in mine]

        def ref(ln, boxes=boxes, mine=mine):
            x0, y0, x1, y1 = ln["bbox"]
            hit = [k for k, b in enumerate(boxes) if y0 <= (b[1] + b[3]) / 2 <= y1 and min(x1, b[2]) - max(x0, b[0]) > 0]
            hit.sort(key=lambda k: -boxes[k][2])
            return E.norm(" ".join(mine[k]["text"] for k in hit)).split()
        yield lay, ref, E.norm


def vilna_refs(work: Path):
    import eval_vilna as E
    d = E.cache_dir().parent / "vilna-test"
    mapping = json.loads((d / "mapping.json").read_text(encoding="utf-8"))
    for lp in sorted((work / "layout").glob("*.json")):
        name = lp.stem
        tractate = name.rsplit("_", 1)[0].replace("_", " ")
        if name not in mapping:
            continue
        gt = E.texts(tractate, mapping[name], d)
        lay = json.loads(lp.read_text(encoding="utf-8"))

        def ref(ln, gt=gt):
            h = E.norm(ln.get("text") or "")
            if len(h) < 8:
                return []
            m = E.best_match(h, gt)
            if m is None or m[0] > E.MAX_DIST * len(h):
                return []
            return gt[m[1]][m[2]:m[3]].split()
        yield lay, ref, E.norm


def main(argv: list[str]) -> None:
    kind, work = argv[0], Path(argv[1])
    lex = lexicon.load()
    rows = []     # (reader, conf, wrong, flagged)
    lays = list((dicta_refs if kind == "dicta" else vilna_refs)(work))
    wc = [w[3] for lay, _, _ in lays for sg in lay["segments"] if sg.get("kind") != "keep"
          for l in sg.get("lines", []) for w in l.get("words", []) if w[3] is not None]
    limit = min(float(rescan.WORD_UNKNOWN), float(np.median(wc)) - 12) if len(wc) >= 50 else float(rescan.WORD_UNKNOWN)
    for lay, ref, norm in lays:
        flagged = {(u["seg"], u["line"], u["word"]) for u in rescan.unclear_words(lay["segments"], True, lex, unknown=limit)}
        for sg in lay["segments"]:
            if sg.get("kind") == "keep" or sg.get("role") in ("head", "foot", "pageno"):
                continue
            for li, ln in enumerate(sg.get("lines", [])):
                ws = L.line_words(ln)
                if not ws:
                    continue
                # a word may be several reference tokens (רש"י: רש י): wrong when any is
                sub = [(i, t) for i, w in enumerate(ws) for t in norm(w["text"]).split()]
                bad = wrong_words([t for _, t in sub], ref(ln))
                if bad is None:
                    continue
                wrong = {}
                for (i, _), b in zip(sub, bad):
                    wrong[i] = wrong.get(i, False) or b
                for i, b in wrong.items():
                    rows.append((ln.get("ocr") or "page reader", ws[i]["conf"], b, (sg["id"], li, i) in flagged,
                                 ws[i]["text"]))
    print(f"word limit of the book: {limit:.0f}")
    for reader in sorted({r[0] for r in rows}) + ["all"]:
        mine = [r for r in rows if reader in ("all", r[0])]
        n, wrong = len(mine), sum(r[2] for r in mine)
        have = [r for r in mine if r[1] is not None]
        fl = [r for r in mine if r[3]]
        out = {"reader": reader, "words": n, "wrong": wrong, "with_conf": len(have),
               "flags": len(fl), "flags_wrong": sum(r[2] for r in fl),
               "precision": round(100 * sum(r[2] for r in fl) / max(1, len(fl)), 1),
               "recall": round(100 * sum(r[2] for r in fl) / max(1, wrong), 1)}
        for t in (20, 40, 60, 80, 90):
            under = [r for r in have if r[1] < t]
            out[f"<{t}"] = f"{len(under)} words, {sum(r[2] for r in under)} wrong"
        print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
