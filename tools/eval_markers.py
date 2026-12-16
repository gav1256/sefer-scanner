"""Score note markers (raised numerals in the text) and their notes on the
synthetic note books, which carry the truth of every marker and note:

    (synthetic pages with notes from the private page generator: synth.py /tmp/syn-notes --notes)
    python tools/eval_markers.py /tmp/syn-notes [--work DIR] [--score-only] [extract options]

Printed per book and over all:
  markers        markers in the truth
  found          a raised mark of the layout stands on the marker (recall)
  number right   ... and reads as the marker's number
  placed right   ... and stands in the line's text after the word it follows in print
  false          marks of the layout that stand on no marker
  notes          notes in the truth; "notes found": a line marked as opening that note ("note": number)
  linked         markers whose mark names its note ("note") and that note's line is found: the pair is right
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sefer_ocr import marks  # noqa: E402
from sefer_ocr.cli import main as cli_main  # noqa: E402


def _ov(a, b) -> float:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _letters(s: str) -> str:
    return re.sub("[^א-ת0-9]", "", s)


def score_page(gt: dict, lay: dict) -> dict:
    r = dict.fromkeys(("markers", "found", "number right", "placed right", "false", "notes", "notes found", "linked"), 0)
    lines = [(sg, ln) for sg in lay["segments"] for ln in sg.get("lines", [])]
    found = [(ln, m) for _, ln in lines for m in ln.get("marks", []) if m.get("kind") == "sup"]
    # notes of the truth: the first line of each paragraph n<label>
    notes = {}
    for g in gt["lines"]:
        if g["para"].startswith("n") and g["stream"] == "notes" and g["para"] not in notes:
            notes[g["para"]] = g
    note_found = {}
    for pid, g in notes.items():
        v = marks.value(pid[1:])
        r["notes"] += 1
        hit = [ln for _, ln in lines if ln.get("note") == v and _ov(ln["bbox"], g["bbox"]) > 0.3 * _ov(g["bbox"], g["bbox"])]
        note_found[v] = bool(hit)
        r["notes found"] += bool(hit)
    used = set()
    for g in gt["lines"]:
        for tm in g.get("marks", []):
            r["markers"] += 1
            b = tm["bbox"]
            grow = [b[0] - 4, b[1] - 6, b[2] + 4, b[3] + 6]
            hit = [(ln, m) for ln, m in found if _ov(m["bbox"], grow) > 0.3 * _ov(m["bbox"], m["bbox"])]
            if not hit:
                continue
            ln, m = max(hit, key=lambda h: _ov(h[1]["bbox"], grow))
            used.add(id(m))
            r["found"] += 1
            v = marks.value(tm["text"])
            if marks.value(m["text"]) != v:
                continue
            r["number right"] += 1
            toks = ln["text"].split()
            before = _letters(toks[m["word"] - 1]) if 0 < m["word"] <= len(toks) else ""
            r["placed right"] += before == _letters(g["text"].split()[tm["after"]])
            r["linked"] += m.get("note") == v and note_found.get(v, False)
    r["false"] = sum(1 for _, m in found if id(m) not in used)
    return r


def main(argv: list[str]) -> None:
    synth = Path(argv[0])
    argv = argv[1:]
    work = synth.parent / (synth.name + "-work")
    if "--work" in argv:
        i = argv.index("--work")
        work = Path(argv[i + 1])
        del argv[i:i + 2]
    only = "--score-only" in argv
    if only:
        argv.remove("--score-only")
    total: dict = {}
    for d in sorted(p for p in synth.iterdir() if p.is_dir()):
        imgs = sorted(d.glob("p*.jpg"))
        if not only:
            cli_main(["extract", "-o", str(work / d.name), "--source", "Hebrew", "--target", "English",
                      "--adapt", "off", *argv, *map(str, imgs)])
        book: dict = {}
        for img in imgs:
            gt = json.loads(img.with_suffix(".gt.json").read_text(encoding="utf-8"))
            lay = json.loads((work / d.name / "layout" / (img.stem + ".json")).read_text(encoding="utf-8"))
            for k, v in score_page(gt, lay).items():
                book[k] = book.get(k, 0) + v
                total[k] = total.get(k, 0) + v
        print(d.name, json.dumps(book, ensure_ascii=False))
    print("ALL", json.dumps(total, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
