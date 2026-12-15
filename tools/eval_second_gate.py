"""Score the second reader's merge (sefer_ocr/second.py) stretch by stretch:
every Hebrew line of a set with truth is read once by the second reader,
and each stretch the rules would take is judged on its own (the line's
distance to its reference with and without that one take), with and
without the gate (second.keep_take).

    python tools/eval_second_gate.py dicta WORK          # a work folder of tools/eval_dicta_rashi.py
    python tools/eval_second_gate.py vilna WORK          # ... of tools/eval_vilna.py
    python tools/eval_second_gate.py synth WORK SYNTH    # synthetic books read into WORK/<book>, truth in SYNTH
    ... [--keep FILE.jsonl]   keep the readings (or use the ones kept), so rules can be compared on the same readings
    ... [--list]              print every take the gate holds back and every wrong take left

The work folders are read WITHOUT the second reader. Vilna's reference of
a line is the piece of the daf nearest the engine's own reading, which
counts words the second reader adds at a line's end as errors; there a
take is also scored against the piece nearest the line as changed ("matched
anew"), which in turn favours takes that drop text the reference lacks
(marginal notes). The truth of a Vilna take lies between the two; Dicta's
and the synthetic pages' references are exact.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_word_flags as F  # noqa: E402
from sefer_ocr import lexicon, second  # noqa: E402
from sefer_ocr.layout import line_words  # noqa: E402


def gather(kind: str, work: Path, synth: Path | None, lex: dict) -> list[dict]:
    from PIL import Image
    rd = second.Reader()
    lays = F.dicta_refs(work) if kind == "dicta" else F.vilna_refs(work) if kind == "vilna" else F.synth_refs(work, synth)
    rows = []
    for lay, ref, _ in lays:
        key = lay.get("_key") or lay["image"]
        pages = (work / key.split("/")[0] / "pages") if kind == "synth" else work / "pages"
        im = Image.open(pages / lay["image"]).convert("L")
        for sg in lay["segments"]:
            if sg.get("fixed_by") or sg.get("kind") == "keep" or sg.get("role") in ("head", "foot", "pageno"):
                continue
            for ln in sg.get("lines", []):
                r = ref(ln)
                if not r or not second.doubtful(ln, lex):
                    continue
                lw = line_words(ln)
                rows.append({"page": key, "text": ln["text"], "conf": ln.get("conf"), "ref": " ".join(r),
                             "wconf": [w["conf"] for w in lw] if lw else None, "words": rd.read_line(im, ln["bbox"])})
    return rows


def takes(kind: str, rows: list[dict], lex: dict) -> tuple[list[dict], int]:
    """(every stretch the rules would take, with "delta": letters of error it adds; errors before)."""
    import eval_dicta_rashi as ED
    import eval_vilna as EV
    norm = EV.norm if kind == "vilna" else ED.norm
    gts: dict = {}
    out, base = [], 0
    for r in rows:
        d0 = Levenshtein.distance(norm(r["text"]), r["ref"])
        base += d0
        if not r["words"]:
            continue
        sts = second.stretches(r["text"], r["conf"] if r["conf"] is not None else 100.0, r["words"], lex, r["wconf"])
        for k, st in enumerate(sts):
            if not st["rule"]:
                continue
            new = " ".join(t for t in ((s["y"] if j == k else s["x"]) for j, s in enumerate(sts)) if t)
            st["delta"] = Levenshtein.distance(norm(new), r["ref"]) - d0
            if kind == "vilna":
                name = Path(r["page"]).stem
                if name not in gts:
                    d = EV.cache_dir().parent / "vilna-test"
                    mapping = json.loads((d / "mapping.json").read_text(encoding="utf-8"))
                    gts[name] = EV.texts(name.rsplit("_", 1)[0].replace("_", " "), mapping[name], d)
                st["anew"] = EV.best_match(norm(new), gts[name])[0] - EV.best_match(norm(r["text"]), gts[name])[0]
            st["kept"] = second.keep_take(st, lex)
            out.append(st)
    return out, base


def main(argv: list[str]) -> None:
    keep = Path(argv[argv.index("--keep") + 1]) if "--keep" in argv else None
    args = [a for a in argv if not a.startswith("--") and (keep is None or a != str(keep))]
    kind, work = args[0], Path(args[1])
    lex = lexicon.load()
    if keep and keep.exists():
        rows = [json.loads(x) for x in keep.read_text(encoding="utf-8").splitlines()]
    else:
        rows = gather(kind, work, Path(args[2]) if kind == "synth" else None, lex)
        if keep:
            keep.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    ts, base = takes(kind, rows, lex)
    for name, key in (("", "delta"), ("matched anew: ", "anew")):
        if key == "anew" and kind != "vilna":
            continue
        for label, m in (("without the gate", ts), ("with the gate", [t for t in ts if t["kept"]])):
            print(json.dumps({"scored": name + label, "lines read": len(rows), "takes": len(m),
                              "right": sum(t[key] < 0 for t in m), "wrong": sum(t[key] > 0 for t in m),
                              "errors": [base, base + sum(t[key] for t in m)]}))
    if "--list" in argv:
        for t in ts:
            if not t["kept"] or t["delta"] > 0:
                print("held back" if not t["kept"] else "wrong, taken", t["delta"], t.get("anew", ""), t["rule"], "|",
                      t["x"], "->", t["y"])


if __name__ == "__main__":
    main(sys.argv[1:])
