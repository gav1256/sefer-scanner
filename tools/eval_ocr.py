"""Score the extractor against hand-checked reference text.

    python tools/eval_ocr.py path/to/manifest.json [--extractor 1 2 3]

manifest.json lists pages: {"name", "pdf" (relative to the manifest), "page"
(1-based), "en": reference English text file, "he": optional reference Hebrew
text file}. Reference text is plain text in reading order; it is compared as a
bag of words, so line breaks and order do not matter.

English F1 is computed over the segments the pipeline translates (kind
"text"): a missed word is usually English left untranslated on the page.
Hebrew F1 is over kept segments (kind "keep"), with vowel points ignored.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sefer_ocr import extract as ex  # noqa: E402

POINTS = re.compile(r"[֑-ׇ]")


def en_tokens(s: str) -> list[str]:
    s = s.replace("’", "'").replace("‘", "'")
    return [t.lower() for t in re.findall(r"[A-Za-z0-9]+(?:['.:,-][A-Za-z0-9]+)*", s)]


def he_tokens(s: str) -> list[str]:
    return re.findall(r"[א-ת]+", POINTS.sub("", s).replace("־", " "))


def f1(pred: list[str], ref: list[str]) -> dict:
    p, g = Counter(pred), Counter(ref)
    tp = sum((p & g).values())
    P, R = tp / max(1, sum(p.values())), tp / max(1, sum(g.values()))
    return {"P": round(P, 3), "R": round(R, 3), "F1": round(2 * P * R / max(1e-9, P + R), 3)}


def run(img: Path, version: int) -> dict:
    ex.upright(img)
    if version == 1:
        return ex.analyse(img)
    info = ex.prepare(img)
    if version == 2:
        return ex.analyse_v2(img, gutter=info["gutter"])
    return ex.analyse_v3(img, gutter=info["gutter"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--extractor", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--english-ocr", default="tesseract", choices=["tesseract", "google"],
                    help="google: also re-read English lines with Google Vision (extractor 3; needs a key)")
    a = ap.parse_args()
    base = a.manifest.parent
    for item in json.loads(a.manifest.read_text(encoding="utf-8")):
        with tempfile.TemporaryDirectory() as d:
            src = ex.render_pdf(base / item["pdf"], Path(d) / "src", prefix="p")[item["page"] - 1]
            for v in a.extractor:
                img = Path(d) / f"v{v}.png"
                shutil.copy(src, img)
                lay = run(img, v)
                if v == 3 and a.english_ocr == "google":
                    from sefer_ocr import google_ocr
                    google_ocr.apply(lay, google_ocr.annotate(img, google_ocr.api_key()))
                txt = lambda k: "\n".join(s["text"] for s in lay["segments"] if s["kind"] == k)
                row = {"page": item["name"], "extractor": v,
                       "english": f1(en_tokens(txt("text")), en_tokens((base / item["en"]).read_text(encoding="utf-8")))}
                if item.get("he"):
                    row["hebrew"] = f1(he_tokens(txt("keep")), he_tokens((base / item["he"]).read_text(encoding="utf-8")))
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
