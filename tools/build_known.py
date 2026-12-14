"""Build sefer_ocr/data/known-texts.tsv.gz: texts a printed page often
carries word for word, so that known.py can correct lines that read as one
of them (a Chumash's verses and Targum, a siddur's Psalms).

    python tools/build_known.py

Sources (Sefaria's version exports):
* Tanakh, "Tanach with Nikkud" (Westminster Leningrad Codex, public
  domain), vowels without cantillation;
* Targum Onkelos on the Torah, "Torat Emet" (CC BY-NC; this program is not
  for commercial use).

Each line: ref<TAB>pointed text (one verse).
"""
from __future__ import annotations

import gzip
import json
import re
import sys
import unicodedata
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_vilna import _fetch  # noqa: E402

TANAKH = ["Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy", "Joshua", "Judges", "I Samuel",
          "II Samuel", "I Kings", "II Kings", "Isaiah", "Jeremiah", "Ezekiel", "Hosea", "Joel", "Amos",
          "Obadiah", "Jonah", "Micah", "Nahum", "Habakkuk", "Zephaniah", "Haggai", "Zechariah", "Malachi",
          "Psalms", "Proverbs", "Job", "Song of Songs", "Ruth", "Lamentations", "Ecclesiastes", "Esther",
          "Daniel", "Ezra", "Nehemiah", "I Chronicles", "II Chronicles"]
SOURCES = ([(b, b, "Tanach with Nikkud") for b in TANAKH]
           + [(f"Onkelos {b}", f"Onkelos {b}", "Torat Emet") for b in TANAKH[:5]])
OUT = Path(__file__).resolve().parents[1] / "sefer_ocr" / "data" / "known-texts.tsv.gz"


def clean(t: str) -> str:
    """Letters, vowel points and maqaf; cantillation, markup and notes out;
    sof pasuq as ':'."""
    t = re.sub("<[^>]+>", " ", t)
    t = re.sub(r"\{[^}]*\}|\[[^\]]*\]|\([^)]*\)", " ", t)   # {פ} {ס} paragraph marks, notes
    t = unicodedata.normalize("NFC", t)
    t = re.sub("[֑-ֽ֯׀׃-׆]", lambda m: ":" if m.group(0) == "׃" else "", t)
    t = re.sub("[^ְ-ּ־ׇׁׂא-ת: ]", " ", t)
    return " ".join(t.split())


def main() -> None:
    cache = Path.home() / ".cache" / "sefer-ocr" / "known-src"
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for ref, title, version in SOURCES:
        f = cache / (re.sub(r"[^A-Za-z0-9]", "_", f"{title}__{version}") + ".json")
        if not f.exists():
            _fetch("https://www.sefaria.org/download/version/" + urllib.parse.quote(f"{title} - he - {version}") + ".json", f)
        text = json.loads(f.read_text(encoding="utf-8"))["text"]
        for c, ch in enumerate(text, 1):
            for v, verse in enumerate(ch, 1):
                t = clean(verse or "")
                if t:
                    rows.append(f"{ref} {c}:{v}\t{t}")
        print(ref, len(text), flush=True)
    with gzip.open(OUT, "wt", encoding="utf-8", compresslevel=9) as g:
        g.write("\n".join(rows) + "\n")
    print(f"{len(rows)} verses -> {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
