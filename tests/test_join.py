"""Segment text from line texts: real dashes stay."""
import re
from pathlib import Path

from sefer_ocr import layout as L
from sefer_ocr import rashi, retakes


def test_a_spaced_dash_inside_a_sentence_is_kept():
    assert L.join_lines(["אין הלכה - ואין", "מורין כן"]) == "אין הלכה - ואין מורין כן"
    assert L.join_lines(["the Temple - as we said -", "was built"]) == "the Temple - as we said - was built"
    assert L.join_lines(["pages 12 -", "15 of the book"]) == "pages 12 - 15 of the book"


def test_a_word_split_at_the_end_of_a_line_is_joined():
    assert L.join_lines(["the court-", "yard was sur-", "rounded by a wall"]) == "the courtyard was surrounded by a wall"
    # a name after a hyphen, a number range and Hebrew are left as printed
    assert L.join_lines(["Rabbi Ben-", "Zion said"]) == "Rabbi Ben- Zion said"
    assert L.join_lines(["years 1920-", "1930"]) == "years 1920- 1930"
    assert L.join_lines(["אמר רבי-", "יוחנן"]) == "אמר רבי- יוחנן"


def test_join_keeps_what_plain_joining_gave_otherwise():
    assert L.join_lines([]) == "" and L.join_lines(["one"]) == "one"
    assert L.join_lines(["", "b", "", "c"]) == " b  c"
    assert L.join_lines(x for x in ["a", "b"]) == "a b"


def test_segment_text_keeps_its_dash_through_the_passes():
    lines = [{"text": "הלכה - ואין", "conf": 90.0}, {"text": "מורין כן", "conf": 90.0}]
    assert retakes._joined(lines) == "הלכה - ואין מורין כן"
    seg = {"kind": "text", "stream": "a", "lines": [{"text": "בְּרֵאשִׁית - בָּרָא אֱלֹהִים", "conf": 90.0}], "text": ""}
    assert rashi.apply(None, [seg], [{"id": "a", "level": 0}], "auto") == 0
    assert seg["text"] == "בְּרֵאשִׁית - בָּרָא אֱלֹהִים"


def test_only_extractor_1_still_joins_the_old_way():
    src = Path(L.__file__).parent
    hits = [(p.name, ln.strip()) for p in src.glob("*.py") for ln in p.read_text(encoding="utf-8").splitlines()
            if re.search(r'\.replace\("- ", ""\)', ln)]
    assert len(hits) == 1 and hits[0][0] == "extract.py" and "if mixed else" in hits[0][1]
