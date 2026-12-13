"""Model choice in rashi.py, without tesseract."""
from sefer_ocr import rashi


def test_talmud_page_needs_commentary_that_reads_as_rashi():
    lines = [{"text": "6ל5 ש5ג5", "conf": 80.0} for _ in range(30)]
    side = {id(ln): True for ln in lines}
    got = [("אלא שאני", 85.0)] * 30
    assert rashi._talmud_page(lines, got, side)
    # square type: the old reading is clean and the Rashi model's no better
    square = [{"text": "אלא שאני", "conf": 95.0} for _ in range(30)]
    assert not rashi._talmud_page(square, [("אלא שאגי", 70.0)] * 30, {id(ln): True for ln in square})
    # too few commentary lines
    assert not rashi._talmud_page(lines[:5], got[:5], side)
