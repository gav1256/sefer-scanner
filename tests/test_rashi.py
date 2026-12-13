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


def _w(s, wc=90.0, cc=90.0):
    return {"s": s, "wc": wc, "cc": [cc] * len(s), "alts": [{} for _ in s]}


def test_merge_takes_the_square_models_words_only_where_they_look_better():
    """DictaRashi reads a note mark before a word as a letter (ואמר); the
    square model reads the word as the page-wide reading has it."""
    from sefer_ocr import combine
    dw = [_w("ואמר"), _w("רבי"), _w("יוחנן")]
    vw = [_w("אמר"), _w("רבי"), _w("יוחנן")]
    page = "אמר רבי יוחנן"
    assert combine.merge(dw, vw, 0.0, page, None, rashi.fix_mirrored_brackets) == ("אמר רבי יוחנן", 1)
    same = [_w("אמר"), _w("רבי"), _w("יוחנן")]
    assert combine.merge(same, [dict(w) for w in same], 0.0, page, None, rashi.fix_mirrored_brackets) == (page, 0)


def test_square_share_needs_many_long_lines_read_better_as_square():
    long = "אלא שאני התם דכתיב בהדיא קרא"
    lines = [{"text": long, "conf": 95.0} for _ in range(50)]
    good_sq = [(long, 60.0)] * 50
    assert rashi._square_share(lines, good_sq)
    assert not rashi._square_share(lines, [(long, 95.0)] * 50)
    assert not rashi._square_share(lines[:10], good_sq[:10])
