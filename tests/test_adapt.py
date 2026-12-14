from collections import Counter

from sefer_ocr import adapt


LEX = {"משום": 500, "דאמר": 400, "נמי": 900, "כמי": 3, "ישראל": 800, "של": 2000, "סל": 4, "הוא": 900}


def test_learn_pairs_finds_a_typeface_confusion():
    # ס read for ש over and over: מסום, יסראל ... (and nothing else wrong)
    words = Counter({"מסום": 30, "יסראל": 20, "הוא": 200, "דאמר": 100, "של": 50})
    pairs = adapt.learn_pairs(words, LEX)
    assert [b for b, _ in pairs.get("ס", [])] == ["ש"]
    assert "ר" not in pairs


def test_no_pairs_from_a_clean_reading():
    words = Counter({"משום": 30, "ישראל": 20, "הוא": 200, "דאמר": 100})
    assert adapt.learn_pairs(words, LEX) == {}


def test_fix_word():
    pairs = {"ס": [("ש", 0.02)], "כ": [("נ", 0.01)]}
    assert adapt.fix_word("מסום", pairs, LEX) == "משום"        # not in the list
    assert adapt.fix_word("כמי", pairs, LEX) == "נמי"          # in it, but far rarer
    assert adapt.fix_word("דאמר", pairs, LEX) == "דאמר"        # nothing to do
    assert adapt.fix_word("סל", pairs, LEX) == "של"
    assert adapt.fix_word("קקק", pairs, LEX) == "קקק"          # no fix makes a word


def test_final_letter_on_swap():
    assert adapt._swap("שלו", 2, "מ") == "שלם"


def test_fix_square_undoes_look_alike_letters_in_unknown_words(tmp_path, monkeypatch):
    """ט read for מ through a book's square type: unknown words are fixed,
    known words, pointed words and Rashi-pass lines are left alone."""
    import json
    lex = {"ואומר": 300, "המנהג": 200, "שמו": 400, "מן": 900, "טוב": 500, "שים": 50, "שום": 5000}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    lines = [{"text": "ואוטר המנהג טן שים", "bbox": [0, 0, 10, 10]},
             {"text": "והטנהג שטו טן טוב", "bbox": [0, 0, 10, 10]},
             {"text": "שטו טן ואוטר", "bbox": [0, 0, 10, 10]},
             {"text": "טָן", "bbox": [0, 0, 10, 10]},
             {"text": "טן שטו", "bbox": [0, 0, 10, 10], "ocr": "DictaRashi"}]
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "segments": [{"lines": lines, "text": ""}]}, ensure_ascii=False))
    assert adapt.fix_square([lp]) == 3
    out = json.loads(lp.read_text(encoding="utf-8"))["segments"][0]["lines"]
    assert out[0]["text"] == "ואומר המנהג מן שים"
    assert out[2]["text"] == "שמו מן ואומר"
    assert out[3]["text"] == "טָן"
    assert out[4]["text"] == "טן שטו"


def test_fix_square_ignores_pairs_that_are_not_look_alikes(tmp_path, monkeypatch):
    import json
    lex = {"שמו": 400, "מן": 900, "ואומר": 300}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    lines = [{"text": "שעו ען ואועד", "bbox": [0, 0, 10, 10]}] * 3
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "segments": [{"lines": lines, "text": ""}]}, ensure_ascii=False))
    assert adapt.fix_square([lp]) == 0


def test_fix_square_leaves_abbreviations_and_two_way_pairs(tmp_path, monkeypatch):
    """Pairs learned both ways (ר->ד and ד->ר) are dropped, and words with
    an abbreviation mark are never changed (הרבש"ע stayed הדבש"ע-safe)."""
    import json
    lex = {"דבר": 400, "אמר": 500, "מן": 900, "ואומר": 300}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    lines = [{"text": "רבר אמד טן ואוטר הרבש\"ע", "bbox": [0, 0, 10, 10]}] * 4
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "segments": [{"lines": lines, "text": ""}]}, ensure_ascii=False),
                  encoding="utf-8")
    adapt.fix_square([lp])
    out = json.loads(lp.read_text(encoding="utf-8"))["segments"][0]["lines"][0]["text"].split()
    assert out == ["רבר", "אמד", "מן", "ואומר", "הרבש\"ע"]


def test_fix_square_learns_dictarashi_lines_on_their_own(tmp_path, monkeypatch):
    """Bold square type read by DictaRashi fills the gap of its ה (חבשר):
    those lines get their own pairs; a page re-read by a tuned reader is left
    alone, and the square reader's lines learn nothing from them."""
    import json
    lex = {"הבשר": 400, "הדבר": 500, "שלמה": 300, "הוא": 900, "וחלב": 50}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    dr = [{"text": "חבשר חדבר שלמח חוא", "bbox": [0, 0, 10, 10], "ocr": "DictaRashi"}] * 3
    sq = [{"text": "חבשר", "bbox": [0, 0, 10, 10]}]
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "segments": [{"lines": dr + sq, "text": ""}]}, ensure_ascii=False),
                  encoding="utf-8")
    tuned = tmp_path / "q.json"
    tuned.write_text(json.dumps({"extractor": 3, "adapted": True, "segments": [{"lines": dr[:1], "text": ""}]},
                                ensure_ascii=False), encoding="utf-8")
    assert adapt.fix_square([lp, tuned]) == 3
    out = json.loads(lp.read_text(encoding="utf-8"))["segments"][0]["lines"]
    assert out[0]["text"] == "הבשר הדבר שלמה הוא"
    assert out[3]["text"] == "חבשר"
    assert json.loads(tuned.read_text(encoding="utf-8"))["segments"][0]["lines"][0]["text"] == "חבשר חדבר שלמח חוא"


def test_fix_split_chet_reads_two_zayins_as_chet(tmp_path, monkeypatch):
    import json
    from sefer_ocr import adapt, lexicon
    lex = {w: 1000 for w in ("חכמה", "חילא", "רוחא", "רוח", "משח", "מוחין", "פתח", "ברחמי", "דא", "תא")}
    monkeypatch.setattr(lexicon, "load", lambda: lex)
    lines = ["זזכמה דא זזילא", "רוזזא תא רוזז", "משזז מוֹזוִין פתזו", "ברוזמי דא"]
    lay = {"extractor": 3, "segments": [{"text": "", "lines": [{"text": t} for t in lines]}]}
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
    assert adapt.fix_split_chet([lp]) == 4
    got = [ln["text"] for ln in json.loads(lp.read_text(encoding="utf-8"))["segments"][0]["lines"]]
    assert got == ["חכמה דא חילא", "רוחא תא רוח", "משח מוֹחִין פתח", "ברחמי דא"]
    # a book without the two-zayin face (Yiddish אזוי, a name) is left alone
    lay["segments"][0]["lines"] = [{"text": t} for t in ("אזוי פוז", "זומ מוז")]
    lp.write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
    assert adapt.fix_split_chet([lp]) == 0


def test_fix_square_rare_listed_word_is_a_misread(tmp_path, monkeypatch):
    """A word the list holds only once or twice (its own typo: נאמד) is
    swapped for one far more common (נאמר); ו/י swaps of a listed word are
    spelling, not misreads, and are left (איתו)."""
    import json
    lex = {"אמר": 500, "דבר": 400, "ואמר": 300, "נאמר": 6657, "נאמד": 2, "איתו": 3, "אותו": 15000,
           "נכד": 4, "נכר": 300}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    lines = [{"text": "אמד דבד ואמד נאמד איתו נכד", "bbox": [0, 0, 10, 10]}] * 4
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "segments": [{"lines": lines, "text": ""}]}, ensure_ascii=False),
                  encoding="utf-8")
    adapt.fix_square([lp])
    out = json.loads(lp.read_text(encoding="utf-8"))["segments"][0]["lines"][0]["text"].split()
    # נכד (grandson) stays: נכר is not SQUARE_RARE_RATIO times more common
    assert out == ["אמר", "דבר", "ואמר", "נאמר", "איתו", "נכד"]
