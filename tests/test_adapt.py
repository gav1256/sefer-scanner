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
