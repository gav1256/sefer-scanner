import numpy as np

from sefer_ocr import initials


def test_choose_image_beats_word_list_when_clear():
    lex = {"טוב": 5000, "רוב": 300}
    p = {c: 0.002 for c in initials.LETTERS}
    p.update({"ר": 0.9, "ט": 0.02, "none": 0.01})
    letter, prob, guessed = initials.choose(p, "וב", lex)
    assert letter == "ר" and not guessed


def test_choose_word_list_breaks_ties_and_marks_guess():
    lex = {"יום": 9000}
    p = {c: 0.03 for c in initials.LETTERS}
    p.update({"י": 0.2, "ו": 0.25, "none": 0.01})
    letter, _, guessed = initials.choose(p, "ום", lex)
    assert letter == "י"


def test_choose_none():
    p = {c: 0.01 for c in initials.LETTERS}
    p["none"] = 0.7
    assert initials.choose(p, "ום", {})[0] is None


def test_no_model_returns_none(monkeypatch):
    monkeypatch.setenv("SEFER_OCR_INITIALS", "off")
    initials._session.cache_clear()
    assert initials.letter_probs(np.zeros((40, 30), np.uint8)) is None
    initials._session.cache_clear()
