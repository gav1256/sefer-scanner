"""second.py: the second opinion of a non-Tesseract line reader (off by default)."""
import inspect
import json

import pytest
from PIL import Image

from sefer_ocr import extract, lexicon, second

LEX = {"ראוי": 500, "דאוי": 0, "להגיע": 900, "להניע": 40, "אל": 9000, "מחוז": 300, "שלום": 5000, "יום": 8000, "יזם": 30}


def W(*pairs):
    return [{"s": s, "p": p} for s, p in pairs]


def test_off_by_default():
    assert inspect.signature(extract.read_book).parameters["second"].default == "off"
    assert inspect.signature(extract.extract).parameters["second"].default == "off"
    assert second.apply_layouts([], "off") == 0


def test_to_logical_turns_the_line_and_keeps_numbers():
    vis = [(c, 1.0) for c in "(12 ףד) םולש"]   # as it looks on the page, left to right
    assert "".join(c for c, _ in second.to_logical(vis)) == "שלום (דף 12)"


def test_doubtful():
    assert second.doubtful({"text": "שלום דאוי", "conf": 95}, LEX)          # a word not in the list
    assert second.doubtful({"text": "שלום", "conf": 60}, LEX)               # read unsurely
    assert not second.doubtful({"text": "שלום ראוי", "conf": 95}, LEX)
    assert not second.doubtful({"text": "12 abc", "conf": 10}, LEX)         # no Hebrew: not this reader's


def test_merge_takes_a_known_word_for_an_unknown_one():
    t, n = second.merge("שלום דאוי אל", 90, W(("שלום", 1.0), ("ראוי", 0.99), ("אל", 1.0)), LEX)
    assert (t, n) == ("שלום ראוי אל", 1)


def test_merge_keeps_the_engine_when_the_second_reader_is_unsure_or_no_better():
    assert second.merge("שלום דאוי אל", 90, W(("שלום", 1.0), ("ראוי", 0.5), ("אל", 1.0)), LEX)[1] == 0
    # the engine's word is known, the other's is not
    assert second.merge("שלום ראוי", 90, W(("שלום", 1.0), ("דאוי", 1.0)), LEX) == ("שלום ראוי", 0)
    # both are words, the engine's the commoner
    assert second.merge("להגיע אל", 90, W(("להניע", 1.0), ("אל", 1.0)), LEX) == ("להגיע אל", 0)


def test_merge_two_words_takes_the_commoner_only_when_certain():
    assert second.merge("להניע אל מחוז", 92, W(("להגיע", 1.0), ("אל", 1.0), ("מחוז", 1.0)), LEX) == ("להגיע אל מחוז", 1)
    assert second.merge("להניע אל מחוז", 92, W(("להגיע", 0.95), ("אל", 1.0), ("מחוז", 1.0)), LEX)[1] == 0


def test_merge_leaves_numbers_punctuation_and_marks():
    # only punctuation differs: the engine's stays
    assert second.merge('שלום, ראוי.', 60, W(("שלום", 1.0), ("ראוי:", 1.0)), LEX) == ('שלום, ראוי.', 0)
    # a stretch with digits is not this reader's to change
    assert second.merge("שלום 15 דאוי7", 60, W(("שלום", 1.0), ("15", 1.0), ("ראוי1", 1.0)), LEX)[1] == 0
    # same letters, other points: the engine's stays
    assert second.merge("שָׁלוֹם", 60, W(("שָלום", 1.0)), LEX) == ("שָׁלוֹם", 0)
    # pointed differently and one word misread: words still pair, the stretch comes with its points
    assert second.merge("יזם שלום", 40, W(("יוֹם", 1.0), ("שָׁלוֹם", 1.0)), LEX) == ("יוֹם שלום", 1)


class Fake:
    def __init__(self, words):
        self.words, self.calls = words, 0

    def read_line(self, im, bbox):
        self.calls += 1
        return self.words


def _layout(tmp_path, **seg):
    (tmp_path / "pages").mkdir()
    (tmp_path / "layout").mkdir()
    Image.new("L", (200, 100), 255).save(tmp_path / "pages" / "p001.png")
    lay = {"image": "p001.png", "extractor": 3, "segments": [
        dict({"id": "s1", "kind": "text", "text": "שלום דאוי", "lines": [
            {"bbox": [10, 10, 190, 40], "text": "שלום דאוי", "conf": 80.0}]}, **seg),
        {"id": "s2", "kind": "text", "text": "שלום ראוי", "lines": [
            {"bbox": [10, 50, 190, 80], "text": "שלום ראוי", "conf": 96.0}]}]}
    lp = tmp_path / "layout" / "p001.json"
    lp.write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
    return lp


def test_apply_layout_reads_only_doubtful_lines_once(tmp_path):
    lp = _layout(tmp_path)
    rd = Fake(W(("שלום", 1.0), ("ראוי", 1.0)))
    assert second.apply_layout(lp, rd, LEX) == (1, 1) and rd.calls == 1
    lay = json.loads(lp.read_text(encoding="utf-8"))
    ln = lay["segments"][0]["lines"][0]
    assert ln["text"] == "שלום ראוי" and ln["ocr_text"] == "שלום דאוי" and ln["second"] == 1
    assert lay["segments"][0]["text"] == "שלום ראוי"
    assert "second" not in lay["segments"][1]["lines"][0]       # a sure line of known words is not read again
    assert second.apply_layout(lp, rd, LEX) == (0, 0) and rd.calls == 1   # a second run reads nothing


def test_apply_layout_leaves_text_a_person_typed(tmp_path):
    lp = _layout(tmp_path, fixed_by="person")
    rd = Fake(W(("שלום", 1.0), ("ראוי", 1.0)))
    assert second.apply_layout(lp, rd, LEX) == (0, 0) and rd.calls == 0


def test_without_onnxruntime_the_book_stays_as_read(tmp_path, monkeypatch, capsys):
    lp = _layout(tmp_path)
    before = lp.read_text(encoding="utf-8")
    monkeypatch.setattr(second, "available", lambda: False)
    monkeypatch.setattr(lexicon, "load", lambda path=None: LEX)
    assert second.apply_layouts([lp], "heocr") == 0
    assert lp.read_text(encoding="utf-8") == before and "onnxruntime" in capsys.readouterr().out


def test_env_model_must_be_the_pinned_file(tmp_path, monkeypatch):
    f = tmp_path / "x.onnx"
    f.write_bytes(b"not the model")
    monkeypatch.setenv("SEFER_OCR_SECOND_MODEL", str(f))
    with pytest.raises(RuntimeError):
        second.ensure_model()


def test_a_doubted_word_makes_its_line_worth_a_second_reading():
    # round 8: the stored doubt of a word (doubt.py) is the trigger; confidence under 60 only where no doubt is stored
    ln = {"text": "שלום ראוי", "conf": 95}
    assert not second.doubtful({**ln, "words": [["שלום", 0, 10, 96, 1], ["ראוי", 12, 20, 91, 4]]}, LEX)
    assert second.doubtful({**ln, "words": [["שלום", 0, 10, 96, 1], ["ראוי", 12, 20, 91, 5]]}, LEX)
    assert not second.doubtful({**ln, "words": [["שלום", 0, 10, 55, 2], ["ראוי", 12, 20, 91, 0]]}, LEX)   # doubt speaks, not conf
    assert second.doubtful({**ln, "words": [["שלום", 0, 10, 55], ["ראוי", 12, 20, 91]]}, LEX)              # an older layout
    assert not second.doubtful({**ln, "words": [["שלום", 0, 10, None, None], ["ראוי", 12, 20, 91, None]]}, LEX)


def test_the_gate_holds_back_takes_that_drop_text_and_the_second_readers_own_slips():
    """Round 9: second.keep_take."""
    from sefer_ocr import second as S
    lex = {"בהמה": 3000, "כהמה": 2, "להם": 9000, "תן": 500, "קרי": 300, "דאמר": 4000, "קרא": 5000, "הכא": 800,
           "הבא": 900, "אבל": 9000, "אכל": 1500, "דהם": 100}
    w = lambda *ws: [{"s": s, "p": 0.999} for s in ws]
    # its own slip, towards a rarer word: the engine's word stays; the other way round is taken
    assert S.merge("ואמר בהמה כאן", 50.0, w("ואמר", "כהמה", "כאן"), lex) == ("ואמר בהמה כאן", 0)
    assert S.merge("ואמר כהמה כאן", 50.0, w("ואמר", "בהמה", "כאן"), lex) == ("ואמר בהמה כאן", 1)
    assert S.merge("ואמר אבל כאן", 50.0, w("ואמר", "אכל", "כאן"), lex) == ("ואמר אבל כאן", 0)
    # the engine's slip (ל for ד) towards a rarer word is still taken when the line was read badly
    assert S.merge("ואמר להם כאן", 50.0, w("ואמר", "דהם", "כאן"), lex) == ("ואמר דהם כאן", 1)
    # a stretch of the engine's answered by far fewer words: nothing is dropped
    line = "ואמר להם תן קרי דאמר קרא כאן"
    assert S.merge(line, 50.0, w("ואמר", "להם", "כאן"), lex) == (line, 0)
    st = [x for x in S.stretches(line, 50.0, w("ואמר", "להם", "כאן"), lex) if x["rule"]]
    assert len(st) == 1 and not S.keep_take(st[0], lex)
    assert S.merge(line, 50.0, w("ואמר", "להם", "כאן"), lex, gate=lambda st, lex: True)[1] == 1
