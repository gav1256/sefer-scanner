"""reread.py: the page reader's lines that hold a doubted word are read once
more on their own; a word that comes out otherwise is doubted more, one that
comes out the same less. The text is never changed."""
import copy

from sefer_ocr import doubt, layout as L, lexicon, reread


def _line(words, **kw):
    """A line with stored words [text, x0, x1, confidence, doubt]."""
    x = 500
    stored = []
    for t, c, d in words:
        stored.append([t, x - 12 * len(t), x, c, d])
        x -= 12 * len(t) + 10
    return {"bbox": [x, 10, 500, 40], "text": " ".join(t for t, _, _ in words), "words": stored, **kw}


def _segs(*lines, **kw):
    return [{"id": "s1", "kind": "text", "lines": list(lines), **kw}]


def test_only_page_reader_lines_with_a_doubted_word_are_read():
    sure = _line([("אמר", 95, 0), ("רבי", 96, 1)])
    doubted = _line([("אמר", 95, 0), ("רכי", 70, doubt.REREAD_FROM)])
    by_line_reader = _line([("אמר", 60, 30)], ocr="DictaRashi")
    fixed = _line([("אמר", 60, 30)], word_fixes=[{"x0": 0, "x1": 5}])
    assert reread.lines_to_read(_segs(sure, doubted, by_line_reader, fixed)) == [doubted]
    assert reread.lines_to_read(_segs(doubted, kind="keep")) == []
    assert reread.lines_to_read(_segs(doubted, fixed_by="person")) == []
    assert reread.lines_to_read(_segs(doubted, role="head")) == []
    # a line read again already is not read a third time
    reread.mark(doubted, ["אמר", "רבי"])
    assert reread.lines_to_read(_segs(doubted)) == []


def test_mark_says_which_words_came_out_otherwise():
    ln = _line([("אמר", 95, 0), ("רכי", 70, 12), ("יהודה:", 90, 2), ("לא", 50, 8)])
    text = ln["text"]
    assert reread.mark(ln, ["אמר", "רבי", "יהודה", "ל"]) == 2
    assert [w[5] for w in ln["words"]] == [0, 1, 0, 1]      # (signs do not count: letters only)
    assert [w[:5] for w in ln["words"]] == [w[:5] for w in _line([("אמר", 95, 0), ("רכי", 70, 12), ("יהודה:", 90, 2), ("לא", 50, 8)])["words"]]
    assert ln["text"] == text
    assert [w["other"] for w in L.line_words(ln)] == [0, 1, 0, 1]
    # a word the second reading lacks counts as otherwise
    ln2 = _line([("אמר", 95, 0), ("רבי", 70, 12), ("יהודה", 90, 2)])
    reread.mark(ln2, ["אמר", "יהודה"])
    assert [w[5] for w in ln2["words"]] == [0, 1, 0]


def test_a_second_reading_that_is_another_line_says_nothing():
    ln = _line([("אמר", 95, 0), ("רכי", 70, 12), ("יהודה", 90, 2)])
    assert reread.mark(ln, []) == 0
    assert [w[5] for w in ln["words"]] == [None, None, None]
    ln = _line([("אמר", 95, 0), ("רכי", 70, 12), ("יהודה", 90, 2)])
    reread.mark(ln, ["שלום", "על"])
    assert [w[5] for w in ln["words"]] == [None, None, None]
    assert reread.lines_to_read(_segs(ln)) == []            # and it is not read a third time
    assert [w["other"] for w in L.line_words(ln)] == [None, None, None]


def test_a_word_read_in_two_pieces_or_joined_is_the_same_word():
    ln = _line([('חז"ל', 96, 11), ("אומרים", 95, 1), ("על", 90, 1), ("פי", 90, 1)])
    reread.mark(ln, ["חז", "ל", "אומרים", "עלפי"])
    assert [w[5] for w in ln["words"]] == [0, 0, 0, 0]


def test_second_reading_moves_the_doubt():
    lex = lexicon.load()
    if not doubt.trained(True, lex):
        return
    ws = [{"text": "אמר", "x0": 400, "x1": 440, "conf": 93}, {"text": "רבי", "x0": 350, "x1": 390, "conf": 72},
          {"text": "יהודה", "x0": 280, "x1": 340, "conf": 94}]
    plain = doubt.line({}, ws, lex, True, 92.0)
    other = doubt.line({}, [dict(w, other=1) for w in ws], lex, True, 92.0)
    same = doubt.line({}, [dict(w, other=0) for w in ws], lex, True, 92.0)
    assert all(o > p > s for o, p, s in zip(other, plain, same) if p > 0.5)
    assert other[1] > plain[1] > same[1]
    # a line reader's rule does not use it (its lines are not read again)
    line_rule = doubt.line({"ocr": "DictaRashi"}, ws, lex, True, 92.0)
    assert doubt.line({"ocr": "DictaRashi"}, [dict(w, other=1) for w in ws], lex, True, 92.0) == line_rule


def test_a_rule_stored_before_the_feature_still_scores(monkeypatch):
    lex = lexicon.load()
    if not doubt.trained(True, lex):
        return
    old = copy.deepcopy(doubt.model())
    old["page"]["w"] = old["page"]["w"][:25]
    ws = [{"text": "אמר", "x0": 400, "x1": 440, "conf": 93}, {"text": "רבי", "x0": 350, "x1": 390, "conf": 72}]
    now = doubt.line({}, ws, lex, True, 92.0)
    monkeypatch.setattr(doubt, "model", lambda: old)
    assert doubt.line({}, ws, lex, True, 92.0) == now
    assert doubt.line({}, [dict(w, other=1) for w in ws], lex, True, 92.0) == now


def test_annotate_keeps_the_mark_and_old_layouts_load():
    ln = _line([("אמר", 95, 0), ("רכי", 70, 12)])
    reread.mark(ln, ["אמר", "רבי"])
    old = _line([("אמר", 95, 0), ("רכי", 70, 12)])
    old["words"] = [w[:4] for w in old["words"]]          # a layout of round 6: four items a word
    segs = _segs(ln, old)
    doubt.annotate(segs, True)
    assert [len(w) for w in ln["words"]] == [6, 6] and [w[5] for w in ln["words"]] == [0, 1]
    assert [len(w) for w in old["words"]] == [5, 5]
    assert [w["other"] for w in L.line_words(old)] == [None, None]
    if doubt.trained(True, lexicon.load()):
        assert ln["words"][1][4] > old["words"][1][4]      # the same word, read otherwise the second time


def test_apply_reads_the_doubted_lines_once_and_changes_no_text(monkeypatch):
    from sefer_ocr import rashi
    if not doubt.trained(True, lexicon.load()):
        return
    doubted = _line([("אמר", 95, 0), ("רכי", 70, 12)])
    sure = _line([("אמר", 95, 0), ("רבי", 96, 1)])
    segs = _segs(doubted, sure)
    before = copy.deepcopy(segs)
    calls = []

    def fake(im, lines, tessdata, workers=None, model=None):
        calls.append((list(lines), workers, model))
        return [[(90.0, [(c, []) for c in "אמר"]), (88.0, [(c, []) for c in "רבי"])] for _ in lines]
    monkeypatch.setattr(rashi, "_read_raw", fake)
    assert reread.apply(None, segs, "heb_rivok") == 1
    assert calls[0][0] == [doubted] and calls[0][1] == 1 and calls[0][2] == "heb_rivok"
    assert [w[5] for w in doubted["words"]] == [0, 1]
    assert doubted["text"] == before[0]["lines"][0]["text"] and [w[0] for w in doubted["words"]] == ["אמר", "רכי"]
    assert all(len(w) == 5 for w in sure["words"])
    # a second run has nothing left to read; switched off, nothing is read at all
    assert reread.apply(None, segs, "heb_rivok") == 0 and len(calls) == 1
    monkeypatch.setattr(reread, "ON", False)
    assert reread.apply(None, copy.deepcopy(before), "heb_rivok") == 0 and len(calls) == 1
    # not Hebrew: no trained rule, nothing read
    monkeypatch.setattr(reread, "ON", True)
    assert reread.apply(None, copy.deepcopy(before), "eng", hebrew=False) == 0 and len(calls) == 1
