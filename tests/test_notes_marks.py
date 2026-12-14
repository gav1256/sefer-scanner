"""Markers set in a word's box, the notes of a page and the markers they
call for (marks.place, note_numbers, second_look, link, read_note_digits),
and quote marks put back from their ink (quotes.py)."""
import numpy as np

from sefer_ocr import lexicon
from sefer_ocr import marks as M
from sefer_ocr import quotes as Q


def _lex(monkeypatch, words):
    monkeypatch.setattr(lexicon, "load", lambda path=None: {w: 50 for w in words})


def test_marker_read_into_its_word_goes_after_the_word(monkeypatch):
    _lex(monkeypatch, ["הזמן", "עד", "אשר", "כלום", "הלב", "שלא", "הם"])
    # the page reader took the raised כח after הזמן for a quote mark: one wide box for both
    line = {"bbox": [100, 0, 500, 40], "text": 'עד הזמן" אשר',
            "_wb": [[440, 0, 500, 40], [250, 0, 420, 40], [100, 0, 230, 40]]}
    M.place(line, [{"kind": "sup", "bbox": [250, 0, 280, 14]}], ["כח"], "rtl")
    assert line["text"] == "עד הזמן כח אשר" and line["marks"][0]["word"] == 2
    assert line["_wb"][2] == [250, 0, 280, 14]
    # the marker's letters read as yods on the word; the comma stays with the sentence
    line = {"bbox": [100, 0, 500, 40], "text": 'לי כלוםי", אשר',
            "_wb": [[440, 0, 500, 40], [250, 0, 420, 40], [100, 0, 230, 40]]}
    M.place(line, [{"kind": "sup", "bbox": [262, 0, 290, 14]}], ["נא"], "rtl")
    assert line["text"] == "לי כלום נא, אשר"
    # a word that could be read as a numeral (שלא) is a word when its box holds more than the marker
    line = {"bbox": [100, 0, 500, 40], "text": 'בזמן שלא" יוכל',
            "_wb": [[420, 0, 500, 40], [260, 0, 400, 40], [100, 0, 240, 40]]}
    M.place(line, [{"kind": "sup", "bbox": [260, 0, 290, 14]}], ["כא"], "rtl")
    assert line["text"] == "בזמן שלא כא יוכל"
    # left out of the text but inside the word's box
    line = {"bbox": [100, 0, 500, 40], "text": "אשר הם עתה",
            "_wb": [[420, 0, 500, 40], [260, 0, 400, 40], [100, 0, 240, 40]]}
    M.place(line, [{"kind": "sup", "bbox": [262, 0, 290, 14]}], ["כו"], "rtl")
    assert line["text"] == "אשר הם כו עתה"
    # a second marker in a line that has one: the first keeps its place in the count
    M.place(line, [{"kind": "sup", "bbox": [425, 0, 445, 14]}], ["כה"], "rtl")
    assert line["text"] == "אשר כה הם כו עתה" and [(m["text"], m["word"]) for m in line["marks"]] == [("כה", 1), ("כו", 3)]


def _seg(i, lines, role=None, stream="0:0"):
    sg = {"id": f"s{i}", "kind": "text", "stream": stream, "bbox": [0, 0, 1, 1], "text": "",
          "lines": [{"bbox": [100, y, 900, y + 40], "text": t, "height": 40, "body": 20} for y, t in lines]}
    if role:
        sg["role"] = role
    return sg


def test_notes_of_a_page_and_their_markers():
    main = _seg(1, [(100, "דבר ראשון יב ועוד"), (150, "דבר שני יג ועוד"), (200, "שורה בלי סימן")])
    main["lines"][0]["marks"] = [{"kind": "sup", "text": "יב", "bbox": [500, 100, 520, 112], "word": 2}]
    main["lines"][1]["marks"] = [{"kind": "sup", "text": "יג", "bbox": [500, 150, 520, 162], "word": 2}]
    notes = _seg(2, [(600, "יב. הערה ראשונה"), (650, "המשך ההערה"), (700, "יג. הערה שניה"), (750, "טו. הערה רביעית")],
                 stream="0:n")
    got = M.note_numbers([main, notes])
    assert [(n["n"], n["line"]) for n in got] == [(12, 0), (13, 2), (15, 3)]
    assert M.link([main, notes], got) == 2
    assert [ln.get("note") for ln in notes["lines"]] == [12, None, 13, 15]
    assert main["lines"][0]["marks"][0]["note"] == 12
    # a numbered list with no marker calling it is not notes
    lst = _seg(3, [(100, "א. סעיף ראשון"), (150, "ב. סעיף שני"), (200, "ג. סעיף שלישי")])
    plain = _seg(4, [(300, "טקסט בלי סימנים כלל")])
    assert M.link([lst, plain]) == 0 and "note" not in lst["lines"][0]
    assert M.second_look(np.zeros((900, 1000), np.uint8), [lst, plain], lambda boxes: [""] * len(boxes)) == 0
    # ... a reference in brackets and a lone numbered line are not a run
    assert M.note_numbers([_seg(5, [(100, "(כתובות יז.) אמרו"), (150, "ש. מילה")])]) == []


def test_second_look_takes_the_group_that_reads_as_the_missing_number(monkeypatch):
    _lex(monkeypatch, [])
    main = _seg(1, [(100, "דבר ראשון יב ועוד"), (150, "דבר שני בלי סימן"), (200, "דבר שלישי יד ועוד")])
    main["lines"][0]["marks"] = [{"kind": "sup", "text": "יב", "bbox": [500, 100, 520, 112], "word": 2}]
    main["lines"][2]["marks"] = [{"kind": "sup", "text": "יד", "bbox": [500, 200, 520, 212], "word": 2}]
    notes = _seg(2, [(600, "יב. הערה"), (650, "יג. הערה"), (700, "יד. הערה")], stream="0:n")
    cand = {150: [{"kind": "sup", "bbox": [700, 150, 722, 162], "band": [160, 185]},
                  {"kind": "sup", "bbox": [300, 150, 322, 162], "band": [160, 185]}]}
    monkeypatch.setattr(M, "find", lambda ink, bbox, body, loose=False: [dict(f) for f in cand.get(bbox[1], [])])
    reads = {700: "יו", 300: "יג"}
    n = M.second_look(None, [main, notes], lambda boxes: [reads[b[0]] for b in boxes])
    assert n == 1
    (m,) = main["lines"][1]["marks"]
    assert m["text"] == "יג" and m["how"] == "notes" and m["bbox"][0] == 300
    # nothing reads as the number: nothing is taken (a count of groups is not enough)
    del main["lines"][1]["marks"]
    main["lines"][1]["text"] = "דבר שני בלי סימן"
    reads[300] = "יד"
    assert M.second_look(None, [main, notes], lambda boxes: [reads[b[0]] for b in boxes]) == 0


def test_note_numbers_in_digits_are_read_again():
    main = _seg(1, [(100, "text one 56 more")])
    main["lines"][0]["marks"] = [{"kind": "sup", "text": "56", "bbox": [500, 100, 520, 112], "word": 2}]
    notes = _seg(2, [(600, "אצ. הערה ראשונה"), (650, "דצ. הערה שניה"), (700, "המשך. של הערה")], role="footnote", stream="0:n")
    for ln in notes["lines"]:
        ln["_wb"] = [[800, ln["bbox"][1], 860, ln["bbox"][3]], [600, 0, 700, 1], [400, 0, 500, 1]]
    reads = {600: "56", 650: "57.", 700: "המשך"}
    assert M.read_note_digits([main, notes], lambda boxes: [reads[b[1]] for b in boxes]) == 2
    assert [ln["text"].split()[0] for ln in notes["lines"]] == ["56.", "57.", "המשך."]


# ---- quote marks from their ink

def _ink_line(blobs):
    """A line of letter-high blocks (band rows 20-50) with small blobs hung at the top."""
    ink = np.zeros((70, 700), np.uint8)
    for x in range(40, 660, 60):
        ink[20:50, x:x + 28] = 255
    for x, w, h in blobs:
        ink[18:18 + h, x:x + w] = 255
    return ink


def test_top_marks_tell_strokes_pairs_and_yods():
    # a quote stroke, a gershayim run together, a yod (taller, lower)
    tops, bh = Q.top_marks(_ink_line([(30, 6, 12), (76, 6, 12), (134, 14, 11), (194, 13, 18)])[:, :], [0, 10, 700, 55])
    assert bh == 30.0 and len(tops) == 4
    kinds = [Q._kind(c, Q.YOD) for c in tops]
    assert kinds == ["quote", "quote", "pair", "yod"]


def test_lost_marks_are_put_back_where_their_ink_is():
    bh = 30.0
    stroke = {"h": 0.4, "w": 0.2, "bottom": 0.35, "pair": False}
    pair = {"h": 0.37, "w": 0.48, "bottom": 0.4, "pair": True}
    yod = {"h": 0.58, "w": 0.45, "bottom": 0.56, "pair": False}

    def word(text, tops, x0=200, x1=320):
        return {"text": text, "x0": x0, "x1": x1, "tops": tops}
    # an opening quote at the word's start (its right end)
    assert Q._mend("שהשמחה", word("שהשמחה", [{**stroke, "x0": 312, "x1": 318}]), bh, Q.YOD) == "'שהשמחה"
    # a closing one, before the stop
    assert Q._mend("ראשונה.", word("ראשונה.", [{**stroke, "x0": 212, "x1": 218}]), bh, Q.YOD) == "ראשונה'."
    # gershayim before the last letter
    assert Q._mend("הרעב", word("הרעב", [{**pair, "x0": 224, "x1": 238}], 200, 300), bh, Q.YOD) == 'הרע"ב'
    # the word's own yods, a mark it already has, the upper dot of a colon: nothing lost
    assert Q._mend("הרי", word("הרי", [{**yod, "x0": 205, "x1": 218}]), bh, Q.YOD) is None
    assert Q._mend("במעונו'", word("במעונו'", [{**stroke, "x0": 204, "x1": 210}]), bh, Q.YOD) is None
    assert Q._mend("אומרות:", word("אומרות:", [{**stroke, "x0": 201, "x1": 207}]), bh, Q.YOD) is None
    # a blob shaped like a yod where the text has none is a letter misread, not a mark
    assert Q._mend("שהשמחה", word("שהשמחה", [{**yod, "x0": 306, "x1": 319}]), bh, Q.YOD) is None
    # a pair in the middle of a long word: not where gershayim stand
    assert Q._mend("שהשמחה", word("שהשמחה", [{**pair, "x0": 262, "x1": 276}]), bh, Q.YOD) is None


def test_quotes_apply_leaves_pointed_and_rashi_lines_alone():
    ink = _ink_line([(30, 6, 12)])
    ws = [["אבגדה", 640, 668, 90]]
    pointed = {"bbox": [0, 10, 700, 55], "text": "אָבגדה", "_w0": ws}
    rashi = {"bbox": [0, 10, 700, 55], "text": "אבגדה", "ocr": "DictaRashi", "_w0": ws}
    segs = [{"kind": "text", "lines": [pointed, rashi], "text": ""}]
    assert Q.apply(ink, segs) == 0 and "quotes" not in pointed and "quotes" not in rashi
