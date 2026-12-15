"""Round 7: markers that touch their word (marks.find_raised), stray markers
put back into the text (marks.unplace, stray, drop_stray), and notes filed
in the main text moved to the footnotes by their numbers (elements.note_roles)."""
import json

import numpy as np

from sefer_ocr import elements as EL
from sefer_ocr import lexicon
from sefer_ocr import marks as M


def _lex(monkeypatch, words):
    monkeypatch.setattr(lexicon, "load", lambda path=None: {w: 50 for w in words})


def _line_ink(marker_cols=None, neck=False, yod=False):
    """A line of block letters (rows 40-64) on a 100 x 400 strip; a raised
    marker (rows 30-46) touching the letter before it; the neck of a lamed;
    a yod hanging from the top of the band."""
    ink = np.zeros((100, 400), np.uint8)
    for x in range(20, 380, 30):
        if 180 <= x < 240:
            continue
        ink[40:64, x:x + 20] = 255
    if marker_cols:
        a, b = marker_cols
        ink[30:46, a:b] = 255
        ink[40:46, b:b + 12] = 255         # joined to the letter beside it
        ink[40:64, b + 2:b + 22] = 255
    if neck:
        ink[26:42, 20:24] = 255             # thin, above its own letter's corner
        ink[40:64, 20:24] = 0
        ink[40:50, 20:24] = 255
    if yod:
        ink[40:52, 186:194] = 255
    return ink


def test_a_marker_joined_to_its_word_is_found_by_where_its_ink_stands():
    box = [0, 36, 400, 68]
    ink = _line_ink(marker_cols=(190, 206))
    assert M.find(ink, box, 20) == []                          # one blob with the letter: no white round it
    (f,) = M.find_raised(ink, box, 20)
    assert f["kind"] == "sup" and abs(f["bbox"][0] - 190) <= 1 and abs(f["bbox"][2] - 206) <= 3
    assert f["bbox"][1] == 30
    # the neck of a lamed and a yod are not markers
    assert M.find_raised(_line_ink(neck=True, yod=True), box, 20) == []
    assert M.find_raised(None, box, 20) == []


def test_unplace_puts_the_line_back(monkeypatch):
    _lex(monkeypatch, ["הזמן", "עד", "אשר", "הם", "עתה"])
    # cut from a word: the word gets its ending back
    line = {"bbox": [100, 0, 500, 40], "text": 'עד הזמן", אשר',
            "_wb": [[440, 0, 500, 40], [250, 0, 420, 40], [100, 0, 230, 40]], "quotes": [[2, "x"]]}
    M.place(line, [{"kind": "sup", "bbox": [250, 0, 280, 14]}], ["כח"], "rtl")
    assert line["text"] == "עד הזמן כח, אשר" and line["quotes"] == [[2, "x"]]
    line["quotes"] = [[3, "x"]]             # (the quote pass runs after the markers: it counts them)
    assert M.unplace(line, line["marks"][0]) and line["text"] == 'עד הזמן", אשר'
    assert "marks" not in line and line["quotes"] == [[2, "x"]]
    # put in as a token of its own: it goes; the other mark's word number follows
    line = {"bbox": [100, 0, 500, 40], "text": "אשר הם עתה",
            "_wb": [[420, 0, 500, 40], [260, 0, 400, 40], [100, 0, 240, 40]]}
    M.place(line, [{"kind": "sup", "bbox": [262, 0, 290, 14]}], ["כו"], "rtl")
    M.place(line, [{"kind": "sup", "bbox": [425, 0, 445, 14]}], ["כה"], "rtl")
    assert line["text"] == "אשר כה הם כו עתה"
    first = next(m for m in line["marks"] if m["text"] == "כה")
    assert M.unplace(line, first) and line["text"] == "אשר הם כו עתה"
    assert [(m["text"], m["word"]) for m in line["marks"]] == [("כו", 2)]
    # a token read as a marker: the token as OCR read it comes back
    line = {"bbox": [100, 0, 500, 40], "text": "והנה ?י' הוא"}
    M.place(line, [{"kind": "sup", "bbox": [240, 0, 300, 14]}], ["רי"], "rtl")
    assert line["text"] == "והנה רי הוא" and M.unplace(line, line["marks"][0]) and line["text"] == "והנה ?י' הוא"
    # a mark of a layout made before this (no "was"), or text changed since: left alone
    old = {"text": "א רי ב", "marks": [{"kind": "sup", "text": "רי", "bbox": [0, 0, 1, 1], "word": 1}]}
    assert not M.unplace(old, old["marks"][0]) and old["text"] == "א רי ב"
    line = {"text": "א שונה ב", "marks": [{"kind": "sup", "text": "רי", "bbox": [0, 0, 1, 1], "word": 1, "was": None}]}
    assert not M.unplace(line, line["marks"][0])


def _page(lines, notes=()):
    """One page: a main box of text lines (text, [(marker, word)]) and a footnote box."""
    main = {"id": "s1", "kind": "text", "stream": "0:0", "role": "", "lines": []}
    for k, (text, ms) in enumerate(lines):
        ln = {"bbox": [100, 100 + 40 * k, 900, 130 + 40 * k], "text": text}
        if ms:
            ln["marks"] = [{"kind": "sup", "text": t, "bbox": [0, 0, 1, 1], "word": w, "was": None} for t, w in ms]
        main["lines"].append(ln)
    main["text"] = " ".join(ln["text"] for ln in main["lines"])
    segs = [main]
    if notes:
        segs.append({"id": "s2", "kind": "text", "stream": "0:n", "role": "footnote", "text": "",
                     "lines": [{"bbox": [100, 900 + 30 * k, 900, 925 + 30 * k], "text": t} for k, t in enumerate(notes)]})
    return segs


def test_a_lone_marker_no_note_opens_with_is_stray():
    pages = [
        _page([("והנה רי הוא אמר", [("רי", 1)])]),                                 # a word read as a marker
        _page([("דבר ראשון יב ועוד", [("יב", 2)])], ["יא. הערה", "יב. הערה שניה"]),   # its note is on the page
        _page([("דבר אחר טו כאן", [("טו", 2)])]),                                  # its note is on the next page
        _page([("סוף", [])], ["יד. הערה", "טו. הערה"]),
        _page([("שני יז סימנים יח כאן", [("יז", 1), ("יח", 3)])]),                    # a run on the page
        _page([("עוד של דבר", [("של", 1)])]),
        _page([("האחרון כג כאן", [("כג", 1)])]),                                   # the last page given: not judged
    ]
    out = M.stray([p for p in pages])
    assert [[m["text"] for m in ms] for ms in out] == [["רי"], [], [], [], [], ["של"], []]
    assert M.drop_stray(pages) == [1, 0, 0, 0, 0, 1, 0]
    assert pages[0][0]["text"] == "והנה הוא אמר" and "marks" not in pages[0][0]["lines"][0]
    assert pages[5][0]["text"] == "עוד דבר" and pages[2][0]["text"] == "דבר אחר טו כאן"


def test_lone_markers_that_run_through_the_book_stay():
    # endnotes: one marker every few pages, rising, their notes elsewhere
    nums = ["יא", "יג", "טז", "יח", "כא"]
    pages = []
    for n in nums:
        pages.append(_page([(f"דבר {n} כאן", [(n, 1)])]))
        pages.append(_page([("בלי סימן", [])]))
    pages.insert(5, _page([("מילה של כאן", [("של", 1)])]))
    pages.append(_page([("סוף", [])]))
    out = M.stray(pages)
    assert [m["text"] for ms in out for m in ms] == ["של"]


def test_a_typed_box_keeps_its_marker():
    pages = [_page([("והנה רי הוא", [("רי", 1)])]), _page([("סוף", [])])]
    pages[0][0]["fixed_by"] = "typed"
    assert M.drop_stray(pages) == [0, 0] and pages[0][0]["lines"][0]["text"] == "והנה רי הוא"


def test_drop_stray_layouts_rewrites_only_changed_files(tmp_path):
    a = {"extractor": 3, "marks": 1, "segments": _page([("והנה רי הוא אמר", [("רי", 1)])])}
    b = {"extractor": 3, "marks": 0, "segments": _page([("סוף", [])])}
    (tmp_path / "p001.json").write_text(json.dumps(a), encoding="utf-8")
    (tmp_path / "p002.json").write_text(json.dumps(b), encoding="utf-8")
    before = (tmp_path / "p002.json").read_text(encoding="utf-8")
    assert M.drop_stray_layouts([tmp_path / "p002.json", tmp_path / "p001.json"]) == 1
    lay = json.loads((tmp_path / "p001.json").read_text(encoding="utf-8"))
    assert lay["marks"] == 0 and lay["segments"][0]["text"] == "והנה הוא אמר"
    assert (tmp_path / "p002.json").read_text(encoding="utf-8") == before
    assert M.drop_stray_layouts([tmp_path / "p001.json", tmp_path / "p002.json"]) == 0


def test_a_raised_number_opening_its_own_note_is_not_a_call():
    # a seif number set raised at the head of its line: a numbered list, not notes with markers
    segs = [{"id": "s1", "kind": "text", "stream": "0:0", "role": "", "lines": [
        {"bbox": [100, 100, 900, 130], "text": "י. דין ראשון", "marks": [{"kind": "sup", "text": "י", "bbox": [0, 0, 1, 1], "word": 0}]},
        {"bbox": [100, 140, 900, 170], "text": "יא. דין שני", "marks": [{"kind": "sup", "text": "יא", "bbox": [0, 0, 1, 1], "word": 0}]}]}]
    assert M.link(segs) == 0 and not any("note" in ln for ln in segs[0]["lines"])


def _notes_layout(note_body=10, heading=False):
    """Full-width text with markers יב, יג; under it two columns of notes that the layout filed in the main text."""
    def seg(i, box, lines, role=""):
        return {"id": f"s{i}", "kind": "text", "stream": "0:0", "role": role, "para": f"p{i}", "bbox": box, "lines": lines,
                "text": " ".join(ln["text"] for ln in lines)}

    def ln(box, text, body, **kw):
        return {"bbox": box, "text": text, "height": box[3] - box[1], "body": body, **kw}
    mark = lambda t, w, n: {"kind": "sup", "text": t, "bbox": [0, 0, 1, 1], "word": w, "note": n}
    segs = [
        seg(1, [100, 100, 1100, 180], [ln([100, 100, 1100, 136], "דבר ראשון יב ועוד דבר יג כאן", 14,
                                           marks=[mark("יב", 2, 12), mark("יג", 5, 13)]),
                                        ln([100, 144, 1100, 180], "ועוד שורה של הטקסט", 14)]),
        seg(2, [620, 300, 1100, 330], [ln([620, 300, 1100, 330], "סוף ההערה מן העמוד הקודם", note_body)]),
        seg(3, [620, 340, 1100, 370], [ln([620, 340, 1100, 370], "יב. הערה ראשונה", note_body, note=12)],
            "heading" if heading else ""),
        seg(4, [100, 300, 580, 330], [ln([100, 300, 580, 330], "יג. הערה שניה", note_body, note=13)]),
        seg(5, [560, 20, 640, 40], [ln([560, 20, 640, 40], "ראש העמוד", 10)], "head"),
    ]
    segs[4]["stream"] = "0:h"
    paras = [{"id": f"p{i}", "stream": sg["stream"], "segs": [sg["id"]], "heading": False, "starts_fresh": True,
              "open_end": False} for i, sg in enumerate(segs, 1)]
    streams = [{"id": "0:0", "page": 0, "level": 0, "lane": "", "band": 0, "label": "main text", "size": 14.0,
                "pitch": 40.0, "paragraphs": ["p1", "p2", "p3", "p4"]},
               {"id": "0:h", "page": 0, "level": -1, "lane": "", "size": 0.0, "pitch": 0.0, "label": "running head",
                "paragraphs": ["p5"]}]
    return {"segments": segs, "paragraphs": paras, "streams": streams}


def test_notes_filed_in_the_main_text_go_to_the_footnotes():
    lay = _notes_layout()
    assert EL.note_roles(lay) == 3
    role = {s["id"]: (s["role"], s["stream"]) for s in lay["segments"]}
    assert role["s1"] == ("", "0:0") and role["s5"] == ("head", "0:h")
    assert role["s2"] == role["s3"] == role["s4"] == ("footnote", "0:n")      # also the end of the note from the page before
    streams = {st["id"]: st for st in lay["streams"]}
    assert streams["0:0"]["paragraphs"] == ["p1"]
    assert streams["0:n"]["paragraphs"] == ["p2", "p3", "p4"]                  # right column first, each from the top
    assert streams["0:n"]["level"] == 9 and len(lay["streams"]) == 3
    assert all(p["stream"] == "0:n" for p in lay["paragraphs"] if p["id"] in ("p2", "p3", "p4"))
    assert EL.note_roles(lay) == 0                                             # nothing left to move


def test_a_numbered_list_in_the_text_is_not_moved():
    # the "notes" are in the same type as the lines their markers stand in: seifim, not notes
    lay = _notes_layout(note_body=14)
    assert EL.note_roles(lay) == 0 and all(s["role"] in ("", "head") for s in lay["segments"])
    # no marker calls a note
    lay = _notes_layout()
    for m in lay["segments"][0]["lines"][0]["marks"]:
        del m["note"]
    assert EL.note_roles(lay) == 0


def test_a_note_box_among_the_footnotes_joins_their_stream():
    lay = _notes_layout(note_body=14, heading=True)       # taken for a heading: its type measured large
    for i in (1, 3):                                       # the other note boxes were found as footnotes
        lay["segments"][i]["role"], lay["segments"][i]["stream"] = "footnote", "0:n"
        lay["paragraphs"][i]["stream"] = "0:n"
    lay["streams"][0]["paragraphs"] = ["p1", "p3"]
    lay["streams"].append({"id": "0:n", "page": 0, "level": 9, "lane": "", "band": 0, "label": "footnotes", "size": 0.0,
                           "pitch": 0.0, "paragraphs": ["p2", "p4"]})
    assert EL.note_roles(lay) == 1
    assert lay["segments"][2]["role"] == "footnote" and len(lay["streams"]) == 3
    assert next(st for st in lay["streams"] if st["id"] == "0:n")["paragraphs"] == ["p2", "p3", "p4"]
    assert next(st for st in lay["streams"] if st["id"] == "0:0")["paragraphs"] == ["p1"]
