"""Note markers (marks.py) and page elements (elements.py) on small
synthetic pages: blobs stand in for letters."""
import numpy as np

from sefer_ocr import elements as E
from sefer_ocr import marks as M


def test_numerals_and_values():
    assert M.numeral(187) == "קפז"
    assert M.numeral(15) == "טו" and M.numeral(16) == "טז"
    assert M.numeral(436) == "תלו"
    assert M.value("קפז") == 187 and M.value("קנד") == 154
    assert M.value("12") == 12
    for bad in ("יי", "לר", "מי", "בסוף"):
        assert M.value(bad) is None


def test_sequence_corrects_and_drops():
    got = M.sequence(["קפד", "קפה", "קפו", "פז", "קפח", "פט", "קצב", "ייה", "ר", "בסוף"])
    assert got[:7] == ["קפד", "קפה", "קפו", "קפז", "קפח", "קפט", "קצב"]
    assert got[7:] == [None, None, None]
    assert M.sequence(["קלה", "קלו", "קלז", "ולח", "לס"]) == ["קלה", "קלו", "קלז", "קלח", "קלט"]
    # one marker alone is believed; two that do not run are not markers
    assert M.sequence(["קנד"]) == ["קנד"]
    assert M.sequence(["כו", "עה"]) == [None, None]
    assert M.sequence(["ר"]) == [None]


def _line_page(sup: bool):
    """A line of 'letters' 20 px tall; optionally a raised group of small
    ones after the third word."""
    ink = np.zeros((80, 600), np.uint8)
    x = 20
    for word in range(6):
        for _ in range(4):
            ink[30:50, x:x + 10] = 255
            x += 13
        x += 15
        if sup and word == 2:
            for _ in range(3):
                ink[26:39, x:x + 7] = 255
                x += 9
            x += 15
    return ink


def test_find_raised_group():
    found = M.find(_line_page(True), [10, 25, 590, 55], 20)
    assert len(found) == 1 and found[0]["kind"] == "sup"
    assert M.find(_line_page(False), [10, 25, 590, 55], 20) == []


def test_place_replaces_misread_token():
    line = {"bbox": [0, 0, 300, 20], "text": "אמר מנחם ?י\", הוא",
            "_wb": [[250, 0, 300, 20], [150, 0, 240, 20], [110, 0, 140, 20], [40, 0, 100, 20]]}
    M.place(line, [{"kind": "sup", "bbox": [112, 0, 138, 10]}], ["קנד"], "rtl")
    assert line["text"] == "אמר מנחם קנד, הוא"
    assert line["marks"][0]["word"] == 2 and line["marks"][0]["text"] == "קנד"


def test_page_number_and_words():
    assert E._page_number("148") == "148"
    assert E._page_number("- קנד -") == "קנד"
    assert E._page_number("יו יו") is None


def test_join_initial_uses_the_word_list():
    letter, word, guessed = E.join_initial(None, "ום")
    assert word == "יום" and guessed
    letter, word, guessed = E.join_initial("י", "ום,")
    assert word == "יום," and not guessed


def test_leaders_and_contents():
    W, H = 900, 400
    ink = np.zeros((H, W), np.uint8)
    segs = []
    for k in range(4):
        y = 40 + 60 * k
        ink[y + 14:y + 18, 160:600:12] = 0
        for x in range(160, 600, 12):
            ink[y + 14:y + 18, x:x + 4] = 255      # dots
        ink[y:y + 20, 80:130] = 255                 # the page number
        ink[y:y + 20, 620:860] = 255                # the title
        segs.append({"id": f"s{k + 1}", "kind": "text", "role": "", "stream": "0:0", "para": f"p{k + 1}",
                     "bbox": [620, y, 860, y + 20], "text": f"כותרת {k}",
                     "lines": [{"bbox": [620, y, 860, y + 20], "text": f"כותרת {k}", "conf": 90, "height": 20,
                                "body": 12}]})
    lay = {"segments": segs, "paragraphs": [{"id": f"p{k + 1}", "stream": "0:0", "segs": [f"s{k + 1}"]}
                                           for k in range(4)],
           "streams": [{"id": "0:0", "paragraphs": [f"p{k + 1}" for k in range(4)]}], "direction": "rtl"}
    gray = np.where(ink > 0, 40, 250).astype(np.uint8)
    pg = E.Page(gray, ink, segs)
    assert len(E.leaders(pg)) == 4
    n = E.contents(lay, pg, lambda boxes, what: [str(100 + i) for i in range(len(boxes))])
    assert n == 4
    idx = [s for s in lay["segments"] if s.get("role") == "index"]
    assert [s["page_ref"] for s in idx] == ["100", "101", "102", "103"]
    assert idx[0]["text"] == "כותרת 0"


def test_set_initial(tmp_path):
    import json
    from sefer_ocr import elements as E
    (tmp_path / "layout").mkdir()
    lay = {"direction": "rtl", "segments": [{"id": "s1", "text": "טוב השיחות", "lines": [{"text": "טוב השיחות"}]}],
           "elements": [{"type": "initial", "bbox": [0, 0, 9, 9], "holds": ["s1"], "text": "ט", "guessed": True,
                         "rest": "וב", "word": "טוב"}]}
    (tmp_path / "layout" / "004.json").write_text(json.dumps(lay), encoding="utf-8")
    assert E.set_initial(tmp_path, "004", 0, "?") == ""
    assert E.set_initial(tmp_path, "004", 0, " ר\n") == "רוב"
    out = json.loads((tmp_path / "layout" / "004.json").read_text(encoding="utf-8"))
    assert out["segments"][0]["text"] == "רוב השיחות"
    assert out["elements"][0]["read_by"] == "ai" and "guessed" not in out["elements"][0]
    assert E.initials(tmp_path, write=False)[0]["letter"] == "ר"


def _head_page():
    gray = np.full((600, 1200), 255, np.uint8)
    ink = np.zeros((600, 1200), np.uint8)
    body = [{"id": "s1", "role": "", "bbox": [100, 150, 1100, 500],
             "lines": [{"bbox": [100, 150 + 40 * i, 1100, 180 + 40 * i], "text": "שורה של טקסט רגיל",
                        "conf": 95, "height": 30, "body": 18} for i in range(8)]}]
    return E.Page(gray, ink, body), body


def test_running_head_read_badly_gives_up_its_page_number():
    """A head read as one unsure line ("ז8סדר ..."): its pieces, set far
    apart, are read again on their own, and the digits at its end become
    the page number (Midrash Rabbah p.90)."""
    pg, body = _head_page()
    wb = [[1050, 40, 1090, 70], [800, 40, 860, 70], [740, 40, 790, 70], [300, 40, 400, 70], [240, 40, 290, 70]]
    head = {"id": "s2", "role": "head", "bbox": [240, 40, 1090, 70],
            "lines": [{"bbox": [240, 40, 1090, 70], "text": "ז8סדר לך פרשה לט", "conf": 46, "height": 30,
                       "body": 18, "_wb": wb}]}
    lay = {"segments": body + [head], "direction": "rtl"}

    def read(boxes, what):
        names = {1050: "48", 740: "סדר לך", 240: "פרשה לט"}
        if what == "number":
            return ["48" if b[0] == 1050 else "x" for b in boxes]
        return [names.get(b[0], "") for b in boxes]

    new = []
    E._split_heads(lay, pg, new, read)
    assert head["text"] == "סדר לך"
    assert [(n["role"], n["text"]) for n in new] == [("pageno", "48"), ("head", "פרשה לט")]


def test_hebrew_numeral_beside_digits_is_read_as_the_same_leaf():
    """"95 מח": the Hebrew numeral beside the digits counts the leaf (95 is
    on leaf 48); a reading of ח as ת is put right by it."""
    def read(boxes, what):
        return ["מ"] if what == "letters" else ["מת"]
    assert E._numeral_beside("מ", [0, 0, 40, 30], 95, read) == "מח"
    assert E._numeral_beside("מח", [0, 0, 40, 30], 95, read) == "מח"
    assert E._numeral_beside("מד", [0, 0, 40, 30], 95, lambda b, w: ["מד"]) == "מח"
    assert E._numeral_beside("ל", [0, 0, 40, 30], 95, lambda b, w: ["ל"]) == "ל"


def test_a_word_read_as_digits_at_a_heads_end_is_no_page_number():
    """רשי at the end of a Mikraot Gedolot head: the Latin reader makes
    "34" of it, but the digits-only reading and the line's own disagree."""
    pg, body = _head_page()
    wb = [[1050, 40, 1090, 70], [700, 40, 860, 70], [240, 40, 300, 70]]
    head = {"id": "s2", "role": "head", "bbox": [240, 40, 1090, 70],
            "lines": [{"bbox": [240, 40, 1090, 70], "text": "x בראשית y", "conf": 30, "height": 30,
                       "body": 18, "_wb": wb}]}
    lay = {"segments": body + [head], "direction": "rtl"}

    def read(boxes, what):
        if what == "number":
            return ["226" if b[0] == 1050 else "34" if b[0] == 240 else "x" for b in boxes]
        if what == "digits":
            return ["226" if b[0] == 1050 else "9" for b in boxes]
        return [{1050: "226", 700: "בראשית", 240: "1"}.get(b[0], "") for b in boxes]

    new = []
    E._split_heads(lay, pg, new, read)
    assert [(n["role"], n["text"]) for n in new if n["role"] == "pageno"] == [("pageno", "226")]


def test_a_siman_letter_inside_the_head_row_is_no_page_number():
    """"לבוש הלכות ק"ש" over a Levush page: the lone ק, set apart in the
    middle of the head row, is part of the head, not its page number."""
    pg, body = _head_page()
    pg.W = 4000
    wb = [[2000, 40, 2100, 70], [1500, 40, 1700, 70], [1170, 40, 1230, 70]]
    head = {"id": "s2", "role": "head", "bbox": [1170, 40, 2100, 70],
            "lines": [{"bbox": [1170, 40, 2100, 70], "text": "לבוש הלכות ק", "conf": 85, "height": 30,
                       "body": 18, "_wb": wb}]}
    other = {"id": "s3", "role": "head", "bbox": [660, 40, 920, 70],
             "lines": [{"bbox": [660, 40, 920, 70], "text": "התכלת", "conf": 85, "height": 30, "body": 18}]}
    lay = {"segments": body + [head, other], "direction": "rtl"}
    new = []
    E._split_heads(lay, pg, new, lambda boxes, what: ["ק" if b[0] == 1170 else "" for b in boxes])
    assert not [n for n in new if n["role"] == "pageno"]
