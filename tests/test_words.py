"""Words OCR read, kept with each line of the layout ("words"): where each
stands and how surely it was read; single unclear words; one-word fixes."""
import json

from PIL import Image

from sefer_ocr import layout as L
from sefer_ocr import rescan as R
from sefer_ocr import second
from sefer_ocr.cli import main

from .conftest import make_page, needs_tesseract


def _line(text, confs, y=100, x0=100, step=60):
    toks = text.split()
    words = [[t, x0 + step * i, x0 + step * i + 50, c] for i, (t, c) in enumerate(zip(toks, confs))]
    return {"bbox": [x0, y, x0 + step * len(toks), y + 40], "text": text,
            "conf": round(sum(confs) / len(confs), 1), "height": 40, "body": 20, "words": words}


def test_line_words_pairs_the_text_with_what_ocr_read():
    ln = _line("the priests entered from east", [95, 96, 30, 94, 97])
    ws = L.line_words(ln)
    assert [w["conf"] for w in ws] == [95, 96, 30, 94, 97]
    assert L.word_box(ln, ws[2]) == [220, 100, 270, 140]
    # a word changed since (the word list, a second reader): its place is known, OCR's confidence is not its
    ln["text"] = "the priests exited from east"
    ws = L.line_words(ln)
    assert [w["conf"] for w in ws] == [95, 96, None, 94, 97] and ws[2]["x0"] == 220
    # a stop or a bracket put on a word leaves it the same word
    ln["text"] = "the priests, (entered) from east"
    assert [w["conf"] for w in L.line_words(ln)] == [95, 96, 30, 94, 97]
    # a word put in: no place, no confidence; the others keep theirs
    ln["text"] = "the high priests entered from east"
    ws = L.line_words(ln)
    assert [w["conf"] for w in ws] == [95, None, 96, 30, 94, 97] and ws[1]["x0"] is None
    assert L.line_words({"bbox": [0, 0, 9, 9], "text": "old layout"}) is None


def test_keep_words_at_the_end_of_the_page_analysis():
    ln = {"bbox": [100, 0, 300, 30], "text": "b c", "_w0": [["a", 10, 60, 90], ["b", 110, 160, 91], ["c", 200, 290, 92]]}
    L.keep_words(ln)
    assert "_w0" not in ln and ln["words"] == [["b", 110, 160, 91], ["c", 200, 290, 92]]
    again = {"bbox": [100, 0, 300, 30], "text": "b c", "ocr": "DictaRashi", "_w0": [["b", 110, 160, 31]]}
    L.keep_words(again)         # read again by another model: the first reader's confidence is not the text's
    assert again["words"] == [["b", 110, 160, None]]
    none = {"bbox": [0, 0, 9, 9], "text": "x"}
    L.keep_words(none)
    assert "words" not in none


def _seg(i, ln):
    return {"id": f"s{i}", "kind": "text", "bbox": list(ln["bbox"]), "text": ln["text"], "stream": "0:0", "lines": [ln]}


def test_one_bad_word_in_a_long_paragraph_is_flagged():
    text = "the priests entered from the east in the morning"
    lines = [_line(text, [95] * 9, y=100 + 50 * k) for k in range(8)]
    lines[5] = _line("the priests entered frorn the east in the morning", [95, 96, 94, 12, 95, 95, 96, 95, 94], y=350)
    sg = {"id": "s1", "kind": "text", "bbox": [100, 100, 640, 490], "text": " ".join(l["text"] for l in lines), "lines": lines}
    assert R._seg_conf(sg) > 90 and not R.unclear_segments([sg], False, None)      # the box as a whole reads well
    got = R.unclear_words([sg], False, None)
    assert [(u["seg"], u["line"], u["word"], u["text"], u["conf"]) for u in got] == [("s1", 5, 3, "frorn", 12)]
    assert got[0]["bbox"] == [280, 350, 330, 390]
    assert R.unclear_words([sg], False, None, skip={"s1"}) == []
    assert R.unclear_words([{**sg, "fixed_by": "typed"}], False, None) == []
    assert R.unclear_words([{**sg, "role": "head"}], False, None) == []


def test_hebrew_word_the_list_lacks_read_less_than_surely():
    lex = {"שלום": 50, "ראוי": 40, "אל": 90, "מחוז": 30, "חפצם": 20}
    ln = _line('שלום דאוי אל מחוז חפצם רש"י קקק', [96, 70, 95, 60, 97, 50, 93])
    got = R.unclear_words([_seg(1, ln)], True, lex)
    # דאוי: unknown and unsure. מחוז: unsure but a word. רש"י: an abbreviation. קקק: unknown but read surely
    assert [u["text"] for u in got] == ["דאוי"]
    assert [u["text"] for u in R.unclear_words([_seg(1, ln)], True, lex, unknown=50)] == []


def test_word_fix_in_a_work_folder_and_its_carry_over(tmp_path):
    work = tmp_path / "work"
    (work / "layout").mkdir(parents=True)
    (work / "pages").mkdir()
    Image.new("RGB", (1000, 1400), "white").save(work / "pages" / "p001.png")
    good = "The priests entered from the east in the morning"
    segs = [_seg(i, _line(good, [93] * 9, y=100 + 60 * i)) for i in range(1, 12)]
    segs.append(_seg(12, _line("The priests entered frorn the east in the morning", [93, 93, 93, 8, 93, 93, 93, 93, 93], y=900)))
    lay = {"image": "p001.png", "size": [1000, 1400], "segments": segs, "direction": "ltr", "gutter": None,
           "streams": [{"id": "0:0", "page": 0}], "source": "p001.png"}
    lp = work / "layout" / "p001.json"
    lp.write_text(json.dumps(lay))
    rep = R.check(work)
    assert not [e for e in rep["rescan"] if e["action"] == "unclear"]       # the list the app reads is as before
    (u,) = rep["unclear_words"]
    assert (u["seg"], u["line"], u["word"], u["text"]) == ("s12", 0, 3, "frorn") and u["where"]["key"] == "p001"
    assert (work / u["crop"]).exists()
    R.set_word(work, "p001", u["seg"], u["line"], u["word"], "from", "typed")
    old = json.loads(lp.read_text())
    sg = old["segments"][-1]
    assert sg["text"] == good and "fixed_by" not in sg
    assert sg["lines"][0]["ocr_text"].split()[3] == "frorn"
    assert sg["lines"][0]["word_fixes"] == [{"x0": 280, "x1": 330, "text": "from", "was": "frorn", "by": "typed"}]
    assert R.check(work)["unclear_words"] == []
    # "it is right as read" also settles it
    lp.write_text(json.dumps(lay))
    R.set_word(work, "p001", "s12", 0, 3, "frorn", "typed")
    assert R.check(work)["unclear_words"] == []
    # the page is read again (the reader tuned to the book): the word typed goes to the same place
    lp.write_text(json.dumps(lay))
    assert R.carry_fixes(old, lp) == 1
    new = json.loads(lp.read_text())["segments"][-1]
    assert new["text"] == good and new["lines"][0]["word_fixes"][0]["by"] == "typed"
    assert R.check(work)["unclear_words"] == []


LEX = {"שלום": 500, "ראוי": 300, "אל": 900, "מחוז": 200, "להגיע": 400, "להניע": 40}


def test_second_reader_looks_at_a_sure_line_with_one_unsure_word():
    words = [{"s": "להגיע", "p": 0.98}, {"s": "אל", "p": 1.0}, {"s": "מחוז", "p": 1.0}]
    ln = _line("להניע אל מחוז", [40, 99, 99])
    ln["conf"] = 92.0
    assert second.doubtful(ln, LEX)
    assert not second.doubtful({**ln, "words": [[w[0], w[1], w[2], 95] for w in ln["words"]]}, LEX)
    assert not second.doubtful({k: v for k, v in ln.items() if k != "words"}, LEX)
    # both are words: on the line's confidence the engine's stays, on its own word's it gives way
    assert second.merge("להניע אל מחוז", 92, words, LEX)[1] == 0
    assert second.merge("להניע אל מחוז", 92, words, LEX, [40, 99, 99]) == ("להגיע אל מחוז", 1)
    # the unsure word is another one: nothing changes
    assert second.merge("להניע אל מחוז", 92, words, LEX, [99, 99, 40])[1] == 0
    # confidences that do not fit the text are not used
    assert second.merge("להניע אל מחוז", 92, words, LEX, [40, 99])[1] == 0


@needs_tesseract
def test_extract_keeps_words_with_each_line(tmp_path):
    p = tmp_path / "page_001.png"
    make_page(p, 1)
    work = tmp_path / "work"
    main(["extract", str(p), "-o", str(work), "--rashi", "off"])
    raw = (work / "layout" / "page_001.json").read_text()
    assert "_w0" not in raw and "_wb" not in raw
    lines = [ln for s in json.loads(raw)["segments"] if s["kind"] == "text" for ln in s["lines"]]
    with_words = [ln for ln in lines if ln.get("words")]
    assert len(with_words) >= 0.9 * len(lines)
    for ln in with_words:
        ws = L.line_words(ln)
        assert len(ws) == len(ln["text"].split())
        known = [w for w in ws if w["x0"] is not None]
        assert len(known) >= 0.8 * len(ws)
        assert all(ln["bbox"][0] - 3 <= w["x0"] < w["x1"] <= ln["bbox"][2] + 3 for w in known)
        assert [w["x0"] for w in known] == sorted(w["x0"] for w in known)      # left to right, in text order
        assert all(w["conf"] is None or 0 <= w["conf"] <= 100 for w in ws)
