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
    # דאוי: unknown and unsure (and ראוי is a letter away). מחוז: unsure but a word. קקק: unknown but read surely.
    # (רש"י, an abbreviation read at 50: the trained rule doubts it; the word list cannot vouch for it)
    texts = [u["text"] for u in got]
    assert "דאוי" in texts and "מחוז" not in texts and "קקק" not in texts and "שלום" not in texts
    assert max(got, key=lambda u: u["doubt"])["text"] == "דאוי" and all(0 <= u["doubt"] <= 100 for u in got)
    every = {u["text"]: u["doubt"] for u in R.unclear_words([_seg(1, ln)], True, lex, limit=0)}
    assert every["דאוי"] > every['רש"י'] > every["מחוז"] > every["אל"]


def test_doubt_without_a_word_list_goes_by_confidence():
    from sefer_ocr import doubt
    ln = _line("the priests entered frorn the east", [95, 96, 94, 19, 20, 95])
    ws = L.line_words(ln)
    ds = doubt.line(ln, ws, None, False)
    assert ds[3] >= doubt.limit(ln, False, None) > ds[4] > ds[0]         # under 20, as before
    assert [u["text"] for u in R.unclear_words([_seg(1, ln)], False, None)] == ["frorn"]


def test_doubt_is_kept_with_the_stored_words():
    from sefer_ocr import doubt
    lex = {"שלום": 50, "ראוי": 40, "אל": 90, "מחוז": 30, "חפצם": 20}
    ln = _line('שלום דאוי אל מחוז חפצם', [96, 70, 95, 60, 97])
    ln["words"][2][3] = None                    # a word with no confidence has no doubt
    sg = _seg(1, ln)
    assert doubt.annotate([sg], True, lex) == 4
    rows = sg["lines"][0]["words"]
    assert all(len(w) == 5 for w in rows) and rows[2][4] is None and rows[1][4] == max(w[4] or 0 for w in rows)
    assert [w["doubt"] for w in L.line_words(sg["lines"][0])] == [w[4] for w in rows]
    doubt.annotate([sg], True, lex)             # again: still five items a word
    assert all(len(w) == 5 for w in sg["lines"][0]["words"])
    # an old layout (four items a word) reads as before
    old = _line('שלום דאוי אל מחוז חפצם', [96, 70, 95, 60, 97])
    assert [w["doubt"] for w in L.line_words(old)] == [None] * 5


def test_doubt_coefficients_are_bundled_and_fit_the_features():
    from sefer_ocr import doubt
    m = doubt.model()
    assert m and m["names"] == doubt.NAMES
    assert len(m["line"]["w"]) == len(m["page"]["w"]) == len(doubt.NAMES)
    assert 0 < m["limit"]["line"] < 100 and 0 < m["limit"]["page"] < 100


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


# ---- a line reader's own words (DictaRashi, a tuned reader, the Talmud merge)

HOCR = ("<div class='ocr_page' id='p1'>"
        "<span class='ocrx_word' id='w1' title='bbox 300 4 420 60; x_wconf 93'>"
        "<span class='ocrx_cinfo' title='x_bboxes 300 4 360 60; x_conf 99'>א</span>"
        "<span class='ocrx_cinfo' title='x_bboxes 360 4 420 60; x_conf 98'>ב</span></span>"
        "<span class='ocrx_word' id='w2' title='bbox 100 6 260 58; x_wconf 41'>"
        "<span class='ocrx_cinfo' title='x_bboxes 100 6 260 58; x_conf 60'>ג</span></span></div>")


def test_hocr_words_keep_their_boxes():
    from sefer_ocr import combine, lexicon
    (page,) = lexicon.parse_hocr(HOCR)
    assert [(wc, "".join(c for c, _ in chars)) for wc, chars in page] == [(93.0, "אב"), (41.0, "ג")]   # as before
    assert [w.box for w in page] == [(300, 4, 420, 60), (100, 6, 260, 58)]
    ws = combine.words_of(page, None, None)
    assert [(w["s"], w["wc"], w["box"]) for w in ws] == [("אב", 93.0, (300, 4, 420, 60)), ("ג", 41.0, (100, 6, 260, 58))]


def test_line_read_again_keeps_its_readers_words_and_confidences():
    from sefer_ocr import combine, lexicon, rashi
    ws = combine.words_of(lexicon.parse_hocr(HOCR)[0], None, None)
    # the crop of this line starts 2 px left of it and is enlarged twice (body 15 -> 30)
    ln = {"bbox": [1000, 500, 1220, 530], "body": 15.0, "text": "אב ג", "ocr": "DictaRashi",
          "_w0": [["אכ", 1150, 1210, 55], ["נ", 1050, 1130, 60]]}
    rashi._own_words(Image.new("L", (2000, 1000), 255), ln, ws)
    L.keep_words(ln)
    assert ln["words"] == [["אב", 1148, 1208, 93], ["ג", 1048, 1128, 41]] and "_wr" not in ln
    assert [w["conf"] for w in L.line_words(ln)] == [93, 41]
    # a reader that gave no boxes: the first reader's boxes stay, without its confidences (as before)
    old = {"bbox": [1000, 500, 1220, 530], "body": 15.0, "text": "אב ג", "ocr": "DictaRashi",
           "_w0": [["אכ", 1150, 1210, 55]]}
    rashi._own_words(Image.new("L", (2000, 1000), 255), old, [{"s": "אב", "wc": 93.0, "box": None}])
    L.keep_words(old)
    assert old["words"] == [["אכ", 1150, 1210, None]]


def test_merge_of_two_line_readers_says_whose_word_each_is():
    from sefer_ocr import combine
    def w(s, wc):
        return {"s": s, "wc": wc, "cc": [wc] * len(s), "alts": [{c: wc} for c in s], "box": (0, 0, 1, 1)}
    dw, vw = [w("אמר", 95.0), w("רבא", 96.0)], [w("אמר", 90.0), w("רבא", 91.0)]
    out: list = []
    text, taken = combine.merge(dw, vw, 0.0, "", None, lambda t: t, out)
    assert text == "אמר רבא" and taken == 0 and [x["wc"] for x in out] == [95.0, 96.0]


def test_line_readers_words_have_their_own_rule():
    lex = {"שלום": 50, "ראוי": 40, "אל": 90, "מחוז": 30, "חפצם": 20}
    ln = _line('שלום דאוי אל מחוז חפצם רש"י קקק', [96, 70, 95, 60, 97, 50, 93])
    page = {u["text"]: u["doubt"] for u in R.unclear_words([_seg(1, ln)], True, lex, limit=0)}
    ln["ocr"] = "DictaRashi"
    own = {u["text"]: u["doubt"] for u in R.unclear_words([_seg(1, ln)], True, lex, limit=0)}
    # a line reader is right far more often: the same word at the same confidence is doubted less,
    # and its limit is lower
    assert own["דאוי"] < page["דאוי"] and own != page
    assert [u["text"] for u in R.unclear_words([_seg(1, ln)], True, lex)] == ["דאוי"]
    from sefer_ocr import doubt
    assert doubt.limit(ln, True, lex) < doubt.limit({}, True, lex)


def test_a_persons_word_fixes_are_labels_for_the_doubt(tmp_path):
    # round 8: doubt.fix_labels / score_fixes read the fixes kept in the layouts; nothing is written
    from sefer_ocr import doubt
    (tmp_path / "layout").mkdir()
    lines = []
    for k in range(12):
        ln = _line("שלום להניע אל מחוז", [96, 35 + k, 97, 95], y=100 + 40 * k)
        x = {w[0]: w for w in ln["words"]}
        ln["word_fixes"] = [
            {"x0": x["להניע"][1], "x1": x["להניע"][2], "text": "להגיע" if k % 3 else "להניע", "was": "להניע",
             "by": "typed" if k % 3 else "right as read"},
            {"x0": x["מחוז"][1], "x1": x["מחוז"][2], "text": "מחוז", "was": "מחוז", "by": "checked"},
            {"x0": x["אל"][1], "x1": x["אל"][2], "text": "על", "was": "אל", "by": "auto: second reader"},
            {"x0": x["שלום"][1], "x1": x["שלום"][2], "text": "שלום,", "was": "שלום", "by": "typed"}]
        ln["text"] = "שלום, " + ("להגיע" if k % 3 else "להניע") + " על מחוז"
        lines.append(ln)
    lay = {"extractor": 3, "segments": [{"id": "s1", "kind": "text", "text": "", "lines": lines}]}
    lp = tmp_path / "layout" / "p001.json"
    lp.write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
    before = lp.read_bytes()
    labels = doubt.fix_labels(tmp_path)
    # another reader's fix and a fix of a stop only are no labels
    assert len(labels) == 24 and {x["was"] for x in labels} == {"להניע", "מחוז"}
    assert sum(x["wrong"] for x in labels) == 8 and all(x["reader"] == "page" and x["key"] == "p001" for x in labels)
    wrong = [x for x in labels if x["was"] == "להניע"]
    right = [x for x in labels if x["was"] == "מחוז"]
    assert all(x["conf"] < 50 for x in wrong) and min(x["doubt"] for x in wrong) > max(x["doubt"] for x in right)
    sc = doubt.score_fixes(tmp_path)
    assert sc["page"]["labels"] == 24 and sc["page"]["wrong"] == 8 and sc["line"]["labels"] == 0
    assert sc["page"]["listed"][0] <= 12 and sc["page"]["limit"] == 40.0
    assert sc["page"]["auc_doubt"] > 0.8 and sc["page"]["auc_conf"] > 0.8 and sum(b[2] for b in sc["page"]["bands"]) == 24
    assert lp.read_bytes() == before and sorted(p.name for p in tmp_path.iterdir()) == ["layout"]
    assert doubt.score_fixes(tmp_path / "nothing")["page"]["labels"] == 0
