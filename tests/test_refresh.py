"""Round 8: refresh.refresh brings an older work folder up to date from its
stored layouts alone (no page is read again)."""
import json

from sefer_ocr import marks as M
from sefer_ocr import refresh as R
from sefer_ocr.cli import main

from .test_notes_stray import _notes_layout, _page


def _old(lay, **kw):
    """A layout as an older engine left it: no "was" on its marks, no "note" joins."""
    for sg in lay["segments"]:
        for ln in sg["lines"]:
            ln.pop("note", None)
            for m in ln.get("marks", []):
                m.pop("was", None)
                m.pop("note", None)
    return {"extractor": 3, "direction": "rtl", "source": "Hebrew", "page_kinds": ["prose"], **lay, **kw}


def _work(tmp_path):
    lay = tmp_path / "layout"
    lay.mkdir()
    a = _old(_notes_layout())                                   # notes filed in the main text, markers not joined
    b = _old({"segments": _page([("והנה רי הוא אמר", [("רי", 1)]), ("וברש־י). כתב כל־הארץ (שם ג־ט)", [])]),
              "paragraphs": [], "streams": []})
    for s in b["segments"]:
        s["bbox"] = [100, 100, 900, 130]
    c = _old({"segments": _page([("סוף הספר כאן", [])]), "paragraphs": [], "streams": []})
    for name, x in (("p001", a), ("p002", b), ("p003", c)):
        (lay / f"{name}.json").write_text(json.dumps(x, ensure_ascii=False), encoding="utf-8")
    (lay / "p004.json").write_text('{"error": "could not be read"}', encoding="utf-8")
    (lay / "p005.json").write_text('{"extractor": 3, "segm', encoding="utf-8")       # cut off in the middle
    return tmp_path


def _files(work):
    return {p.relative_to(work).as_posix(): p.read_bytes() for p in sorted(work.rglob("*")) if p.is_file()}


def test_refresh_joins_notes_moves_them_and_unmarks_stray_markers(tmp_path):
    work = _work(tmp_path)
    before = _files(work)
    dry = R.refresh(work, write=False)
    assert _files(work) == before and dry["files"] == 0         # a dry run writes nothing
    rep = R.refresh(work)
    assert {k: dry[k] for k in dry if k != "files"} == {k: rep[k] for k in rep if k != "files"}
    assert rep["pages"] == 3 and rep["skipped"] == ["p004", "p005"]
    assert rep["joined"] == 2 and rep["moved"] == 3 and rep["stray"] == 1 and rep["unmarked"] == 1
    assert rep["by_page"]["p001"]["moved"] == 3 and rep["by_page"]["p002"]["stray"] == 1
    a = json.loads((work / "layout" / "p001.json").read_text(encoding="utf-8"))
    assert {s["id"]: s["role"] for s in a["segments"]}["s3"] == "footnote"
    assert [m.get("note") for m in a["segments"][0]["lines"][0]["marks"]] == [12, 13]
    # the stray marker of an old layout: its token stays in the text, it is only no longer a marker
    b = json.loads((work / "layout" / "p002.json").read_text(encoding="utf-8"))
    ln = b["segments"][0]["lines"][0]
    assert ln["text"] == "והנה רי הוא אמר" and "marks" not in ln and ln["unmarked"] == [[1, "רי"]] and b["marks"] == 0
    # gershayim read as a maqaf, from the text alone; a real maqaf and a range stay
    q = b["segments"][0]["lines"][1]
    assert q["text"] == 'וברש"י). כתב כל־הארץ (שם ג־ט)' and q["quotes"] == [[0, "וברש־י)."]] and rep["quotes"] == 1
    assert b["segments"][0]["text"].endswith('וברש"י). כתב כל־הארץ (שם ג־ט)')
    assert (work / "flow.json").exists() and json.loads((work / "language.json").read_text(encoding="utf-8"))["pages"]
    assert not list(work.rglob("*.tmp"))
    # the files that could not be read are as they were
    assert _files(work)["layout/p005.json"] == before["layout/p005.json"]
    # again: nothing changes, nothing is written
    after = _files(work)
    again = R.refresh(work)
    assert again["changed"] == [] and again["files"] == 0 and _files(work) == after
    assert not any(again[k] for k in ("doubt", "joined", "moved", "stray", "quotes", "language"))
    assert "up to date" in R.summary(again) and "3 boxes moved" in R.summary(rep)


def test_refresh_scores_stored_words_and_leaves_a_persons_fixes(tmp_path):
    lay = tmp_path / "layout"
    lay.mkdir()
    ln = {"bbox": [100, 100, 500, 130], "text": "והנה רי הוא", "conf": 90.0, "height": 30, "body": 14,
          "words": [["והנה", 400, 500, 95.0], ["רי", 300, 380, 31.0], ["הוא", 100, 280, 96.0]],
          "marks": [{"kind": "sup", "text": "רי", "bbox": [0, 0, 1, 1], "word": 1}],
          "word_fixes": [{"x0": 100, "x1": 280, "text": "הוא", "was": "הוא", "by": "typed"}]}
    a = {"extractor": 3, "direction": "rtl", "source": "Hebrew", "paragraphs": [], "streams": [], "marks": 1,
         "segments": [{"id": "s1", "kind": "text", "stream": "0:0", "role": "", "bbox": [100, 100, 500, 130],
                       "text": ln["text"], "lines": [ln]}]}
    b = dict(a, segments=_page([("סוף", [])]), marks=0)
    (lay / "p001.json").write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
    (lay / "p002.json").write_text(json.dumps(b, ensure_ascii=False), encoding="utf-8")
    rep = R.refresh(tmp_path)
    got = json.loads((lay / "p001.json").read_text(encoding="utf-8"))["segments"][0]["lines"][0]
    assert rep["doubt"] == 3 and all(len(w) == 5 and isinstance(w[4], int) for w in got["words"])
    assert got["words"][1][4] > got["words"][0][4]              # the unsure word is doubted more
    assert got["marks"] and rep["stray"] == 0                   # a line with a person's word fix keeps its marker
    assert R.refresh(tmp_path)["changed"] == []
    # only the steps asked for
    (lay / "p001.json").write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
    only = R.refresh(tmp_path, steps=("links",))
    assert only["doubt"] == 0 and only["changed"] == []


def test_refresh_command(tmp_path, capsys):
    work = _work(tmp_path)
    before = _files(work)
    main(["refresh", str(work), "--dry-run"])
    assert _files(work) == before
    main(["refresh", str(work)])
    out = capsys.readouterr().out
    assert "3 pages looked at" in out and "stray note markers" in out
    main(["refresh", str(work)])
    assert "up to date" in capsys.readouterr().out


def test_unmark_is_only_for_marks_that_cannot_be_undone():
    old = {"text": "א רי ב", "marks": [{"kind": "sup", "text": "רי", "bbox": [0, 0, 1, 1], "word": 1}]}
    new = {"text": "א רי ב", "marks": [{"kind": "sup", "text": "רי", "bbox": [0, 0, 1, 1], "word": 1, "was": None}]}
    assert not M.unmark(new, new["marks"][0])
    assert M.unmark(old, old["marks"][0]) and old == {"text": "א רי ב", "unmarked": [[1, "רי"]]}


def test_gershayim_read_as_a_maqaf():
    from sefer_ocr import quotes as Q
    tok = Q._maqaf_token
    assert tok("וברש־י).") == 'וברש"י).' and tok("(כמ־ש") == '(כמ"ש' and tok("קכ־ט") == 'קכ"ט'
    assert tok("י־א),") == 'י"א),' and tok("ס־ק") == 'ס"ק'      # a number falls; an abbreviation too common to doubt
    assert tok("א־ג") is None and tok("ג־ט),") is None            # may be a range of verses
    assert tok("כל־הארץ") is None and tok("ג-ט") is None and tok("בק־\"ק") == 'בק"ק'
    segs = [{"kind": "text", "text": "x", "lines": [{"text": "בְּנֵי־ם אמר"}, {"text": "אמר הרמב־ן", "word_fixes": [{}]},
                                                   {"text": "כתב הרמב־ן שם", "quotes": [[2, "שם"]]}]},
            {"kind": "text", "fixed_by": "typed", "text": "הרמב־ן", "lines": [{"text": "הרמב־ן"}]}]
    assert Q.maqaf_marks(segs) == 1                              # pointed lines and a person's text are left
    assert segs[0]["lines"][2] == {"text": 'כתב הרמב"ן שם', "quotes": [[1, "הרמב־ן"], [2, "שם"]]}
    assert segs[0]["lines"][0]["text"] == "בְּנֵי־ם אמר" and segs[1]["text"] == "הרמב־ן" and Q.maqaf_marks(segs) == 0


def test_numbers_no_group_reads_as_are_taken_by_count():
    ln = {"bbox": [0, 0, 900, 40]}
    c = lambda x, strict=True, **kw: ((0, -x), ln, {"kind": "sup", "bbox": [x, 0, x + 12, 14], "_strict": strict, **kw})
    # run יב יג יד: יב and יד were read; between them one group the reader made nothing of
    cands = [c(800), c(600), c(590, raised=True), c(300)]
    assert M._by_count(cands, ["יב", None, None, "יד"], {0: 0, 3: 2}, 3, False) == {2: 1}     # found twice: one group
    # a group that read as letters is not counted; a group of the looser test neither
    assert M._by_count([c(800), c(600), c(300)], ["יב", "מ", "יד"], {0: 0, 2: 2}, 3, False) == {}
    assert M._by_count([c(800), c(600, strict=False), c(300)], ["יב", None, "יד"], {0: 0, 2: 2}, 3, False) == {}
    # two unread groups for one missing number: not known which
    assert M._by_count([c(800), c(600), c(450), c(300)], ["יב", None, None, "יד"], {0: 0, 3: 2}, 3, False) == {}


def test_maqaf_beside_gershayim_is_dropped():
    """Round 9: the reader gave one mark twice (ס״־ק, ברמ־"א): the maqaf goes."""
    from sefer_ocr import quotes as Q
    tok = Q._maqaf_token
    assert tok("ס״־ק") == "ס״ק" and tok("תקנ״־א") == "תקנ״א" and tok('ברמ־"א') == 'ברמ"א'
    assert tok('(פ"־ב') == '(פ"ב' and tok("ה־״ט):") == "ה״ט):" and tok("(סק־״ד)") == "(סק״ד)"
    # a quotation opened after a maqaf, a dash before a quotation, a geresh: left alone
    assert tok('בית־"המדרש"') is None and tok('-"יראתי') is None and tok("תשמח'-") is None
    segs = _page([('כמ"ש במשנ"ב (סי׳ תקנ״־א סק"ט)', [])])
    assert Q.maqaf_marks(segs) == 1
    ln = segs[0]["lines"][0]
    assert ln["text"] == 'כמ"ש במשנ"ב (סי׳ תקנ״א סק"ט)' and ln["quotes"] == [[3, "תקנ״־א"]]
    assert Q.maqaf_marks(segs) == 0


def test_stray_markers_that_are_no_words_are_flagged_not_removed(tmp_path):
    """Round 9: of the tokens a stray marker leaves in the text, a lone digit
    or a number in letters is flagged on its line; a word is not, and
    nothing is taken out of a layout that does not say how its markers were read."""
    assert M.not_a_word("7") and M.not_a_word("רי") and M.not_a_word("יז.") and M.not_a_word("16")
    assert not M.not_a_word("לא") and not M.not_a_word("של") and not M.not_a_word("שמחה") and not M.not_a_word("134")
    lay = tmp_path / "layout"
    lay.mkdir()
    b = _old({"segments": _page([("והנה רי הוא אמר", [("רי", 1)]), ("מושגח על ידי 7 עולם", [("7", 3)]),
                                 ("דברים שיום כיפור לא מכפר", [("לא", 3)])]), "paragraphs": [], "streams": []})
    c = _old({"segments": _page([("סוף הספר כאן", [])]), "paragraphs": [], "streams": []})
    (lay / "p001.json").write_text(json.dumps(b, ensure_ascii=False), encoding="utf-8")
    (lay / "p002.json").write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
    rep = R.refresh(tmp_path)
    assert rep["stray"] == 3 and rep["unmarked"] == 3 and rep["leftover"] == 2
    assert rep["by_page"]["p001"]["leftover"] == 2 and "2 tokens that were stray markers" in R.summary(rep)
    lines = json.loads((lay / "p001.json").read_text(encoding="utf-8"))["segments"][0]["lines"]
    assert [ln["text"] for ln in lines] == ["והנה רי הוא אמר", "מושגח על ידי 7 עולם", "דברים שיום כיפור לא מכפר"]
    assert [ln.get("leftover") for ln in lines] == [[[1, "רי"]], [[3, "7"]], None]
    again = R.refresh(tmp_path)
    assert again["changed"] == [] and again["leftover"] == 2
    # a folder refreshed before the flags were known gains them; a token a person has since changed is not flagged
    lay1 = json.loads((lay / "p001.json").read_text(encoding="utf-8"))
    for ln in lay1["segments"][0]["lines"]:
        ln.pop("leftover", None)
    lay1["segments"][0]["lines"][1]["text"] = "מושגח על ידי הרבונו עולם"
    (lay / "p001.json").write_text(json.dumps(lay1, ensure_ascii=False), encoding="utf-8")
    rep = R.refresh(tmp_path)
    assert rep["leftover"] == 1 and rep["changed"] == ["p001"]


def test_a_stray_marker_undone_to_the_readers_own_token_is_flagged():
    """A layout that says how its marker was read ("was"): the reader's
    token comes back; when it is no word it is flagged too."""
    segs = _page([("והנה 7 הוא אמר", []), ("ועוד דבר אחד כאן", [])])
    ln = segs[0]["lines"][0]
    ln["marks"] = [{"kind": "sup", "text": "ז", "bbox": [0, 0, 1, 1], "word": 1, "was": ["7", 0]}]
    ln["text"] = "והנה ז הוא אמר"
    ln2 = segs[0]["lines"][1]
    ln2["marks"] = [{"kind": "sup", "text": "ל", "bbox": [0, 0, 1, 1], "word": 2, "was": None}]
    ln2["text"] = "ועוד דבר ל אחד כאן"
    last = _page([("סוף", [])])
    assert M.drop_stray([segs, last]) == [2, 0]
    assert ln["text"] == "והנה 7 הוא אמר" and ln["leftover"] == [[1, "7"]]
    assert ln2["text"] == "ועוד דבר אחד כאן" and "leftover" not in ln2      # put in by the marker pass: taken out whole


# ---- round 9: the "pages" step (the page images still in WORK/pages)
def _pages_work(tmp_path, monkeypatch, n=3):
    from PIL import Image
    from sefer_ocr import models, rashi
    (tmp_path / "layout").mkdir()
    (tmp_path / "pages").mkdir()
    for k in range(1, n + 1):
        segs = _page([("והנה הוא אמר כן", []), ("ועוד דבר אחד", [])])
        segs[0]["lines"][1]["word_fixes"] = [{"x0": 1, "x1": 2, "text": "דבר", "was": "דכר", "by": "typed"}]
        segs += _page([("זה נכתב ביד", [])])
        segs[1]["id"], segs[1]["fixed_by"] = "s2", "typed"
        lay = _old({"segments": segs, "paragraphs": [], "streams": []}, image=f"p{k:03d}.png", size=[400, 300])
        (tmp_path / "layout" / f"p{k:03d}.json").write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
        if k != 2:
            Image.new("L", (400, 300), 255).save(tmp_path / "pages" / f"p{k:03d}.png")
    monkeypatch.setattr(models, "hebrew_setup", lambda choice, td: (td, "heb"))
    calls = []

    def read_lines(im, lines, model_dir, workers=None, lexicon_fix=True, model="x", words_out=None):
        calls.append([ln["text"] for ln in lines])
        for ln in lines:
            toks = ln["text"].split()
            ws = [{"s": t, "wc": 90.0, "box": (10 * i, 0, 10 * i + 8, 20)} for i, t in enumerate(toks)]
            if "אמר" in toks:
                ws[toks.index("אמר")]["s"] = "אמד"         # the line read anew has another word here
            words_out.append(ws)
        return [(ln["text"], 90.0) for ln in lines]
    monkeypatch.setattr(rashi, "read_lines", read_lines)

    # the second reading of doubted lines (round 11, part (d)): every word as the text has it
    def read_raw(im, lines, tessdata, workers=None, model=None):
        REREAD.append([ln["text"] for ln in lines])
        return [[(90.0, [(c, []) for c in t]) for t in ln["text"].split()] for ln in lines]
    del REREAD[:]
    monkeypatch.setattr(rashi, "_read_raw", read_raw)
    return tmp_path, calls


REREAD: list = []       # the lines _pages_work's second reading was asked for


def test_pages_step_gives_words_and_is_stamped_once(tmp_path, monkeypatch):
    from sefer_ocr import quotes as Q
    work, calls = _pages_work(tmp_path, monkeypatch)
    monkeypatch.setattr(Q, "apply", lambda ink, segs: 0)
    before = _files(work)
    dry = R.refresh(work, steps=R.STEPS + ("pages",), write=False)
    assert dry["pages_step"] == {"todo": 2, "done": 0, "no_image": 1, "failed": [], "stopped": False}
    assert _files(work) == before and calls == []               # a dry run opens no image
    assert R.refresh(work)["pages_step"] is None and calls == []    # not among the default steps
    seen = []
    rep = R.refresh(work, steps=R.STEPS + ("pages",), progress=lambda d, t, k: seen.append((d, t, k)))
    assert seen == [(1, 2, "p001"), (2, 2, "p003")] and rep["pages_step"]["done"] == 2
    assert rep["words"] == 4 and rep["by_page"]["p001"]["words"] == 2 and "p002" not in rep["by_page"]
    assert "2 of 2 pages gone through, 1 have no image left" in R.summary(rep)
    a = json.loads((work / "layout" / "p001.json").read_text(encoding="utf-8"))
    l0, l1 = a["segments"][0]["lines"]
    assert a["refreshed"] == {"pages": R.PAGES_STEP} and l0["text"] == "והנה הוא אמר כן" and l0["words_by"] == "refresh"
    # the word read otherwise this time is kept as the text has it, to be doubted; the others as read
    assert [(w[0], w[3]) for w in l0["words"]] == [("והנה", 90), ("הוא", 90), ("אמר", 30), ("כן", 90)]
    assert all(w[1] < w[2] for w in l0["words"]) and l0["words"][0][1] == l0["bbox"][0] - 2
    assert l0["words"][2][4] > l0["words"][0][4]                # the doubt step followed
    assert l1["text"] == "ועוד דבר אחד" and len(l1["words"]) == 3       # a line with a word fix: words, text as it was
    assert "words" not in a["segments"][1]["lines"][0]          # a box a person typed is not read
    assert "refreshed" not in json.loads((work / "layout" / "p002.json").read_text(encoding="utf-8"))
    n = len(calls)
    again = R.refresh(work, steps=R.STEPS + ("pages",))
    assert again["changed"] == [] and again["files"] == 0 and len(calls) == n and again["pages_step"]["todo"] == 0


def test_pages_step_can_be_stopped_and_picked_up(tmp_path, monkeypatch):
    import threading
    from sefer_ocr import quotes as Q
    work, calls = _pages_work(tmp_path, monkeypatch)
    monkeypatch.setattr(Q, "apply", lambda ink, segs: 0)
    stop = threading.Event()
    rep = R.refresh(work, steps=("pages", "doubt"), stop=stop, progress=lambda d, t, k: stop.set())
    assert rep["pages_step"]["done"] == 1 and rep["pages_step"]["stopped"] and rep["changed"] == ["p001"]
    assert "(stopped)" in R.summary(rep)
    rep = R.refresh(work, steps=("pages", "doubt"), stop=lambda: False)
    assert rep["pages_step"] == {"todo": 1, "done": 1, "no_image": 1, "failed": [], "stopped": False}
    assert rep["changed"] == ["p003"]


def test_pages_step_keeps_what_a_person_fixed_and_a_page_that_fails(tmp_path, monkeypatch):
    from sefer_ocr import quotes as Q
    work, calls = _pages_work(tmp_path, monkeypatch, n=1)

    def apply(ink, segs):       # a pass that would change every line it is given
        for sg in segs:
            for ln in sg["lines"]:
                ln["text"] += " x"
        return 5
    monkeypatch.setattr(Q, "apply", apply)
    rep = R.refresh(work, steps=("pages",))
    a = json.loads((work / "layout" / "p001.json").read_text(encoding="utf-8"))
    assert a["segments"][0]["lines"][0]["text"].endswith(" x") and rep["quotes"] == 5
    assert a["segments"][0]["lines"][1]["text"] == "ועוד דבר אחד" and a["segments"][1]["lines"][0]["text"] == "זה נכתב ביד"
    assert a["segments"][1]["text"] == "זה נכתב ביד"
    # an image that is not the layout's: the page is left alone and not stamped
    lay = json.loads((work / "layout" / "p001.json").read_text(encoding="utf-8"))
    del lay["refreshed"]
    lay["size"] = [999, 999]
    (work / "layout" / "p001.json").write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
    before = _files(work)
    rep = R.refresh(work, steps=("pages",))
    assert rep["pages_step"]["failed"] == ["p001"] and _files(work) == before


def test_keep_words_drops_a_line_that_reads_as_another():
    ln = {"text": "והנה הוא אמר כן", "bbox": [100, 0, 400, 20]}
    assert not R._keep_words(ln, [{"s": "משהו", "wc": 90.0, "box": (0, 0, 9, 9)}], 1.0, 98) and "words" not in ln


def test_a_page_read_now_is_not_gone_through_again(tmp_path, monkeypatch):
    """A layout that carries the stamp of its reading ("refreshed": {"pages": 2},
    which extract.analyse_v3 sets) is not opened by the "pages" step."""
    import inspect
    from sefer_ocr import extract
    assert '"refreshed": {"pages": refresh_stamp()}' in inspect.getsource(extract.analyse_v3)
    assert extract.refresh_stamp() == R.PAGES_STEP == 2
    work, calls = _pages_work(tmp_path, monkeypatch, n=1)
    lp = work / "layout" / "p001.json"
    lay = json.loads(lp.read_text(encoding="utf-8"))
    lay["refreshed"] = {"pages": R.PAGES_STEP}
    lp.write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
    rep = R.refresh(work, steps=("pages",))
    assert rep["pages_step"]["todo"] == 0 and calls == [] and REREAD == [] and rep["changed"] == []


# ---- round 11: the "pages" step gives old pages the second reading of doubted lines (reread.py)
def _trained() -> bool:
    from sefer_ocr import doubt, lexicon
    return doubt.trained(True, lexicon.load())


def test_pages_step_reads_doubted_lines_a_second_time(tmp_path, monkeypatch):
    from sefer_ocr import quotes as Q
    if not _trained():
        return
    work, calls = _pages_work(tmp_path, monkeypatch, n=1)
    monkeypatch.setattr(Q, "apply", lambda ink, segs: 0)
    rep = R.refresh(work, steps=R.STEPS + ("pages",))
    # the line whose word came out otherwise (kept at a low confidence) is the doubted one: read once more
    assert REREAD == [["והנה הוא אמר כן"]] and rep["reread"] == 1 and rep["by_page"]["p001"]["reread"] == 1
    assert "1 lines with a doubted word read a second time" in R.summary(rep)
    a = json.loads((work / "layout" / "p001.json").read_text(encoding="utf-8"))
    l0, l1 = a["segments"][0]["lines"]
    assert l0["text"] == "והנה הוא אמר כן" and [w[0] for w in l0["words"]] == ["והנה", "הוא", "אמר", "כן"]
    assert [w[5] for w in l0["words"]] == [0, 0, 0, 0]          # the second reading has every word the same
    assert all(len(w) == 5 for w in l1["words"])                # a line with a word a person fixed is not read again
    assert a["refreshed"] == {"pages": 2}
    again = R.refresh(work, steps=R.STEPS + ("pages",))
    assert again["changed"] == [] and again["files"] == 0 and len(REREAD) == 1


def test_a_page_with_the_older_stamp_gets_the_second_reading_alone(tmp_path, monkeypatch):
    """Stamp 1: read, or gone through, before the second reading existed. Its words are not
    read again and no quote or marker pass runs: only the doubted lines are read once more."""
    from sefer_ocr import quotes as Q
    if not _trained():
        return
    work, calls = _pages_work(tmp_path, monkeypatch, n=2)       # (page 2 has no image)
    monkeypatch.setattr(Q, "apply", lambda ink, segs: 1 / 0)    # must not be called
    for k in (1, 2):
        lp = work / "layout" / f"p{k:03d}.json"
        lay = json.loads(lp.read_text(encoding="utf-8"))
        ln = lay["segments"][0]["lines"][0]
        ln["words"] = [[t, 100 + 40 * i, 130 + 40 * i, 95 if t != "אמר" else 30] for i, t in enumerate(ln["text"].split())]
        lay["refreshed"] = {"pages": 1}
        lp.write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
    dry = R.refresh(work, steps=("pages",), write=False)
    assert dry["pages_step"]["todo"] == 1 and dry["pages_step"]["no_image"] == 1 and REREAD == []
    rep = R.refresh(work, steps=("pages", "doubt"))
    assert calls == [] and REREAD == [["והנה הוא אמר כן"]] and rep["reread"] == 1 and rep["words"] == 0
    a = json.loads((work / "layout" / "p001.json").read_text(encoding="utf-8"))
    assert a["refreshed"] == {"pages": 2} and [w[5] for w in a["segments"][0]["lines"][0]["words"]] == [0, 0, 0, 0]
    # the page without its image keeps the older stamp: it is asked for again when the image is back
    assert json.loads((work / "layout" / "p002.json").read_text(encoding="utf-8"))["refreshed"] == {"pages": 1}
    again = R.refresh(work, steps=("pages", "doubt"))
    assert again["pages_step"]["todo"] == 0 and again["pages_step"]["no_image"] == 1 and len(REREAD) == 1


def test_an_older_stamp_with_no_doubted_line_opens_no_image(tmp_path, monkeypatch):
    if not _trained():
        return
    work, calls = _pages_work(tmp_path, monkeypatch, n=1)
    lp = work / "layout" / "p001.json"
    lay = json.loads(lp.read_text(encoding="utf-8"))
    for sg in lay["segments"]:
        for ln in sg["lines"]:
            ln["words"] = [[t, 100 + 40 * i, 130 + 40 * i, 96] for i, t in enumerate(ln["text"].split())]
    lay["refreshed"] = {"pages": 1}
    lp.write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
    (work / "pages" / "p001.png").unlink()                      # not even needed
    rep = R.refresh(work, steps=("pages", "doubt"))
    assert rep["pages_step"]["todo"] == 0 and rep["pages_step"]["no_image"] == 0 and REREAD == [] and calls == []
    assert json.loads(lp.read_text(encoding="utf-8"))["refreshed"] == {"pages": 2}
