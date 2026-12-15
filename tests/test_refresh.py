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
    assert tok("כל־הארץ") is None and tok("ג-ט") is None and tok("בק־\"ק") is None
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
