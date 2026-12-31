"""read_book: the one way a book is read (the command line's extract, and
the desktop app for PDFs, photos and a scanner app's single pages)."""
import json

from PIL import Image

from sefer_ocr import adapt, extract, known, models, rashi


def _stub(monkeypatch, tmp_path, calls):
    """The reading itself replaced: what is called, with what, in what order."""
    def analyse_v3(img, langs, gutter=None, **k):
        calls.append(("read", img.stem, gutter, extract.TESSDATA))
        return {"image": img.name, "size": [10, 10], "body_size": 0.0, "segments": [], "paragraphs": [],
                "streams": [], "page_kinds": [], "extractor": 3, "gutter": gutter}
    monkeypatch.setattr(extract, "TESSDATA", extract.TESSDATA)     # read_book sets it: put back after the test
    monkeypatch.setattr(extract, "upright", lambda img: 0)
    monkeypatch.setattr(extract, "prepare", lambda img, dewarp=True: calls.append(("prepare", img.stem)) or
                        {"gutter": 7, "curl": [0.1]})
    monkeypatch.setattr(extract, "analyse_v3", analyse_v3)
    monkeypatch.setattr(models, "hebrew_setup", lambda model, tessdata: ("base", "heb"))
    monkeypatch.setattr(rashi, "ensure_model", lambda t: tmp_path / "rashi")
    monkeypatch.setattr(models, "combined", lambda dirs: tmp_path / "tuned-dir")
    for mod, name in ((adapt, "fix_square"), (adapt, "fix_split_chet"), (adapt, "fix_display"),
                      (known, "fix_layouts")):
        monkeypatch.setattr(mod, name, lambda lays, name=name: calls.append((name, len(lays))) or 0)


def _pages(tmp_path, n):
    out = []
    for i in range(1, n + 1):
        p = tmp_path / f"p{i:03d}.png"
        Image.new("RGB", (10, 10), "white").save(p)
        out.append(p)
    return out


def test_single_pages_and_spreads_end_in_the_same_passes(tmp_path, monkeypatch):
    got = {}
    for single in (False, True):
        calls = []
        _stub(monkeypatch, tmp_path, calls)
        work = tmp_path / f"work{int(single)}"
        out = extract.read_book(_pages(tmp_path, 2), work, source="Hebrew", target="English", adapt="off",
                                workers=1, single_pages=single)
        got[single] = (calls, [json.loads(p.read_text(encoding="utf-8")) for p in out])
        assert (work / "flow.json").exists()
    passes = [("fix_square", 2), ("fix_split_chet", 2), ("fix_display", 2), ("fix_layouts", 2)]
    # a photo that may be a spread: the fold is looked for, the lines straightened
    assert got[False][0] == [("prepare", "p001"), ("read", "p001", 7, "base"),
                             ("prepare", "p002"), ("read", "p002", 7, "base")] + passes
    # a flat single page: neither; then the very same passes, in the same order
    assert got[True][0] == [("read", "p001", 0, "base"), ("read", "p002", 0, "base")] + passes
    assert [sorted(l) for l in got[True][1]] == [sorted(l) for l in got[False][1]]
    assert [l["curl"] for l in got[True][1]] == [[], []] and [l["gutter"] for l in got[True][1]] == [0, 0]


def test_extract_is_read_book(tmp_path, monkeypatch):
    calls = []
    _stub(monkeypatch, tmp_path, calls)
    seen = []
    out = extract.extract(_pages(tmp_path, 2), tmp_path / "work", source="Hebrew", target="English",
                          adapt="off", known_text="off", workers=1, single_pages=True,
                          progress=lambda done, total, name: seen.append((done, total, name)))
    assert [p.name for p in out] == ["p001.json", "p002.json"]
    assert seen == [(1, 2, "p001.png"), (2, 2, "p002.png")]
    assert ("fix_layouts", 2) not in calls and ("fix_display", 2) in calls


def test_pages_added_later_are_read_alone_and_the_passes_see_the_whole_book(tmp_path, monkeypatch):
    calls = []
    _stub(monkeypatch, tmp_path, calls)
    work = tmp_path / "work"
    pages = _pages(tmp_path, 3)
    kw = dict(source="Hebrew", target="English", adapt="off", workers=1, single_pages=True)
    extract.read_book(pages[:2], work, **kw)
    del calls[:]
    seen = []
    extract.read_book(pages, work, progress=lambda *a: seen.append(a), **kw)
    assert [c for c in calls if c[0] == "read"] == [("read", "p003", 0, "base")]
    assert seen == [(1, 1, "p003.png")]
    assert calls[1:] == [("fix_square", 3), ("fix_split_chet", 3), ("fix_display", 3), ("fix_layouts", 3)]


def test_a_tuned_book_reads_only_its_new_pages_again(tmp_path, monkeypatch):
    calls = []
    _stub(monkeypatch, tmp_path, calls)
    work = tmp_path / "work"
    model = work / "adapt" / "model" / "DictaRashi.traineddata"

    def tune(w, layouts, model_dir, force=False, library=None):
        calls.append(("tune", len(layouts)))
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(b"model")
        return model
    monkeypatch.setattr(adapt, "tune", tune)
    pages = _pages(tmp_path, 3)
    kw = dict(source="Hebrew", target="English", adapt="auto", workers=1, single_pages=True)
    out = extract.read_book(pages[:2], work, **kw)
    tuned = str(tmp_path / "tuned-dir")
    reads = [c for c in calls if c[0] in ("read", "tune")]
    assert reads == [("read", "p001", 0, "base"), ("read", "p002", 0, "base"), ("tune", 2),
                     ("read", "p001", 0, tuned), ("read", "p002", 0, tuned)]
    assert all(json.loads(p.read_text(encoding="utf-8"))["adapted"] for p in out)
    # a page added later: read, then read again with the same tuned reader;
    # the book is not tuned again and its other pages are not read again
    del calls[:]
    out = extract.read_book(pages, work, **kw)
    reads = [c for c in calls if c[0] in ("read", "tune")]
    assert reads == [("read", "p003", 0, "base"), ("read", "p003", 0, tuned)]
    assert all(json.loads(p.read_text(encoding="utf-8"))["adapted"] for p in out)
    # nothing new: nothing is read
    del calls[:]
    extract.read_book(pages, work, **kw)
    assert not [c for c in calls if c[0] in ("read", "tune")]
