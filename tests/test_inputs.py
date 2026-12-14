"""Inputs with the same name, and a page that cannot be read."""
import json

from PIL import Image

from sefer_ocr import extract, rescan

from .conftest import make_page, needs_tesseract


def test_same_name_from_two_folders_gets_two_page_names(tmp_path, capsys):
    a, b = tmp_path / "vol1" / "p001.jpg", tmp_path / "vol2" / "p001.jpg"
    c = tmp_path / "vol2" / "p002.jpg"
    names = extract._page_names([a, b, c, a])
    assert names[a] == "p001" and names[c] == "p002"
    assert names[b].startswith("p001_") and len(names[b]) == len("p001_") + 6
    assert extract._page_names([a, b]) == {a: names[a], b: names[b]}      # the same on every run
    assert "same name" in capsys.readouterr().out
    # on Windows P001.JPG and p001.jpg would be one file in the work folder
    up = tmp_path / "vol3" / "P001.JPG"
    assert extract._page_names([a, up])[up] != "P001"
    # two PDFs called the same
    p1, p2 = tmp_path / "x" / "Sefer A.pdf", tmp_path / "y" / "sefer_a.pdf"
    n = extract._page_names([p1, p2])
    assert n[p1] == "sefer_a" and n[p2].startswith("sefer_a_")


@needs_tesseract
def test_two_pages_with_one_name_are_both_read(tmp_path):
    (tmp_path / "vol1").mkdir()
    (tmp_path / "vol2").mkdir()
    a, b = tmp_path / "vol1" / "p001.png", tmp_path / "vol2" / "p001.png"
    make_page(a, 1)
    make_page(b, 2)
    work = tmp_path / "work"
    out = extract.extract([a, b], work, rashi_mode="off", workers=1)
    assert len({p.name for p in out}) == 2
    texts = [" ".join(s["text"] for s in json.loads(p.read_text())["segments"]) for p in out]
    assert "Chapter 1" in texts[0] and "Chapter 2" in texts[1]


@needs_tesseract
def test_a_page_that_fails_is_noted_and_the_book_goes_on(tmp_path, monkeypatch, capsys):
    imgs = []
    for i in (1, 2, 3):
        p = tmp_path / f"page_{i:03d}.png"
        make_page(p, i)
        imgs.append(p)
    bad = tmp_path / "page_004.png"
    bad.write_bytes(b"this is not an image")
    real = extract.analyse_v3
    fail = {"on": True}

    def flaky(img, *a, **k):
        if fail["on"] and img.stem == "page_002":
            raise RuntimeError("tesseract fell over")
        return real(img, *a, **k)
    monkeypatch.setattr(extract, "analyse_v3", flaky)
    work = tmp_path / "work"
    out = extract.extract(imgs + [bad], work, source="Hebrew", target="English", adapt="off", workers=1)
    lays = [json.loads(p.read_text(encoding="utf-8")) for p in out]
    assert [bool(l.get("error")) for l in lays] == [False, True, False, True]
    assert "tesseract fell over" in lays[1]["error"] and lays[1]["segments"] == []
    assert lays[0]["segments"] and lays[2]["segments"]
    log = capsys.readouterr().out
    assert "page_002.png could not be read" in log and "page_004.png" in log
    assert (work / "flow.json").exists()
    # the rescan list names the pages that were not read
    rep = rescan.check(work)
    not_read = [p["key"] for p in rep["pages_to_check"] if any(i["kind"] == "error" for i in p["issues"])]
    assert not_read == ["page_002", "page_004"]
    assert any(e["action"] == "retake" and "could not be read" in e["text"] for e in rep["rescan"])
    # the next run reads the failed page again, and only that one
    fail["on"] = False
    seen = []
    monkeypatch.setattr(extract, "analyse_v3", lambda img, *a, **k: seen.append(img.stem) or real(img, *a, **k))
    out = extract.extract(imgs + [bad], work, source="Hebrew", target="English", adapt="off", workers=1)
    assert seen == ["page_002"]
    assert not json.loads(out[1].read_text(encoding="utf-8")).get("error")
