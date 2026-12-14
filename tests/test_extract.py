"""End to end: page images in, layout JSON out."""
import json

import pytest

from sefer_ocr.cli import main

from .conftest import make_page, needs_tesseract


@needs_tesseract
def test_extract_synthetic_pages(tmp_path):
    imgs = []
    for i in (1, 2):
        p = tmp_path / f"page_{i:03d}.png"
        make_page(p, i)
        imgs.append(str(p))
    work = tmp_path / "work"
    main(["extract", *imgs, "-o", str(work), "--rashi", "off"])
    lays = sorted((work / "layout").glob("*.json"))
    assert [p.stem for p in lays] == ["page_001", "page_002"]
    lay = json.loads(lays[0].read_text())
    assert lay["extractor"] == 3 and lay["paragraphs"] and lay["streams"]
    text = " ".join(s["text"] for s in lay["segments"] if s["kind"] == "text")
    assert "Temple courtyard" in text and "priests" in text
    assert (work / "flow.json").exists()


def test_submodules_import_by_name():
    from sefer_ocr import extract, flow, preprocess, rashi, textlayer
    assert callable(extract.extract) and callable(extract.upright)
    assert flow.direction_of("Hebrew") == "rtl"
    assert preprocess and rashi and textlayer


def test_scan_dpi_renders_scans_at_their_own_resolution(tmp_path):
    import pymupdf
    from PIL import Image
    from sefer_ocr.extract import render_pdf, scan_dpi

    def pdf_with(px_w, px_h, pt_w, pt_h, name):
        img = tmp_path / f"{name}.png"
        Image.new("1", (px_w, px_h), 1).save(img)
        doc = pymupdf.open()
        page = doc.new_page(width=pt_w, height=pt_h)
        page.insert_image(page.rect, filename=str(img))
        out = tmp_path / f"{name}.pdf"
        doc.save(out)
        return out

    # a 300 ppi bitonal scan (HebrewBooks): rendered at 300, not 150
    hb = pdf_with(1920, 2538, 460.8, 609.12, "hb")
    with pymupdf.open(hb) as d:
        assert scan_dpi(d[0], 150) == 300
    # a 600 ppi scan is halved exactly
    hi = pdf_with(4961, 7016, 595.3, 841.9, "hi")
    with pymupdf.open(hi) as d:
        assert scan_dpi(d[0], 150) == 300
    # a phone photo saved at 72 ppi keeps the requested resolution
    ph = pdf_with(1844, 2833, 1844, 2833, "ph")
    with pymupdf.open(ph) as d:
        assert scan_dpi(d[0], 150) == 150
    pages = render_pdf(hb, tmp_path / "pages", 150)
    assert Image.open(pages[0]).size == (1920, 2538)
    assert render_pdf(hb, tmp_path / "p2", 150, pages={2}) == []


def _dense_page(path, scale=1.0):
    """A full page of small print, optionally shrunk (a low-resolution scan)."""
    from PIL import Image, ImageDraw
    from .conftest import TEXT, _font
    im = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(im)
    f = _font(30)
    for i, y in enumerate(range(100, 1640, 44)):
        d.text((110, y), TEXT[i % len(TEXT)], font=f, fill="black")
    if scale != 1.0:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    im.save(path)
    return im.size


def test_turn_rules():
    from sefer_ocr import rescan
    assert rescan.turn_from_scores({0: 2, 90: 30, 180: 0, 270: 1}) == 90
    assert rescan.turn_from_scores({0: 77, 90: 0, 180: 0, 270: 0}) == 0
    assert rescan.turn_from_scores({0: 0, 90: 3, 180: 0, 270: 0}) == 0      # too few words to say
    assert rescan.reads_upright({0: 26, 90: 0, 180: 0, 270: 0})
    assert not rescan.reads_upright({0: 9, 90: 5, 180: 0, 270: 0})
    assert not rescan.reads_upright({0: 0, 90: 0, 180: 0, 270: 0})


@needs_tesseract
@pytest.mark.parametrize("conf", [1.75, 4.65, 9.0])
def test_small_upright_page_is_not_turned_on_tesseracts_word_alone(tmp_path, monkeypatch, conf):
    """A Talmud page at 60% size: tesseract's orientation test said "turn it
    90 degrees" with a confidence of 2 to 5, and the page was read on its
    side. A page that reads well as it stands stays as it is."""
    from PIL import Image
    from sefer_ocr import extract
    p = tmp_path / "p.png"
    size = _dense_page(p, 0.6)
    monkeypatch.setattr(extract, "_osd", lambda img: (90, conf))
    monkeypatch.setattr(extract, "skew_angle", lambda im: 0.0)
    assert extract.upright(p) == 0
    assert Image.open(p).size == size


@needs_tesseract
def test_page_on_its_side_is_still_turned(tmp_path, monkeypatch):
    from PIL import Image
    from sefer_ocr import extract
    p = tmp_path / "p.png"
    w, h = _dense_page(p)
    Image.open(p).rotate(90, expand=True).save(p)        # now needs 90 degrees clockwise
    monkeypatch.setattr(extract, "skew_angle", lambda im: 0.0)
    # whether tesseract's test is unsure, right, or wrong about which side
    for osd in [(0, 0.4), (90, 4.0), (270, 4.0)]:
        q = tmp_path / f"q{osd[0]}.png"
        Image.open(p).save(q)
        monkeypatch.setattr(extract, "_osd", lambda img, osd=osd: osd if Image.open(img).size == (h, w) else (0, 9.0))
        assert extract.upright(q) == 90
        assert Image.open(q).size == (w, h)


def test_blank_page_is_not_turned_on_a_weak_say_so(tmp_path, monkeypatch):
    from PIL import Image
    from sefer_ocr import extract, rescan
    p = tmp_path / "p.png"
    Image.new("RGB", (600, 800), "white").save(p)
    monkeypatch.setattr(rescan, "turn_scores", lambda g, box, hebrew: {0: 0, 90: 0, 180: 0, 270: 0})
    monkeypatch.setattr(extract, "skew_angle", lambda im: 0.0)
    monkeypatch.setattr(extract, "_osd", lambda img: (90, 2.0))
    assert extract.upright(p) == 0
    monkeypatch.setattr(extract, "_osd", lambda img: (90, 12.0) if Image.open(img).size == (600, 800) else (0, 12.0))
    assert extract.upright(p) == 90
