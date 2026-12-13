"""End to end: page images in, layout JSON out."""
import json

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
