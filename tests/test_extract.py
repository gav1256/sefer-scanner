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
