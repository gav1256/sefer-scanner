"""Sefer OCR: reads scanned or photographed book pages (Hebrew sefarim,
English books, Talmud pages) into layout JSON: text segments with boxes,
reading order, columns and commentary streams, paragraphs, and paragraphs
that run on to the next page.

    from sefer_ocr.extract import extract
    extract([Path("book.pdf")], Path("work/"), source="Hebrew", target="English")

The submodules (extract, flow, layout, preprocess, rashi, textlayer) are
imported by name: `from sefer_ocr import flow`.
"""

__version__ = "0.1.0"
