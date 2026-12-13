"""Sefer OCR: reads scanned or photographed book pages (Hebrew sefarim,
English books, Talmud pages) into layout JSON: text segments with boxes,
reading order, columns and commentary streams, paragraphs, and paragraphs
that run on to the next page.

    from sefer_ocr import extract
    extract([Path("book.pdf")], Path("work/"), source="Hebrew", target="English")
"""
from .extract import extract, write_links  # noqa: F401

__version__ = "0.1.0"
