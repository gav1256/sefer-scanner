"""Command line:  sefer-ocr extract book.pdf -o work/   (or python -m sefer_ocr)
                 sefer-ocr rescan work/              (which photos to take again)
                 sefer-ocr refresh work/             (an older work folder brought up to date, no page read again)"""
from __future__ import annotations

import argparse
from pathlib import Path


def add_extract_args(s: argparse.ArgumentParser) -> None:
    """The extract options, shared with programs that wrap this one."""
    s.add_argument("--dpi", type=int, default=150)
    s.add_argument("--langs", default="eng+heb", help="tesseract languages present on the page")
    s.add_argument("--extractor", type=int, default=3, choices=[1, 2, 3],
                   help="3 (default): extractor 2 plus reading order, columns and commentary "
                        "streams, paragraphs and paragraphs that run over the page; "
                        "2: split spreads, dewarp, lighting fix, better Hebrew, OCR's own grouping; "
                        "1: the original extractor, to reuse translations made with it")
    s.add_argument("--tessdata-dir", default=None,
                   help="folder with extra tesseract models, e.g. tessdata_best or DictaRashi")
    s.add_argument("--keep-lang", default="heb",
                   help="tesseract model for re-reading kept (target-script) text; '' to skip")
    s.add_argument("--rashi", default="auto", choices=["auto", "all", "off"],
                   help="Hebrew books: re-read Rashi-script commentary with Dicta's DictaRashi model "
                        "(downloaded once, CC BY-NC 4.0). auto (default): commentary streams, kept where "
                        "it reads better; all: every Hebrew line; off: stock tesseract only")
    s.add_argument("--hebrew-model", default="rivok", choices=["rivok", "stock", "yiddish"],
                   help="model for Hebrew-letter print: rivok (default): Rivok Labs' heb_rivok, much better "
                        "on old print and vowel points (downloaded once, 5.7 MB, CC BY-SA 4.0); "
                        "stock: tesseract's own heb; yiddish: tesseract's Yiddish model (downloaded once, "
                        "3.3 MB, Apache 2.0) for books in Yiddish")
    s.add_argument("--english-ocr", default="tesseract", choices=["tesseract", "google"],
                   help="google: re-read English lines with Google Cloud Vision (sends page images to Google; "
                        "needs GOOGLE_VISION_API_KEY; first 1,000 pages a month free)")
    s.add_argument("--adapt", default="auto", choices=["auto", "on", "off"],
                   help="tune the Rashi-script reader to the book's typeface and read the book again: "
                        "auto (default): when many words read are not in the word list (an older "
                        "printing); on: always; off: never. Needs tesseract's lstmtraining")
    s.add_argument("--known-text", default="auto", choices=["auto", "off"],
                   help="auto (default): lines that read as Tanakh or Targum Onkelos (a Chumash, Psalms in a "
                        "siddur) are corrected from the known text; off: leave every line as read")
    s.add_argument("--library", default=None,
                   help="folder of typed texts (such as Otzaria's; only read): a book found there is lined up with "
                        "its text, and the letters its typeface makes the reader confuse are put right "
                        "(default: the SEFER_OCR_LIBRARY variable; off: none)")
    s.add_argument("--second-reader", default="off", choices=["off", "heocr"],
                   help="heocr: lines read unsurely are read again by HeOCR's heocr-reader-print (not Tesseract; "
                        "Apache-2.0, 16 MB, downloaded once; needs onnxruntime) and merged word by word; "
                        "off (default)")
    s.add_argument("--no-dewarp", action="store_true", help="extractor 2 without straightening curved lines")
    s.add_argument("--workers", type=int, default=None,
                   help="pages read at the same time (default: the SEFER_OCR_WORKERS variable, else the "
                        "processor's cores less one, 4 at most); 1 reads them one after another. "
                        "The result is the same; fewer leaves more of the computer for other programs")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sefer-ocr", description="Read book pages into layout JSON.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("extract", help="PDFs or page images -> WORK/pages, WORK/layout/*.json, WORK/flow.json")
    s.add_argument("inputs", nargs="+", type=Path, help="PDF files or page images, in reading order")
    s.add_argument("-o", "--work", type=Path, required=True)
    add_extract_args(s)
    s.add_argument("--source", default="English",
                   help="language of the book (Hebrew books are read right to left). French, German, Spanish, "
                        "Italian, Latin, Russian, 'Russian (pre-1918)', Ukrainian, Greek, 'Ancient Greek', Arabic, "
                        "Portuguese: read with that language's tesseract model (downloaded once, Apache-2.0); "
                        "auto: found from three of the book's pages")
    s.add_argument("--also", default=None,
                   help="the book's other languages, up to two, comma-separated (e.g. 'Yiddish,English'): "
                        "their models are read with the book's, and a page printed in one of their alphabets "
                        "is read as that language")
    s.add_argument("--target", default="Hebrew",
                   help="language it will be translated into (text already in it is kept)")
    s.add_argument("--single-pages", action="store_true",
                   help="every image is one flat page already (a scanner app split and flattened them): "
                        "no fold is looked for and the lines are not straightened again")
    r = sub.add_parser("rescan", help="list the photos to take again (missing pages by the printed page "
                                      "numbers, blurred, glare, cut off, read badly): WORK/rescan.json")
    r.add_argument("work", type=Path)
    f = sub.add_parser("refresh", help="bring a work folder read by an older version up to date from its stored "
                                       "layouts (no page is read again): word doubt, markers and notes, "
                                       "stray markers, language, WORK/flow.json")
    f.add_argument("work", type=Path)
    f.add_argument("--dry-run", action="store_true", help="say what would change and write nothing")
    f.add_argument("--only", default=None, help="comma-separated steps: doubt,notes,stray,quotes,language,links (and pages)")
    f.add_argument("--source", default=None, help="language of the book (default: found from its pages)")
    f.add_argument("--with-pages", action="store_true",
                   help="also go through the page images still in WORK/pages (a few seconds a page): words and "
                        "confidences for lines that have none, quote marks lost, note markers the notes call for, "
                        "a second reading of lines with a doubted word; "
                        "no page is read again as a whole")
    m = sub.add_parser("models", help="download our own trained models now (otherwise each is fetched on first use)")
    m.add_argument("names", nargs="*", help="initials, layout (default: both)")
    a = ap.parse_args(argv)
    if a.cmd == "models":
        from . import weights
        for name in a.names or list(weights.MODELS):
            if name not in weights.MODELS:
                ap.error(f"unknown model {name!r} (known: {', '.join(weights.MODELS)})")
            print(f"{name}: {weights.ensure(name)}")
        return
    if a.cmd == "refresh":
        from . import refresh as _refresh
        steps = tuple(x for x in a.only.split(",") if x) if a.only else _refresh.STEPS
        if a.with_pages and "pages" not in steps:
            steps = tuple(steps) + ("pages",)
        say = (lambda done, total, key: print(f"  {done}/{total} {key}", flush=True)) if a.with_pages else None
        print(_refresh.summary(_refresh.refresh(a.work, steps=steps, write=not a.dry_run, source=a.source,
                                                progress=say)))
        return
    if a.cmd == "rescan":
        from . import rescan
        print(rescan.summary(rescan.check(a.work)))
        return
    from .extract import extract
    extract(a.inputs, a.work, a.dpi, a.langs, version=a.extractor, dewarp=not a.no_dewarp,
            tessdata=a.tessdata_dir, keep_lang=a.keep_lang, source=a.source,
            target=a.target, rashi_mode=a.rashi, hebrew_model=a.hebrew_model,
            english_ocr=a.english_ocr, adapt=a.adapt, known_text=a.known_text,
            workers=a.workers, single_pages=a.single_pages,
            second=a.second_reader, also=a.also, library=a.library)


if __name__ == "__main__":
    main()
