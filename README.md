# Sefer OCR

The OCR and layout engine behind
[Preserved Translations](https://github.com/gav1256/Preserved-Translations).
It reads scanned or photographed book pages (Hebrew sefarim, English books,
Vilna-style Talmud pages, Chumash with Rashi) into layout JSON: every text
segment with its box and text, the **reading order**, the **columns and
commentary streams**, the **paragraphs**, and the paragraphs that **run on
to the next page**. It does not translate anything.

> This repository used to hold the Sefer Scanner iPhone app. That app is kept,
> with its whole history, on the branch
> [`archive/ios-app`](https://github.com/gav1256/sefer-scanner/tree/archive/ios-app).

## Setup

```
sudo apt install tesseract-ocr tesseract-ocr-heb   # macOS: brew install tesseract tesseract-lang
pip install "sefer-ocr @ git+https://github.com/gav1256/sefer-scanner@main"
```

For work on the engine itself: `pip install -e '.[test]'`, then `pytest`.

## Use

```
sefer-ocr extract book.pdf -o work/ --source Hebrew --target English
sefer-ocr extract page_001.jpg page_002.jpg -o work/        # page photos, in reading order
```

```python
from pathlib import Path
from sefer_ocr.extract import extract
extract([Path("book.pdf")], Path("work"), source="Hebrew", target="English")
```

### Books in other alphabets

`--source` takes French, German, Spanish, Italian, Latin, Russian,
"Russian (pre-1918)", Ukrainian, Greek, "Ancient Greek", Arabic or
Portuguese (or `auto`), and the book is read with that language's tesseract model
(`sefer_ocr/alphabets.py`): Google's tessdata_best or tessdata_fast models
(Apache-2.0, 1-15 MB each), and for Russian printed before 1918 the
Iskra newspaper model (Apache-2.0), each downloaded once from GitHub at a
pinned commit into the cache and checked by SHA-256. Free, offline after
the download, nothing sent anywhere. `--source auto` tells the book's
alphabet from three of its pages (tesseract's own script detection, and
where it is unsure the letters a reading of the page's middle gives) and
the language by its commonest words; the answer is kept in
`WORK/alphabet.json`. A page printed in another alphabet than the book's
(a Russian title page in a French book) is read with that alphabet's model
(`"alphabet"` in its layout). Hebrew-letter books and English books are read
as before. `SEFER_OCR_ALPHABET_MODELS=fast` (or `best`) takes one kind of
model for every language.

A book in more than one language names its others with `--also`, up to
two (`--source Hebrew --also Yiddish,English`; `sefer_ocr/mixed.py`):
Yiddish in a Hebrew book (or Hebrew in a Yiddish one) is read with both
Hebrew-letter models together (`heb_rivok+yid`); Hebrew in an English or
French book with the Hebrew model beside the book's; Latin-letter lines in
a Hebrew book are read again with that language's model and English; and a
whole page printed in another of the book's alphabets (an English title page
in a Hebrew book, a Hebrew page in an English one) is read as that language.
Without `--also` only the book's own language is read as before.

Real scans with known text (`tools/eval_alphabets.py`, December 2026;
character error, the engine as a whole, before: the same pages read as
until now with `eng+heb`):

| Language | Pages | Before | Now |
|---|---|---|---|
| French (1824-1989) | 8 | 3.35% | 0.68% |
| German (1852-1887 catalogues) | 6 | 5.65% | 3.21% |
| Spanish (19th c.) | 6 | 7.34% | 4.06% |
| Italian (20th c., typescript and print) | 5 | 13.29% | 7.66% |
| Latin (1643-1676, long s) | 6 | 10.77% | 9.29% |
| Ancient Greek (polytonic, modern editions) | 5 | 82.5% | 6.82% |
| Arabic (classical texts, 120 lines) | 4 | 85.3% | 13.08% |
| Russian before 1918 (Iskra, 300 words) | 5 | 95.8% | 3.04% |

Modern Russian, Ukrainian, modern Greek and Portuguese use Google's models
too but were not measured on real scans here.

The work folder gets:

* `pages/`: one PNG per page (PDF pages rendered at `--dpi`), turned upright
  and straightened in place.
* `layout/<page>.json`: `segments` (id, `kind` text/keep/skip, `bbox`,
  `lines` with their boxes, text and confidence, `para`, `stream`, `role`),
  `paragraphs` (their segments in reading order, heading, `open_end` when it
  runs on), `streams` (main text, commentary columns, margin notes, each with
  its type size), `direction`, `body_size`, `page_kinds`.
* `flow.json`: the paragraphs that run from one page on to the next, over the
  whole book.

A page already in `layout/` is not read again; delete its JSON to redo it.

### Which photos to take again

```
sefer-ocr rescan work/
```

writes `work/rescan.json` and prints what to send again, each photo named by
its upload number and file (`image 14 (page 14 of part2.pdf)`) and by the
book's printed page (`p. 27`, or `daf 5` for folio numbering):

* pages missing by the printed page numbers (Arabic or Hebrew-letter, read
  at the head or foot), with where the new photo goes; pages out of place or
  sent twice. A lone page in a book photographed as spreads is taken as a
  blank page left out on purpose;
* pages that read badly against the rest of the same book: blurred, glare,
  shadow, text cut off at the edge of the photo, low OCR confidence, many
  Hebrew words not in the word list, or a photo read sideways or upside down
  (found by reading a square of it all four ways);
* unclear spots on pages that otherwise read well: a crop of each badly read
  text box in `work/rescan/`, for the person to type or photograph close up
  (`rescan.set_text()` puts their text in). A spot on a sharp photo that
  OCR still misread (an unusual typeface) is marked `clear`: typing it, or
  the AI reader, helps there, not another photo;
* single unclear words in boxes that read well otherwise (`"unclear_words"`
  in `rescan.json`, apart from the list above): each line of the layout
  keeps the words tesseract read, `"words": [[text, x0, x1, confidence, doubt], ...]`
  (optional; `layout.line_words()` pairs them with the line's text as it
  stands). `doubt` (0-100) is the chance the word is wrong, from a small
  logistic rule per reader (`sefer_ocr/doubt.py`, coefficients in
  `data/doubt.json`, fitted on words whose truth is known: the reader's confidence against its line and page, the word
  list, abbreviations, the word's shape). A line of the page reader that
  holds a doubted word is read once more on its own (`sefer_ocr/reread.py`;
  `SEFER_OCR_REREAD=0` turns it off): a word that comes out otherwise is
  doubted more, one that comes out the same less, and the word keeps that
  as an optional sixth item (1 otherwise, 0 the same; the text is not
  changed). A word whose doubt reaches its
  reader's limit is listed, the most doubtful first, with its `"doubt"`, its box and
  a crop of it among its neighbours; `rescan.set_word()` puts the right word in;
* facing pages saved in swapped order (299, 298, 301, 300...: some scanner
  apps save a spread's two pages the wrong way round), found by the page
  numbers and listed under `swapped` for the app to put right;
* every image's page number under `page_numbers`, marked `assumed` where it
  was not read on the page but counted from the pages around it (a chapter
  title page, a number cut off at the foot), for the person to double-check.
  A number the person types goes in `work/page_numbers.json` (`{"p012": 203}`,
  or `"p012:1"` for the second page of a spread) and is used as read (`typed`).

The page number is also read on its own at the foot (or head) centre of the
page, with its frame, oval or lace border taken away, so a number the page's
OCR misses is found (cached in `work/rescan/numbers.json`). Pictures,
captions printed in grey, running heads, and borders or dividers read as
text are left out of every check; a photo that reads as well as the rest of
the book is not called blurred.

### The same page twice

`sefer_ocr/retakes.py`: `same_picture()` (thumbnails) and `same_pixels()`
(16x16 blocks, so blank pages that differ only in their number are told
apart) find an exact copy of a photo (to drop at import); `find_retakes(work)` finds a page photographed again (the
same words read on both) and picks the clearer photo; `merge_reading()` uses
the other photo as a second reading: a word that is not a known word (the
Hebrew word list, or a word read three times in the book) gives way to the
same word read on the other photo when that one is known and of the same
length. Whole lines are never swapped by confidence.

## What is in it

| Module | Does |
|---|---|
| `sefer_ocr/preprocess.py` | finds the paper and the fold of a spread, dewarps curved lines, evens out lighting |
| `sefer_ocr/extract.py` | the extractors (1, 2, 3 = default), tesseract runs, `extract()` and `write_links()` |
| `sefer_ocr/flow.py` | lines, columns and gutters, streams (Talmud: Gemara, Rashi, Tosafot, margin notes), reading order in either direction, paragraph breaks, page-to-page links. Switches for comparing (all on by default, `=0` turns one off): `SEFER_OCR_SIZE_CUT` (a line cut where the type changes size at a column's edge), `SEFER_OCR_EDGE_TIED` (rows of two columns that stand together, and the columns' first or last row, cut at the columns' edges), `SEFER_OCR_TALMUD_LOCAL` (a Talmud page's columns compared where they stand side by side, line spacing measured finely), `SEFER_OCR_MARGIN_SIZE` (margin notes told from the commentary by type size) |
| `sefer_ocr/layout.py` | low-level line and block geometry |
| `sefer_ocr/alphabets.py` | books in other alphabets: the language's tesseract model (Google's tessdata_best/_fast, Apache-2.0; pre-1918 Russian: the Iskra model), downloaded once; the page's alphabet (tesseract OSD, checked by the letters read) and the book's language for `--source auto`; a page in another alphabet read with its own model |
| `sefer_ocr/mixed.py` | books in more than one language (`--also`): which models are read together, the Latin-letter lines of a Hebrew-letter book, pages in another of the book's alphabets |
| `tools/eval_alphabets.py` | scores books in other alphabets on real scans with known text (NuBIS, FoNDUE, ancientgreekocr.org, OpenITI, Iskra; fetched at run time from GitHub at pinned commits, never committed): CER per language; `--raw MODEL` tesseract alone; `--scripts` the page's alphabet |
| `sefer_ocr/models.py` | Hebrew print model: Rivok Labs' `heb_rivok` (downloaded once from GitHub, CC BY-SA 4.0), the default; `--hebrew-model stock` uses tesseract's own `heb` |
| `sefer_ocr/google_ocr.py` | Optional (`--english-ocr google`): re-reads English lines with Google Cloud Vision, which reads old English print better than tesseract (Messianic Temple English word F1 0.975 to 0.990). Hebrew is never sent to it for reading (it is far worse there). Sends page images to Google; needs an API key in `GOOGLE_VISION_API_KEY`; first 1,000 pages a month free, then $1.50 per 1,000 |
| `sefer_ocr/adapt.py` | `--adapt auto` (default): when over 4% of the words read in Rashi script are not in the word list (an older typeface, such as the Bomberg Talmud), learns the book's letter confusions, takes the lines that then read cleanly as labels, trains a copy of DictaRashi on them (tesseract's `lstmtraining`, about 3 minutes) and reads the book again. Bomberg pages: 8.0% to about 5.8% chunk error; books under the gate are not touched. Kept in `WORK/adapt/` |
| `sefer_ocr/library.py` | `--library DIR` (or `SEFER_OCR_LIBRARY`; off by default): a folder of typed texts (`.txt`, any depth, such as a copy of the Otzaria library; only read, never copied from or shipped). The book, and each commentary on its pages, is found among them by its words (no title needed) and each line is lined up with its text. The letters this typeface has misread again and again are learned from the matched lines and put right: a matched line takes a letter from the typed text only where the difference is one of those confusions, so another edition's words, spelling and abbreviations stay as printed, as do God's names; other lines are mended with the word list. A layout records its texts and confusions (`"library"`) and each matched line its text (`"typed"`: number in that list). The matched lines are also labels for `adapt.py`. Scored with confusions learned on other pages than those they mend (`tools/eval_library.py`): Terumat HaDeshen 1519, 30 pages, 606 words mended for 73 broken; Shem HaGedolim 1786, 30 pages, 85 for 6; print of the last two centuries hardly changes. DictaRashi tuned on 20 pages of the 1519 book, on the 10 others: 8.2% wrong letters with its own labels, 6.1% with these (17.4% untuned). The library is indexed once (15,611 texts: about 8 minutes on 4 busy cores, 150 MB in the cache folder), after which finding a book takes seconds |
| `sefer_ocr/rashi.py` | re-reads Rashi-script commentary, and the main text of books printed in Rashi script, with Dicta's DictaRashi tesseract model (downloaded once from GitHub, CC BY-NC 4.0) |
| `sefer_ocr/combine.py` | on Talmud pages, merges DictaRashi's and the square model's readings of each line word by word |
| `sefer_ocr/second.py` | `--second-reader heocr` (off by default): lines read unsurely, or holding a word not in the word list, are read again by a reader that is not Tesseract (HeOCR's heocr-reader-print v1.1, ONNX on the CPU, Apache-2.0, 16 MB, downloaded once from the heocr wheel on PyPI and checked by SHA-256; needs `pip install sefer-ocr[second]` for onnxruntime) and merged word by word. Synthetic pages worn to phone quality: 8.0% to 6.4% character error, 367 words mended for 15 broken; about 30 ms a line. Real print (December 2026): Dicta's 14 Rashi-script pages 0.444% to 0.417% (230 to 216 letter errors, no page worse); 30 Vilna Talmud pages 1.18% to 1.13% in 4-word pieces (Gemara 1.51% to 1.38%); 7 pages of a modern sefer: 16 stretches changed, all 16 right by eye. A line is also read again when one of its words is doubted (`doubt.py`, doubt of 5 or more; December 2026, round 8: Dicta 0.410% to 0.402%, Vilna lines 2.42% to 2.41%, for 0.7 to 1.3 s more a page; in layouts without doubt, a word read under 60). A last gate (`keep_take`, round 9) holds back takes that drop text of the engine's (two words or three letters fewer) and the second reader's own letter slips towards a rarer word (ב read כ, ת read ק): worn synthetic pages 46 wrong takes to 16 for 4 of 1,097 right ones; Dicta and the modern sefer unchanged; on Vilna pages the 10 takes held back had dropped marginal notes and a neighbouring column that are on the page (`tools/eval_second_gate.py`) |
| `sefer_ocr/refresh.py` | `sefer-ocr refresh WORK` (`refresh.refresh(work)`): a work folder read by an older version brought up to date from its stored layouts, no page read again: word doubt from the stored confidences, markers joined to their notes and notes moved to the footnotes, stray markers (only unmarked where the layout does not say how to undo them), gershayim read as a maqaf, language tags, `flow.json`. Writes only files that change, each whole or not at all; a second run changes nothing; `--dry-run` reports only. Tokens a stray marker leaves that are no words (a lone 7, רי) are flagged on their line (`"leftover"`), never taken out. `--with-pages` (`steps=STEPS + ("pages",)`, with `progress=` and `stop=`) also goes through the page images still in `WORK/pages`, about 2 s a page, without reading a page again as a whole: lines without stored words get words, places and confidences from a reading of the line alone (the text stays; a word that reads otherwise is kept as it is with a low confidence), quote marks lost are put back from their ink, note markers the notes call for are looked for again, and the page reader's lines that hold a doubted word are read a second time for their words' doubt (`reread.py`; no text changes); each page is written when done and stamped (`"refreshed": {"pages": 2}`), so it can be stopped and picked up; a page with the older stamp 1 gets the second reading alone, and its image is opened only if it has a line to read |
| `sefer_ocr/lexicon.py` | corrects misread Rashi-script words from the model's own second choices and a Hebrew word-frequency list (`sefer_ocr/data`, built by `tools/build_lexicon.py` from freely licensed Sefaria texts) |
| `sefer_ocr/retakes.py` | the same page twice: exact copies, retakes found after reading, the second photo merged word by word |
| `sefer_ocr/rescan.py` | after reading: which photos to take again (missing or misplaced pages by the printed page numbers, blur, glare, cut-off text, low confidence, wrong way up) and crops of unclear spots; `sefer-ocr rescan WORK` |
| `sefer_ocr/textlayer.py` | merges a scan's own PDF text layer (vFlat and similar) with our OCR, word by word |
| `tools/eval_dicta_rashi.py` | scores the whole pipeline on Dicta's 14 real Rashi-script test pages (downloaded at run time, never committed) |
| `tools/eval_vilna.py` | scores the whole pipeline on 30 real Vilna Shas pages (Sefaria's public scans and text, downloaded at run time), per stream and model; `--edition bomberg`: 18 pages of the Bomberg Venice printing (1520-23), an older type, scored against the same Vilna-based text |
| `tools/eval_ocr.py` | scores the extractor against hand-checked reference text (a manifest you keep outside this repo) |
| `tools/layout_corpus/eval_layout.py` | scores lines, streams, order, paragraphs, links, roles and OCR against synthetic sefer pages with exact ground truth |
| `sefer_ocr/weights.py` | our own trained models, published as assets of this repository's releases (the decorated-letter reader from `models-v2`, the page-layout detector from `models-v1`) and downloaded once into the cache, checked by SHA-256; `sefer-ocr models` fetches them ahead of time, `SEFER_OCR_DOWNLOAD=off` stops downloads. The letter reader is used by `initials.py` when onnxruntime is installed (`pip install sefer-ocr[initials]`); the layout detector runs with `tools/layout_model/predict.py default OUT PAGES...` (`pip install sefer-ocr[layout]`). The detector is fine-tuned from RT-DETRv2 (Apache-2.0) |

## Rules

* This repository is public: never commit book scans, page images, OCR
  output or reference text from a book. The corpus tools fetch their text
  at run time.
* Change the extractor with a measurement: run `tools/eval_ocr.py` on the
  reference pages and `tools/regress.py` on the regression sets
  before and after, and put the numbers in the pull request.
