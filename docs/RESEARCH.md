# Reading any book accurately: research notes

Goal: read photographed or scanned books in any layout (spreads, columns,
verses, footnotes, margin notes, handwriting, pictures, Hebrew and mixed
scripts), translate them, and keep the page as it was. This file surveys the
methods for each stage, says what this repository adopts, and records what
was measured on the sample book (*The Messianic Temple*, 122 phone photos of
two-page spreads).

## How accuracy was measured

`tools/eval_ocr.py` compares the extractor's output with hand-checked
reference text: every English word of two spreads, and every Hebrew word of
the verses on one of them. (The reference text is the book's own text, so it
is kept with the scans in the project folder, not in this public
repository; the tool takes any manifest of pages and reference files.)

* **English word F1**: bag-of-words precision/recall over the segments the
  pipeline will translate. A missed word usually means English that would
  be left on the page untranslated; an extra word is an OCR misreading.
* **Hebrew word F1**: the same for the kept Hebrew segments (pesukim), with
  vowel points ignored. These are left untouched when translating English
  to Hebrew, but their text matters when the source book is Hebrew.

| Spread | Measure | Extractor 1 (old) | Extractor 2 (new) |
|---|---|---|---|
| pp. 34-35 (curved page, pencil numbers) | English word F1 | 0.960 | **0.981** |
| pp. 56-57 (verses, figures, captions) | English word F1 | 0.972 | **0.978** |
| pp. 56-57 | Hebrew verse word F1 | 0.54 | **0.95** |

In error terms, English OCR errors fall by about half on the curved spread
(4.0% to 1.9%) and Hebrew verse errors from 46% to 5%.

Whole sample book (122 photos, no reference text, so proxy measures):

| Measure | Extractor 1 | Extractor 2 |
|---|---|---|
| English words read as dictionary words | 97.30% | 97.58% |
| Hebrew words read in kept segments | 2,041 | 8,292 |
| Full-width lines left unread (`skip`) | 479 | 235 |
| Photos turned the same way | | 122 of 122 |
| Spreads split at the fold | | 112 (the rest are single pages and front matter) |
| Pages straightened (curl over 0.25 letter heights) | | 170 of 234 |

What each change contributed, on the same pages (English word F1, pp. 34-35 /
pp. 56-57; Hebrew F1 for the last row):

| Change | Result |
|---|---|
| Old extractor | 0.960 / 0.973 |
| + lighting normalisation only | 0.957 / 0.972 (no gain by itself) |
| + per-page OCR of spreads only | 0.947 / 0.976 (no gain by itself) |
| + dewarp each page, then OCR it | 0.970 / 0.978 |
| + dewarp + lighting normalisation | 0.980 / 0.979 |
| Hebrew verses: tesseract `eng+heb` on the page | 0.54 |
| Hebrew verses: re-read with `heb` only | 0.70 |
| Hebrew verses: re-read with `heb`, vowel points removed | 0.87 |

The remaining English errors are mostly the book's italic font, whose `h`
looks like `b` (`Abrabam`, `Torab`). They do not reach the translation,
because the translator reads the page image and uses OCR text only as a
guide, but they show the limit of tesseract on unusual fonts (see VLM OCR
below).

## Stage by stage

### 1. Page geometry: orientation, spreads, curl

Phone photos of open books are rotated, cover two pages, and curve towards
the spine, so lines bend; OCR then splits or drops the bent lines.

* **Orientation**: tesseract OSD (`--psm 0`) with a second check for
  upside-down pages, then a projection-profile deskew. Already in place.
* **Spread splitting**: find the fold as the emptiest column in the middle
  third of the photo, with text on both sides. Adopted (`find_gutter`).
  Learned alternative: BookNet (2026) rectifies both pages of a spread
  together with cross-page attention [1].
* **Dewarping**, three families:
  * *Text-line models*: fit a smooth surface to the bend of detected text
    lines and remap. Matt Zucker's `page_dewarp` uses a cubic-sheet 3-D model
    [2] [3]. It works on text pages, but returns a cropped, black-and-white
    page, so it loses pictures, colour and margin notes. **Adopted** in a
    light form (`preprocess.dewarp`): a robust polynomial displacement
    surface fitted to the text-line curves of each page, applied to the
    colour image without cropping. CPU only, about 5 s a page, no model to
    download, and skipped on flat pages.
  * *Learned grid models*: UVDoc predicts a coarse 2-D/3-D grid and is small
    enough for CPU, with weights on GitHub [4] [5]; DocTr, DocGeoNet and
    newer models (DvD, a diffusion model [6]; axis-aligned dewarping [7];
    TADoc [8]) score better on the DocUNet benchmark. Worth adding as an
    optional backend for strongly curled or folded pages, where the text-line
    model has too little straight text to fit (title pages, picture pages).
  * Commercial scanners (and good practice when photographing) avoid most of
    the problem: flatten the book under glass, shoot straight down.

Extractor 2 builds on the page-structure step adapted from the `rh` scan
reader (spine and column gutters, roles, type size): it runs that step on
each page of a spread separately, after dewarping.

### 2. Layout: what is text, picture, caption, footnote, margin note

* **Tesseract page segmentation** (in use): good on plain columns, weak on
  text over pictures, captions beside figures and mixed-direction lines.
* **DocLayout-YOLO** [9] [10]: fast YOLO detector trained on diverse
  synthetic documents; classes include title, plain text, figure, caption,
  table, formula, footnote. A study on historical documents found
  YOLO-family and transformer detectors each win on different layouts [11].
  Recommended next step: use its boxes as the segment regions, and OCR
  inside them.
* **Surya** [12]: layout, reading order, line detection and OCR in one
  package; code Apache-2.0, weights free for personal use and small
  companies only; needs a running model server for the newest version.
* **PP-DocLayout / PaddleOCR-VL** [13]: layout model plus a 0.9B VLM;
  currently tops OmniDocBench (92.9) ahead of MinerU2.5 (90.7), dots.ocr
  (88.4) and Gemini 2.5 Pro (88.0). Hebrew support is not documented.
* **MinerU, Marker, Docling, olmOCR** [14]: full PDF-to-Markdown
  converters. Good for born-digital PDFs and reading text out, but they
  throw away the page geometry this project must keep, so they are
  references, not replacements.
* **Mixed-script lines** (a Hebrew word inside an English heading): adopted
  a word-level rule, so a line is translated when it has confident real
  English words, and kept when the "English" is Hebrew misread as Latin.

### 2b. Reading order, paragraphs and pages that run on (extractor 3)

The translator gets text only, so the reading order, the paragraph breaks and
the joins across columns and pages are all worked out here, from the ink:

* **Lines**: letters are smeared into line pieces; a gap is bridged when the
  lines above and below have letters in it (a word space) and not when the
  white runs down the page (a gutter). Lines stuck together by ascenders are
  cut at the white between them; a line box that still holds two rows (a
  drop capital) has its words read row by row.
* **Noise**: only the paper is read (a mask of the bright, colourless page,
  so a wooden table or a hand adds nothing), faint marks are dropped
  (show-through, the shadow of the next page), and so are long thin upright
  strokes (page edges, rules) that would tie columns together.
* **Streams**: blocks are grouped by type size. On a Talmud page the block
  with the most lines that has smaller-type blocks on both sides is the
  central text; the blocks beside it are the commentaries (by side), narrow
  outer columns are margin notes. Each stream is read and translated on its
  own.
* **Order**: Breuel's two rules [17] in the book's direction: a block comes
  before one below it that it overlaps, and before one wholly after it in
  the reading direction unless something below spans both.
* **Paragraphs**: a break after a short last line, before an indented,
  centred or spaced line, after a closing `:` in Hebrew. Indents and short
  lines are measured against the lines around them, so ragged pages and
  slanted photos do not break every line.
* **Running on**: the last paragraph of a stream runs on if its last line is
  full and has no closing stop; it is joined to the first paragraph of the
  stream of the same type size on the next page (the other side for a
  commentary), unless that one is indented or a heading.

Tested on the seven sample photos (Hebrew single pages and spreads, the
Sukkah daf, Sefer HaMakneh) and pages of the English sample book. Known
limits: the fold of a spread photographed at an angle with a dark spine is
often not found (each page is then read as part of one wide page; scanning
single pages, as the scanner app does, avoids this). Rashi script is now
read with DictaRashi (section 3).

### 3. Text recognition

* **Tesseract** `eng+heb` (in use). Known weak spots, all seen on the sample:
  pointed Hebrew (nikud, cantillation), italic fonts, curved lines.
  * Pointed verses: tesseract's Hebrew model is trained on unpointed text.
    Removing the small marks before OCR (adopted, `strip_points`) raised
    Hebrew word F1 from 0.54 to 0.87.
  * `tessdata_best` models: the packaged models are the `fast` ones.
    Measured on the eval set with extractor 3, `best` raises English word F1
    (0.973 -> 0.980 on pp34-35, 0.970 -> 0.971 on pp56-57) but lowers the
    re-read Hebrew verses (0.92 -> 0.73 with `best` heb, 0.87 with `best` eng
    and `fast` heb), so the default stays `fast`. A folder of models is used
    with `--tessdata-dir`, which until this change was silently ignored (it
    came after the config names, where tesseract reads it as a config file).
  * **DictaRashi** (Dicta, 2026) [15], adopted (`rashi.py`, `--rashi`): a
    tesseract LSTM model fine-tuned from `heb` on 1.34 M corrected lines of
    Rashi script from 118 books. Dicta's test set (1,120 lines): 0.62% CER,
    against 2.99% for the best of 31 other public tesseract Hebrew models and
    2.70% for the best of 8 frontier LLMs. CC BY-NC 4.0 (free commercial
    licences for small businesses on request), so it is downloaded on first
    use from a pinned commit and checked by SHA-256, never shipped here. It
    is a 3 MB model that runs on the CPU in tesseract 5; no GPU needed.
    For Hebrew books, the lines of every commentary stream (Rashi, Tosafot,
    margin notes) are re-read one at a time (`--psm 13`, as Dicta measured
    it), all lines of a page in one tesseract process. A line keeps the new
    reading unless the old one scores clearly better, by confidence cut down
    for characters that cannot be in Rashi script (`heb` reads Rashi aleph
    and shin as "6" and "5" and is often sure of it); `--rashi all` always
    takes it, `--rashi off` skips it. On the Sukkah daf photo: 198 of 233
    commentary lines changed; mean line confidence went from 45 to 66
    (Rashi), 42 to 69 (Tosafot) and 32 to 59 (margin notes), and spot checks
    read correctly, e.g. "כדשכמן כפרק ס"כ (יףקן" became "אמות כדאשכתן בפרק
    יוה"כ (יומא דף". About 2 s extra a daf. Mirrored brackets in its output
    are turned back when that balances them (rule taken from the
    ShuirimTranslator extractor). DictaRashi is worse than `heb` on pointed
    verses (0.946 -> 0.915 with extractor 2), so it is not used for those.
    The photo is 2576 px across a whole daf, so Rashi letters are 10-20 px
    high; lines that still read badly are mostly lines cut wrongly or too
    small. Single-page scans at full resolution should do much better.
  * **Word correction from the model's second choices** (ideas round 8,
    Fable; `lexicon.py`, `tools/build_lexicon.py`). DictaRashi has no
    dictionary, and its alternatives (`lstm_choice_mode=2`) hold the right
    letter for 96% of its single-letter errors. A word not in a
    12.6 M-word Sefaria frequency list (public domain / CC0 / CC-BY /
    CC-BY-SA versions only; test-set books left out, 6-gram leak check
    clean) is swapped for up to two of the model's own alternatives when
    that makes a common word. With a 2 px line crop (was max(4, 0.1 h)),
    Dicta's 14 pages: 0.75% -> 0.68% (crop) -> 0.54% CER (word list)
    -> 0.51% (a piece mostly inside a line's row is folded into it, not
    read twice: flow._absorb_inside) -> 0.49% (bracketed note numbers,
    (מג) (מד), chosen from the model's alternatives by their sequence on
    the page: lexicon.fix_markers) -> 0.44% (a short last word or stop,
    smaller than the speck limit, joins its line unless it lies past the
    column edge: flow._attach_small; Fable round 9).
  * **Vilna Shas eval** (`tools/eval_vilna.py`, Fable round 9): 30 real
    Romm Vilna pages from Sefaria's public scan bucket, scored order-free
    against Sefaria's Gemara / Rashi / Tosafot text of the daf (scans filed
    under a nearby daf are found by content). Baseline: 4.4% CER by whole
    line, 2.6% in 4-word chunks (reading alone). Biggest errors: lines run
    across a gutter into the next column, and commentary read by the
    square-type model (15% CER) instead of DictaRashi (1.7%).
    Synthetic corpus Rashi CER 5.4% -> 4.0% (optimistic: its text is from
    Sefaria too); square type, layout and the Messianic Temple eval
    unchanged. Tried and dropped: voting over 3-11 crops or binarisations,
    heb_rivok as a second opinion, final-letter rules, contrast and sharpen
    filters, confusion-pair fixes without the model's alternatives.
    Round 10: 4.4% -> 3.6% by line, 2.6% -> 2.2% by chunk. (1) On a Talmud
    page (square main text, Rashi-script commentary) every line is read
    twice, alone, by DictaRashi and by heb_rivok, and the better scoring
    reading kept (DictaRashi's unless heb_rivok scores 5 more): the stream a
    line was filed under no longer decides, since Tosafot under the Gemara
    is often filed as main text (rashi._apply_talmud; 4.4% -> 3.9%). A
    line read alone by heb_rivok also beats the page-wide reading on the
    Gemara (3.6% -> 3.3% by chunk). (2) Lines across a gutter: on a page
    of 3+ columns the cut now also fires where the line ends at the edge of
    the column just beside the gutter, and a short gutter (Tosafot beside
    Rashi for a few lines over the Gemara) is cut where its white runs
    straight down 4+ lines (flow.cut_at_channels). Rashi lines found 74% ->
    82%, Tosafot 75% -> 82%. Dicta (0.44%), the Messianic Temple eval and
    the synthetic corpus unchanged, its Rashi CER 4.0% -> 3.7%.
    Round 11 (Fable round 10). The eval now leaves out lines in type under
    0.75 of the commentary's (Rabbeinu Chananel, Gilyon haShas, Mesoret
    haShas: not in the reference, but they paraphrase the Gemara and some
    of their pieces matched it by chance, a third of all "errors"), and
    scores Bava Batra against the Rashbam. On that eval: round 10 3.87% ->
    3.10% by line, 1.95% -> 1.47% by chunk; round 11 -> 2.60% / 1.23%.
    (1) The Talmud rule also catches pages whose Rashi and Tosafot were
    filed under the main stream (rashi._square_share: 6%+ of long lines
    read clearly better by the square model; 6-26% on Vilna, 0-3% on
    Dicta's pages). (2) The two readings of each line are merged word by
    word (combine.py, a 15-feature logistic model trained on the Vilna
    pages; held out page by page it gave -0.10 pt, in-sample on Vilna
    more). Together 1.47% -> 1.29% by chunk. (3) A line tied to the line
    beside it by a reference printed in the gutter (Torah Or) is cut where
    the lines above and below show two columns (flow.cut_at_column_edges):
    -> 1.23%.
  * Verse pieces (extractor 3): a pointed verse is often found as several
    boxes. Boxes on the same or next line and close together are now read
    again as one box, which recovers the words between them: Hebrew verse
    F1 on pp56-57 0.874 -> 0.923 (extractor 2: 0.946).
* **Kraken / eScriptorium**: trainable line recognisers with right-to-left
  support; the route for manuscripts and handwriting, where a few dozen
  corrected pages train a model for one hand.
* **VLM OCR** (Claude, GPT, Gemini, Qwen-VL, olmOCR, GOT-OCR, dots.ocr,
  PaddleOCR-VL): reads fonts, italics, footnotes and handwriting far better
  than tesseract, but gives no reliable word positions. This pipeline
  already uses the best of both: tesseract finds *where* each segment is, and
  the vision model reads and translates the segment *from the image*, so OCR
  misreadings (like the italic `b` for `h`) do not reach the translation.

### 4. Handwriting and reader's marks

* Coloured pen and highlighter: separated by colour and put back on top of
  the new text (already in place in `render.py`).
* Pencil notes in the margin: OCR marks them as short, low-confidence words;
  the extractor trims them from text lines so they are not erased.
* Learned option for harder cases: a handwriting class in the layout model
  (DocLayout-YOLO can be fine-tuned with a few hundred boxes), or Kraken's
  line segmenter, which separates handwritten from printed lines.

### 5. Erasing and re-typesetting

* Current: OpenCV inpainting of the paper behind the erased text. Fine for
  plain paper.
* **LaMa** (big-lama) [16]: learned inpainting that holds up at high
  resolution; the choice when text sits on photos, gradients or coloured
  banners (like the chapter headers in the sample). Needs PyTorch and a
  200 MB model.

## Practical notes

* Tesseract's OpenMP threads thrash when several pages are OCR'd at once: a
  page took over 20 minutes instead of 10 seconds. The extractor now sets
  `OMP_THREAD_LIMIT=1` (the documented fix) unless it is already set.
* Cost: extractor 2 takes about 20-40 s a spread on one CPU core (dewarping
  about 5 s a page), against 10-20 s for extractor 1.

## What to adopt next, in order

1. A layout detector (DocLayout-YOLO) for regions, keeping tesseract for word
   boxes inside them: fixes captions, text over pictures and footnotes.
2. LaMa inpainting for text over pictures and banners.
3. UVDoc as a second dewarper for pages with little text or strong folds.
4. Kraken models when a book has handwriting (DictaRashi is in place for
   Rashi script).

## References

1. BookNet: Dual-Page Book Image Rectification via Cross-Page Attention. https://arxiv.org/html/2601.21938v1
2. M. Zucker, Page dewarping (2016). https://mzucker.github.io/2016/08/15/page-dewarping
3. page-dewarp (maintained Python package). https://github.com/lmmx/page-dewarp
4. UVDoc: Neural Grid-based Document Unwarping. https://arxiv.org/abs/2302.02887v2
5. UVDoc code and weights. https://github.com/tanguymagne/UVDoc
6. DvD: generative document dewarping via coordinates-based diffusion. https://arxiv.org/html/2505.21975v2
7. Axis-Aligned Document Dewarping. https://arxiv.org/html/2507.15000v2
8. TADoc: Robust Time-Aware Document Image Dewarping. https://arxiv.org/html/2508.06988v1
9. DocLayout-YOLO. https://arxiv.org/html/2410.12628v1
10. DocLayout-YOLO paper page. https://huggingface.co/papers/2410.12628
11. From Codicology to Code: transformer and YOLO detectors for historical layout. https://arxiv.org/pdf/2506.20326
12. Surya (OCR, layout, reading order). https://github.com/datalab-to/surya
13. PaddleOCR-VL. https://arxiv.org/pdf/2510.14528
14. MinerU2.5. https://arxiv.org/pdf/2509.22186
15. DictaRashi: a state-of-the-art OCR model for Rashi script. https://arxiv.org/pdf/2611.29760
16. LaMa: Resolution-robust large mask inpainting with Fourier convolutions. https://github.com/advimman/lama
17. T. M. Breuel, "Two geometric algorithms for layout analysis", Document Analysis Systems V (DAS 2002), LNCS 2423.
