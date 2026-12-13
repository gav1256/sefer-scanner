# Layout corpus: many sefer pages with exact ground truth

Wikimedia scans could not be fetched from the build machine, so this
generates sefer pages from Sefaria text instead and scores extractor 3 on
them. Nothing from a book is kept in the repo: texts are fetched when
`synth.py` runs and cached in `~/.cache/sefaria-texts`.

* `synth.py OUT` sets 68 pages in 17 books, right to left and justified, the
  way sefarim are printed: one-column prose with chapter headings and
  footnotes (Mesilat Yesharim), two columns with siman headings and seif
  letters (Kitzur Shulchan Aruch), Vilna-style Talmud pages (Gemara in the
  middle, Rashi and Tosafot in Rashi script round it, column titles, the
  daf at the corner), and Chumash with Rashi in two columns below. Running
  heads come in pieces with the page number (digits or Hebrew letters) at
  the outer corner. Each page is then made about as clean as a vFlat scan
  (a hair of skew, soft focus, noise, paper tone, uneven light, JPEG).
  `pNNN.gt.json` has every printed line: text, box, stream, paragraph
  (ids run across columns and pages) and role.
* `eval_layout.py SYNTH WORK` scores lines found, lines read across a
  gutter, stream assignment, reading order, paragraph breaks, paragraphs
  joined over a column and over a page, head and heading roles, the
  running head's word order, page numbers, and OCR error rate. "Lines
  across columns" counts only body and heading lines read together across
  a gutter; a head row (running title and page number, stored as separate
  lines in the ground truth) read as one line is counted apart, as "head
  rows joined". Before this split the metric read 1.2% for 0.1% real
  cases (rows above: old definition).

## Results (all 68 pages)

| | first run | round 2 | round 3 (paragraph continuation) |
|---|---|---|---|
| lines found | 97.6% | 97.7% | 98.5% |
| lines read across a column gutter | 3.4% | 1.2% | 1.2% |
| lines in the right stream | 87.6% | 96.1% | 97.1% |
| commentary streams split in two | | 6 of 114 | 1 of 114 |
| reading order | 96.6% | 98.3% | 99.6% |
| paragraph break F1 | 85.9 | 90.9 | 94.6 |
| paragraph joined over a column break | 21% | 53% | 87% |
| paragraph joined over a page break (recall) | | 25% | 100% (23 links for 20) |
| false headings (lines) | 152 | 47 | 7 |
| running head words in reading order | 76.5% | 97.1% | 97.1% |
| OCR character errors, square / Rashi script | 1.4% / 15.5% | 1.3% / 10.8% | 0.4% / 9.8% |

Round 2 is re-measured with the round 3 setup (Noto Rashi Hebrew Medium
stands in for Regular where the font package lacks it), so it differs a
little from the first report. On the real Messianic Temple pages
(tools/eval_ocr.py) round 3 keeps English word F1 at 0.973 / 0.974 and
raises Hebrew from 0.945 to 0.957.

Round 3 fixes, all deterministic: a short last line split at a word space
(lone word kept apart as a "column"); word spaces lining up over a few lines
(a river) taken for a gutter; a bold seif letter dropped as a speck and read
as a line of its own; a short commentary line measured large (brackets)
starting a new block and a new stream level; levels chained from commentary
to main text; paragraphs dropped after the first/last flags were set; two
columns out of step; a rule under the running head hiding the gutter
(and, for a head alone over the rule, the columns under it showing one);
a few lines of notes too few to make a type-size level of their own.

Gutter widths: the corpus has 50 px (two columns) and 30 px (Talmud)
gutters. Generated at 12 to 20 px as well (0.4 to 0.7 of a line box), round
3 reads as many or fewer lines across the gutter as round 2 down to 16 px
and about the same below (12 px Talmud 17 lines of 373 against 18;
14 px two columns 10 of 232 against 8).

Still weak: three false page links, one on a Chumash page and two between
Talmud commentary paragraphs that end on a full line (no rule can tell them
from a continuing one; the generated Talmud pages are not consecutive, so
in a real book such links may be right),
headings in two-column pages, and page numbers OCR drops (a lone digit).

## More book families (`synth_formats.py`)

`synth_formats.py OUT` sets pages of the other layouts Jewish books are
printed in, with the same ground truth and scan noise: surround pages
(Mishnah with Bartenura and Tosafot Yom Tov, Mishneh Torah with Maggid
Mishneh and Kesef Mishneh, Shulchan Aruch with Taz and Magen Avraham and
Be'er Hetev under a rule at the foot), Mikraot Gedolot (verses beside
Onkelos behind a column rule, Rashi in two columns, Ibn Ezra and Sforno
side by side under their titles, rules between the bands), siddur
(pointed prayers, centred headings, hymns in centred lines), pointed
Tanakh with cantillation in two columns, a whole book in Rashi script,
poetry and a verse play (Migdal Oz), and modern prose. Texts come from
Sefaria and from the Ben Yehuda Project (public-domain works;
`BENYEHUDA_API_KEY`).

Noto Rashi Hebrew has no punctuation glyphs, so `synth.py` sets
punctuation in Frank Ruehl beside it (earlier corpora drew boxes there).

| formats corpus (ALL) | before | after |
|---|---|---|
| stream right | 85.1% | 98.3% |
| streams split | 7/102 | 0/102 |
| para break F1 | 94.2 | 97.2 |
| column join | 28.6% | 100.0% |
| page link recall | 27.8% | 58.3% |
| false heads | 15 | 3 |
| false headings | 35 | 15 |

The 68-page corpus above is unchanged by these rules.

## Real scans of each family (`tools/eval_formats.py`)

`eval_formats.py --scans DIR --work DIR [--families a,b] [--score-only]`
reads 60 public-domain scans in 10 families (`tools/formats_manifest.json`
lists them by Wikimedia Commons file and page; the scans are not in this
repository) and scores them against Sefaria and Ben Yehuda text: 4-word
chunk character error, order-free, against every text printed on the
page (the main text and all its commentaries, chapter ±1), the share of
chunks matched, and the share of words found in the word list. Printed
editions differ from Sefaria's text (abbreviations, variants), so the
error rate has a floor well above the real misreading rate.
