# Layout corpus scorer

`eval_layout.py SYNTH WORK` scores a work folder read by `sefer-ocr extract`
against synthetic sefer pages with exact ground truth (`pNNN.gt.json`: every
printed line with its text, box, stream, paragraph and role): lines found,
lines read across a gutter, stream assignment, reading order, paragraph
breaks, paragraphs joined over a column and over a page, head and heading
roles, the running head's word order, page numbers, and OCR error rate.

The page generator itself is kept privately with the model-training tools;
`tools/regress.py` uses it when `SEFER_OCR_TRAINING` points at that folder,
and skips the synthetic set otherwise.
