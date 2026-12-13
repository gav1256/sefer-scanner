# hebrew-words.tsv.gz

Hebrew word counts (`word<TAB>count`, gzip; 176,862 words seen at least
twice in 12.6 million words) used by `sefer_ocr/lexicon.py` to correct
misread words. It holds no running text: no sentence of any book can be
read back from it.

Built with `tools/build_lexicon.py` from classical Hebrew texts on Sefaria
(https://www.sefaria.org): the Bavli with Rashi and Tosafot, Tanakh, Torah
commentaries, Midrash, Shulchan Arukh and commentaries, Rambam, responsa
and musar. Only versions in the public domain or under CC0, CC-BY or
CC-BY-SA were used (by words: public domain 8.3 M, CC-BY-SA 2.4 M,
mostly Wikisource, CC0 1.6 M, CC-BY 0.3 M). The counts are shared under
CC BY-SA 4.0, with credit to Sefaria and the Wikisource contributors.
Books with pages in the Dicta Rashi test set are left out, so
`tools/eval_dicta_rashi.py` measures the correction honestly.
