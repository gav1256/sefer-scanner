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

# known-texts.tsv.gz

Texts a printed page often carries word for word (`ref<TAB>pointed text`,
one verse a line, gzip, 1.3 MB), used by `sefer_ocr/known.py` to correct
lines that read as one of them: Tanakh, "Tanach with Nikkud" (the
Westminster Leningrad Codex, public domain, https://tanach.us), vowels
kept and cantillation dropped; and Targum Onkelos on the Torah, "Torat
Emet" (CC BY-NC; this program is not for commercial use). Both from
Sefaria's exports; built with `tools/build_known.py`.

# doubt.json

Coefficients of the word-doubt rule (`sefer_ocr/doubt.py`): one logistic
rule for words the page reader read and one for words a line reader read
(DictaRashi, a tuned reader, a Talmud page's merged reading), the limit
from which a word is listed as unclear, and how many words each was fitted
on. Numbers only: no page image, no text. Made by `tools/train_doubt.py`
from Dicta's Rashi test pages, Vilna Talmud pages and synthetic pages
(clean, and worn to phone quality); rerun it after the feature list in
`doubt.py` changes.
