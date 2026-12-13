"""Word correction from the model's alternatives (lexicon.py)."""
import gzip

from sefer_ocr import lexicon

HOCR = """<div class='ocr_page' id='page_1'>
<span class='ocrx_word' id='word_1_1' title='bbox 0 0 10 10; x_wconf 80'>
<span class='ocrx_cinfo' title='x_bboxes 0 0 1 1; x_conf 90'>כ</span>
<span class='ocrx_cinfo' id='lstm_choices_1_1_1'>
<span class='ocrx_cinfo' id='choice_1_1_1' title='x_confs 90.0'>כ</span>
</span>
<span class='ocrx_cinfo' title='x_bboxes 0 0 1 1; x_conf 70'>ח</span>
<span class='ocrx_cinfo' id='lstm_choices_1_1_2'>
<span class='ocrx_cinfo' id='choice_1_1_2' title='x_confs 70.0'>ח</span>
<span class='ocrx_cinfo' id='choice_1_1_3' title='x_confs 40.0'>ת</span>
</span>
<span class='ocrx_cinfo' title='x_bboxes 0 0 1 1; x_conf 95'>ו</span>
<span class='ocrx_cinfo' id='lstm_choices_1_1_4'>
<span class='ocrx_cinfo' id='choice_1_1_4' title='x_confs 95.0'>ו</span>
</span>
<span class='ocrx_cinfo' title='x_bboxes 0 0 1 1; x_conf 95'>ב</span>
<span class='ocrx_cinfo' id='lstm_choices_1_1_5'>
<span class='ocrx_cinfo' id='choice_1_1_5' title='x_confs 95.0'>ב</span>
</span>
</span>
<span class='ocrx_word' id='word_1_2' title='bbox 0 0 10 10; x_wconf 60'>
<span class='ocrx_cinfo' title='x_bboxes 0 0 1 1; x_conf 60'>ל</span>
<span class='ocrx_cinfo' id='lstm_choices_1_2_1'>
<span class='ocrx_cinfo' id='choice_1_2_1' title='x_confs 60.0'>ל</span>
</span>
<span class='ocrx_cinfo' title='x_bboxes 0 0 1 1; x_conf 60'>ו</span>
<span class='ocrx_cinfo' id='lstm_choices_1_2_2'>
<span class='ocrx_cinfo' id='choice_1_2_2' title='x_confs 60.0'>ו</span>
</span>
</span>
</div>"""


def test_parse_hocr_letters_and_alternatives():
    (words,) = lexicon.parse_hocr(HOCR)
    assert [c for c, _ in words] == [80.0, 60.0]
    assert "".join(ch for ch, _ in words[0][1]) == "כחוב"
    assert words[0][1][1][1] == [("ח", 70.0), ("ת", 40.0)]


def test_fix_word_uses_model_alternatives_only():
    (words,) = lexicon.parse_hocr(HOCR)
    lex = {"כתוב": 5000, "לו": 900}
    assert lexicon.line_text(words, lex) == ("כתוב לו", 70.0)
    # a word in the list is never changed
    assert lexicon.line_text(words, {"כחוב": 3, "כתוב": 5000})[0] == "כחוב לו"
    # no list: the reading as it is
    assert lexicon.line_text(words, None)[0] == "כחוב לו"
    # the right word needs a letter the model never proposed: unchanged
    assert lexicon.line_text(words, {"כתוכ": 5000})[0] == "כחוב לו"


def test_load_reads_gzip_list(tmp_path):
    p = tmp_path / "w.tsv.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.write("# header\nכתוב\t12\nלו\t3\n")
    assert lexicon.load(p) == {"כתוב": 12, "לו": 3}


def _w(text, alts=None):
    """A word lattice: each letter sure of itself, except those in ALTS
    ({index: [(letter, conf)]}, top choice first)."""
    alts = alts or {}
    return (90.0, [(c, alts.get(k, [(c, 95.0)])) for k, c in enumerate(text)])


def test_gematria():
    assert lexicon.gematria("נג") == 53
    assert lexicon.gematria("טו") == 15
    assert lexicon.gematria("גנ") is None   # letters must fall in value
    assert lexicon.gematria("שם") == 340


def test_note_numbers_are_read_by_their_sequence():
    # (סג) for (מג), the model's second choice for its first letter
    line = [_w("(סג)", {1: [("ס", 96.0), ("מ", 58.0)]}), _w("טעם"), _w("(מד)"), _w("(מה)"), _w("(מו)")]
    assert lexicon.fix_markers([line]) == 1
    assert lexicon.line_text(line, None)[0] == "(מג) טעם (מד) (מה) (מו)"


def test_a_bracketed_word_and_a_fresh_list_are_left_alone():
    line = [_w("(א)"), _w("(ב)"), _w("(שם)", {1: [("ש", 90.0), ("ג", 30.0)]}), _w("(ג)"), _w("(א)"), _w("(ב)")]
    assert lexicon.fix_markers([line]) == 0
