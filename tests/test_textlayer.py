"""vFlat-style PDFs with their own OCR text layer: word-level merging."""

from sefer_ocr.textlayer import logical_order, merge_line, plausible, reconcile


def test_plausible_words():
    assert plausible("Temple") > plausible("Ternp1e")
    assert plausible("שלום") > plausible("םולש")  # final letter at the start = reversed
    assert plausible("ירושלים") > plausible("ירושלימ")
    assert plausible("שלוםabc") < 0.5


def test_visual_hebrew_back_to_reading_order():
    assert logical_order("םולש") == "שלום"
    assert logical_order("ןהכה 12 ק\"רפ") == "פר\"ק 12 הכהן"


def test_merge_keeps_better_word_each_side():
    # our OCR misread one English word on an unsure line: the text layer fixes it
    text, n = merge_line("The Ternp1e courtyard was surrounded", 70, "The Temple courtyard was surrounded")
    assert text == "The Temple courtyard was surrounded" and n == 1
    # the text layer reversed a Hebrew word: ours stays
    text, n = merge_line("the word שלום here", 90, "the word םולש here")
    assert text == "the word שלום here" and n == 0
    # same letters, but the text layer kept the vowel points: take them
    text, _ = merge_line("בראשית ברא", 90, "בְּרֵאשִׁית ברא")
    assert text.startswith("בְּרֵאשִׁית")


def test_reconcile_page_and_reversed_lines():
    layout = {"segments": [
        {"id": "s1", "kind": "text", "text": "The Ternp1e courtyard had gates",
         "lines": [{"text": "The Ternp1e courtyard had gates", "conf": 70}]},
        {"id": "s2", "kind": "keep", "text": "פסוק", "lines": [{"text": "פסוק", "conf": 90}]},
    ]}
    st = reconcile(layout, ["unrelated header line", "The Temple courtyard had gates"])
    s1 = layout["segments"][0]
    assert s1["text"] == "The Temple courtyard had gates"
    assert s1["text_ocr"].startswith("The Ternp1e") and st["words_changed"] == 1
    assert "text_ocr" not in layout["segments"][1] and layout["text_layer"]["matched"] == 1
