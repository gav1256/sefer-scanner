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


def test_corrections_reach_the_lines_and_survive_a_rebuild_of_the_segment_text():
    from sefer_ocr.layout import join_lines
    layout = {"segments": [{"id": "s1", "kind": "text", "text": "The Ternp1e courtyard had gates on all sides",
                            "lines": [{"text": "The Ternp1e courtyard", "conf": 70},
                                      {"text": "had gates on all sides", "conf": 92}]}]}
    reconcile(layout, ["The Temple courtyard", "had gates on all sides"])
    s1 = layout["segments"][0]
    assert s1["lines"][0]["text"] == "The Temple courtyard" and s1["lines"][0]["text_ocr"] == "The Ternp1e courtyard"
    assert "text_ocr" not in s1["lines"][1]          # nothing changed in it
    # a later pass builds the segment text from the lines again: the correction is still there
    assert join_lines(l["text"] for l in s1["lines"]) == s1["text"] == "The Temple courtyard had gates on all sides"


def test_repeated_lines_are_matched_to_the_one_printed_in_the_same_place():
    # the same words twice on the page; OCR misread a different word in each
    # copy, and our segments come lower one first (another column order)
    low = {"id": "s1", "kind": "text", "text": "x", "lines": [
        {"text": "and he said to hirn", "conf": 60, "bbox": [100, 800, 500, 830]}]}
    high = {"id": "s2", "kind": "text", "text": "x", "lines": [
        {"text": "and he said to him", "conf": 60, "bbox": [100, 100, 500, 130]}]}
    layer = ["and he said to him:", "and he said to him"]
    boxes = [[0.1, 0.1, 0.5, 0.13], [0.1, 0.8, 0.5, 0.83]]
    lay = {"size": [1000, 1000], "segments": [low, high]}
    reconcile(lay, layer, layer_boxes=boxes)
    assert low["text_layer"] == "and he said to him" and high["text_layer"] == "and he said to him:"
    # without places it is first come, first served, as before
    import copy
    lay2 = {"size": [1000, 1000], "segments": copy.deepcopy([low, high])}
    for s in lay2["segments"]:
        s.pop("text_layer", None)
    reconcile(lay2, layer)
    assert lay2["segments"][0]["text_layer"] == "and he said to him:"


def test_pdf_lines_gives_each_line_its_place_on_the_page(tmp_path):
    import pymupdf
    from sefer_ocr.textlayer import pdf_lines
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=600)
    page.insert_text((40, 60), "first line of the page")
    page.insert_text((40, 540), "last line of the page")
    doc.save(tmp_path / "t.pdf")
    assert pdf_lines(tmp_path / "t.pdf") == [["first line of the page", "last line of the page"]]
    (t1, b1), (t2, b2) = pdf_lines(tmp_path / "t.pdf", boxes=True)[0]
    assert t1.startswith("first") and b1[1] < 0.15 and b2[3] > 0.85 and 0.05 < b1[0] < 0.2
