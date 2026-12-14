"""Reading order, paragraphs and page-to-page links on synthetic pages
(black bars for words), so no book text or scans are needed."""
import re

import numpy as np

from sefer_ocr import flow

XH = 20          # letter height
PITCH = 40       # line to line
NONE = re.compile(r"$^")


def draw_line(ink, x0, x1, y, word=70, space=14):
    """A line of 'words' from x0 to x1 (bars of letter height)."""
    x, k = x0, y // PITCH
    while x + 20 <= x1:
        # word lengths vary from line to line, as in print: spaces that line
        # up down the page would read as a column gutter
        w = min(word - 30 + (k * 37) % 61, x1 - x)
        ink[y:y + XH, x:x + w] = 255
        x += w + space
        k += 3
    # justified: the line is flush with both edges
    ink[y:y + XH, x0:x0 + 20] = 255
    ink[y:y + XH, x1 - 20:x1] = 255


def column(ink, x0, x1, y0, n, short=(), indent=(), rtl=True):
    """n lines; lines in `short` end early, lines in `indent` start late
    (both measured on the reading side)."""
    for i in range(n):
        a, b = x0, x1
        if i in short:
            a, b = (x1 - (x1 - x0) // 3, x1) if rtl else (x0, x0 + (x1 - x0) // 3)
        if i in indent:
            a, b = (a, b - 60) if rtl else (a + 60, b)
        draw_line(ink, a, b, y0 + i * PITCH)


def page(two_columns=True, rtl=True):
    ink = np.zeros((1400, 1100), np.uint8)
    if two_columns:
        # right column: a paragraph ending on a short line, then one that runs
        # to the foot of the column; left column carries it on, then ends open
        column(ink, 600, 1000, 100, 24, short=(9,), rtl=rtl)
        column(ink, 100, 500, 100, 24, short=(14,), rtl=rtl)
    else:
        column(ink, 100, 1000, 100, 24, short=(9,), rtl=rtl)
    return ink


def analyse(ink, rtl=True):
    return flow.analyse_page(ink, [], "rtl" if rtl else "ltr", NONE, NONE, 0, 0, ())


def main_paras(r):
    return [p for p in r["paragraphs"] if not p.get("role")]


def test_rtl_reads_right_column_first():
    r = analyse(page())
    ps = main_paras(r)
    assert len(ps) == 3
    xs = [p["segs"][0]["bbox"][0] for p in ps]
    assert xs[0] > 550 and xs[1] > 550 and xs[2] < 550
    # the second paragraph runs from the right column into the left one
    assert len({sg["bbox"][0] > 550 for sg in ps[1]["segs"]}) == 2


def test_ltr_reads_left_column_first():
    r = analyse(page(rtl=False), rtl=False)
    ps = main_paras(r)
    assert ps[0]["segs"][0]["bbox"][0] < 550


def test_open_end_and_fresh_start():
    ps = main_paras(analyse(page()))
    assert not ps[0]["open_end"]                 # ends on a short line
    assert ps[1]["starts_fresh"]
    assert ps[-1]["open_end"]                     # last line is full: runs over the page


def test_columns_do_not_join_across_gutter():
    r = analyse(page())
    for p in r["paragraphs"]:
        for sg in p["segs"]:
            for ln in sg["lines"]:
                x0, _, x1, _ = ln["bbox"]
                assert x1 - x0 < 600


def test_link_pages_joins_open_paragraph_to_continuation():
    a = analyse(page())
    nxt = np.zeros((1400, 1100), np.uint8)
    # next page: first line is full width, no indent: a continuation
    column(nxt, 100, 1000, 100, 20, short=(5,))
    b = analyse(nxt)

    def as_page(key, r):
        return {"key": key, "streams": [s for s in r["streams"] if s["level"] >= 0],
                "paragraphs": {p["id"]: p for p in r["paragraphs"]}}
    links = flow.link_pages([as_page("a", a), as_page("b", b)])
    assert len(links) == 1
    assert links[0][0].startswith("a/") and links[0][1].startswith("b/")


def test_split_text_by_room_and_markup():
    text = "one two three four. five six **seven eight** nine ten"
    parts = flow.split_text(text, [1, 1])
    assert len(parts) == 2
    assert " ".join(parts).replace("**", "") == text.replace("**", "")
    for p in parts:
        assert p.count("**") % 2 == 0
    assert flow.split_text("x", [3]) == ["x"]


def test_direction_of():
    assert flow.direction_of("Hebrew") == "rtl"
    assert flow.direction_of("English") == "ltr"


def test_indent_under_open_line_is_not_a_new_paragraph():
    # Hebrew sefer style: a large opening word, and the line under the first
    # one set in from the right. The first line stops mid-sentence, so the
    # indent is style, not a new paragraph; an indent after a closed line is.
    def ln(y, x0, x1, text):
        return flow.Line([x0, y, x1, y + 30], 20.0, 30, text)
    lines = [ln(0, 100, 900, "אאא בבב גגג. דדד ההה"),
             ln(45, 100, 820, "ווו זזז חחח טטט"),
             ln(90, 100, 900, "ייי כככ לגג ממם ננן."),
             ln(135, 100, 820, "ססס עעע פפפ צצצ"),
             ln(180, 100, 900, "קקק רררר שששש תתתת")]
    paras = flow.paragraphs([flow.Block(lines)], "rtl", (":",))
    assert [len(p) for p in paras] == [3, 2]


def test_justified_heading_over_each_column_stays_in_its_column():
    """A heading line set justified across its column, with word spaces as
    wide as the gutter, over each of two columns: each heading is one line
    in its own column, not pieces, and not one line across both columns."""
    ink = np.zeros((1400, 1100), np.uint8)
    for x0, x1 in ((600, 1000), (100, 500)):
        # three words spread over the column, with 60-100 px between them
        for a, b in ((x0, x0 + 90), (x0 + 170, x0 + 250), (x1 - 80, x1)):
            ink[60:60 + XH, a:b] = 255
        column(ink, x0, x1, 120, 20)
        # thin white columns down the text under the middle of each heading
        # space (between letters, as in print): the ink alone shows a
        # channel there, as it does for a gutter
        for g in (x0 + 128, x1 - 122):
            ink[120:260, g:g + 5] = 0
    lines, _, _ = flow.find_lines(ink)
    heads = sorted((l.bbox for l in lines if l.bbox[1] < 100), key=lambda b: b[0])
    assert len(heads) == 2
    assert abs(heads[0][0] - 100) < 5 and abs(heads[0][2] - 500) < 5
    assert abs(heads[1][0] - 600) < 5 and abs(heads[1][2] - 1000) < 5
    r = analyse(ink)
    order = [p["segs"][0]["bbox"] for p in main_paras(r)]
    # the right column (with its heading) is read before the left one
    assert order[0][0] >= 590


def test_first_line_of_two_columns_under_full_width_text_is_cut_at_the_gutter():
    """Two columns start under a paragraph set across the whole width. The
    lines above run through the gutter, so the ink alone does not show it
    on the columns' first line; the lines under it stand in two columns."""
    ink = np.zeros((1400, 1100), np.uint8)
    column(ink, 100, 1000, 100, 6)            # full width
    for i in range(6):  # with letters, not a word space, over the gutter below
        ink[100 + i * PITCH:100 + i * PITCH + XH, 490:550] = 255
    # first lines of the columns: the gutter (500-540) is as wide as the
    # word spaces of the text above
    for x0, x1 in ((540, 1000), (100, 500)):
        column(ink, x0, x1, 360, 12)
        for i in range(12):  # a solid last word: no river of word spaces down the column
            ink[360 + i * PITCH:360 + i * PITCH + XH, x1 - 60:x1] = 255
    lines, _, _ = flow.find_lines(ink)
    first = sorted((l.bbox for l in lines if 350 < l.bbox[1] < 380), key=lambda b: b[0])
    assert len(first) == 2
    assert first[0][2] <= 510 and first[1][0] >= 530


def test_first_column_line_is_cut_at_tight_leading(monkeypatch):
    """The same at tighter line spacing, where the rows next to the first
    one are also joined at first: they are cut one after another."""
    import sys
    monkeypatch.setattr(sys.modules[__name__], "PITCH", 30)
    ink = np.zeros((1400, 1100), np.uint8)
    column(ink, 100, 1000, 100, 6)
    for i in range(6):
        ink[100 + i * 30:100 + i * 30 + XH, 490:550] = 255
    for x0, x1 in ((540, 1000), (100, 500)):
        column(ink, x0, x1, 320, 12)
        for i in range(12):
            ink[320 + i * 30:320 + i * 30 + XH, x1 - 60:x1] = 255
    lines, _, _ = flow.find_lines(ink)
    assert not [l.bbox for l in lines if l.bbox[1] >= 315 and l.bbox[0] < 450 and l.bbox[2] > 600]


def test_heading_across_both_columns_is_not_cut_at_the_gutter():
    """A heading centred over two columns, with a word space where the
    gutter runs below it, stays one line."""
    ink = np.zeros((1400, 1100), np.uint8)
    column(ink, 100, 1000, 100, 5)
    for i in range(5):
        ink[100 + i * PITCH:100 + i * PITCH + XH, 490:550] = 255
    ink[310:310 + XH, 300:505] = 255
    ink[310:310 + XH, 535:800] = 255
    for x0, x1 in ((540, 1000), (100, 500)):
        column(ink, x0, x1, 370, 10)
        for i in range(10):
            ink[370 + i * PITCH:370 + i * PITCH + XH, x1 - 60:x1] = 255
    lines, _, _ = flow.find_lines(ink)
    assert [l.bbox[0::2] for l in lines if abs(l.bbox[1] - 310) < 5] == [[300, 800]]


def test_lone_line_across_the_gutter_starts_a_new_paragraph():
    def ln(y, x0, x1, text):
        return flow.Line([x0, y, x1, y + 30], 20.0, 30, text)
    right = flow.Block([ln(0 + 45 * i, 600, 1000, "אאא בבב גגג") for i in range(4)])
    head = flow.Block([ln(0, 100, 500, "דדד ההה ווו")])
    paras = flow.paragraphs([right, head], "rtl", (":",))
    assert len(paras) == 2


def test_columns_with_short_lines_beside_the_gutter_stay_apart():
    """Two columns whose lines next to the gutter are mostly short last lines
    of paragraphs: few rows near the gutter have text on both sides, so the
    ink test looks further up and down before it calls the white a word
    space, and the page-wide gutter cuts what is left."""
    ink = np.zeros((1400, 1100), np.uint8)
    # right column: every other line short (ends far from the gutter)
    column(ink, 600, 1000, 100, 24, short=tuple(range(0, 24, 2)))
    column(ink, 100, 550, 100, 24)
    lines, _, _ = flow.find_lines(ink)
    assert not [l.bbox for l in lines if l.bbox[0] < 540 and l.bbox[2] > 610]


def test_page_gutter_cuts_the_top_row_of_two_columns():
    """The first row of two columns right under a running head: the head
    runs across the gutter, so only the white running down the page shows
    the gutter there."""
    ink = np.zeros((1400, 1100), np.uint8)
    ink[40:60, 300:800] = 255  # head across the middle
    for x0, x1 in ((560, 1000), (100, 520)):
        column(ink, x0, x1, 100, 28)
    lines, _, xh = flow.find_lines(ink)
    gutters = flow.page_gutters(ink, [l.bbox for l in lines], PITCH, xh)
    assert gutters and 515 <= gutters[0][0] and gutters[0][1] <= 565
    assert not [l.bbox for l in lines if l.bbox[1] > 90 and l.bbox[0] < 500 and l.bbox[2] > 580]


def test_a_letter_a_word_space_from_its_line_joins_it():
    """A bold seif letter at the start of a line, a word space from the rest:
    a piece that narrow is never a column of its own."""
    ink = np.zeros((1400, 1100), np.uint8)
    column(ink, 100, 1000, 100, 20)
    for i in (3, 9, 15):  # the line starts with a lone letter, then a space
        y = 100 + i * PITCH
        ink[y:y + XH + 4, 100:1000] = 0
        ink[y:y + XH, 970:1000] = 255
        draw_line(ink, 100, 958, y)
    lines, _, _ = flow.find_lines(ink)
    assert not [l.bbox for l in lines if l.bbox[2] - l.bbox[0] < 60]


def test_chapter_title_under_the_head_row_is_not_a_running_head():
    """A running head, then a chapter title in larger type, then the text:
    the head row is the head; the title is a heading of the text."""
    ink = np.zeros((1400, 1100), np.uint8)
    ink[40:58, 400:700] = 255                  # running head
    ink[110:150, 420:680] = 255                # title, twice the letter height
    column(ink, 100, 1000, 200, 24)
    r = analyse(ink)
    roles = {s["role"] for s in r["paragraphs"] if s.get("role")}
    heads = [s for p in r["paragraphs"] if p.get("role") == "head" for s in p["segs"]]
    assert all(s["bbox"][1] < 100 for s in heads) and heads
    titles = [s for s in r["segments"] if 100 < s["bbox"][1] < 160]
    assert titles and titles[0]["role"] == "heading", roles


def test_portrait_image_is_one_page():
    from PIL import Image
    from sefer_ocr import preprocess
    im = np.full((1600, 1100, 3), 255, np.uint8)
    im[100:1500, 100:500] = 0    # two columns of "text", a blank down the middle
    im[100:1500, 600:1000] = 0
    assert preprocess.find_gutter(Image.fromarray(im)) is None


def _as_page(key, r):
    return {"key": key, "streams": [s for s in r["streams"] if s["level"] >= 0],
            "paragraphs": {p["id"]: p for p in r["paragraphs"]}}


def test_short_last_line_between_indented_lines_stays_whole():
    """A paragraph's two-word last line, between the indented first lines of
    the paragraphs around it, is one line: the white between its words lines
    up with nothing but the indents, and is not a gutter."""
    ink = np.zeros((1400, 1100), np.uint8)
    for i in range(12):
        y = 100 + i * PITCH
        if i in (4, 6):
            draw_line(ink, 100, 940, y)                   # indented first lines (rtl)
        elif i == 5:
            ink[y:y + XH, 880:954] = 255                  # "lone word."
            ink[y:y + XH, 966:1000] = 255                 # "word" at the column's start
        else:
            draw_line(ink, 100, 1000, y)
    lines, _, _ = flow.find_lines(ink)
    row = [l.bbox[0::2] for l in lines if abs(l.bbox[1] - (100 + 5 * PITCH)) < 5]
    assert row == [[880, 1000]]


def test_river_of_word_spaces_is_not_a_gutter():
    """Word spaces that happen to line up over a few lines leave a white
    channel a few pixels wide: not a gutter, so the last line stays whole."""
    ink = np.zeros((400, 1100), np.uint8)
    for i in range(4):
        y = 100 + i * PITCH
        # 14 px spaces, each a little further along: only 2 px of white
        # line up through all four lines
        ink[y:y + XH, 100:300 + 4 * i] = 255
        ink[y:y + XH, 314 + 4 * i:1000] = 255
    lines, _, _ = flow.find_lines(ink)
    assert [l.bbox[0::2] for l in lines] == [[100, 1000]] * 4


def test_seif_letter_read_apart_joins_its_line():
    """OCR reads a bold seif letter that the line finder dropped as a speck:
    it is hung on the line it starts, not made a line of its own."""
    ln = flow.Line([100, 200, 800, 230], 20.0, 30)
    word = {"left": 810, "top": 205, "width": 14, "height": 20, "text": "ז.", "conf": 92,
            "block_num": 1, "par_num": 1, "line_num": 1}
    ink = np.zeros((400, 1100), np.uint8)
    ink[205:225, 810:824] = 255
    out = flow.orphan_lines(ink, [ln], [word], "rtl")
    assert out == [] and ln.bbox == [100, 200, 824, 230] and ln.text.startswith("ז.")


def test_short_tail_of_other_size_stays_in_its_block():
    """A paragraph's short last line that measures large (a citation in
    brackets) stays in the block it ends, and the next line, in the
    block's own size, follows it there."""
    def ln(i, x0, body):
        return flow.Line([x0, 100 + 36 * i, 1000, 100 + 36 * i + 30], body, 30)
    lines = [ln(0, 300, 15.0), ln(1, 300, 15.0), ln(2, 300, 15.0), ln(3, 850, 25.0), ln(4, 300, 15.0)]
    blocks = flow.build_blocks(lines)
    assert len(blocks) == 1 and len(blocks[0].lines) == 5


def test_levels_do_not_chain_up_to_the_main_text():
    """Commentary blocks a little larger than most do not chain the
    commentary's size up to the main text's."""
    def blk(size, n, y):
        return flow.Block([flow.Line([100, y + 30 * i, 1000, y + 30 * i + 25], size, 25) for i in range(n)])
    blocks = [blk(15.0, 27, 0), blk(15.5, 14, 900), blk(16.0, 4, 1400), blk(17.0, 5, 1600),
              blk(20.0, 11, 2000)]
    assert len(flow._levels(blocks)) == 2


def test_stream_ends_recomputed_after_a_paragraph_is_dropped():
    """extract drops paragraphs OCR read nothing in: the one after a dropped
    first paragraph becomes first, with its own start flag back."""
    ps = [{"id": "p1", "segs": [{"text": "x", "lines": [{}]}], "starts_fresh": True, "open_end": False},
          {"id": "p2", "segs": [{"text": "aa bb cc", "lines": [{}, {}]}], "starts_fresh": False,
           "open_end": True}]
    st = [{"id": "0:0", "level": 0, "paragraphs": ["p1", "p2"]}]
    flow.mark_stream_ends(ps, st)
    assert ps[1]["starts_fresh"] and not ps[0]["open_end"]
    st[0]["paragraphs"] = ["p2"]
    flow.mark_stream_ends(ps[1:], st)
    assert ps[1]["first_in_stream"] and not ps[1]["starts_fresh"] and ps[1]["open_end"]


def test_link_pages_skips_a_stray_scrap_after_the_last_paragraph():
    """A lone word the layout put after the page's last paragraph does not
    stop that paragraph from running on to the next page."""
    a = analyse(page())
    st = [s for s in a["streams"] if s["level"] == 0][0]
    scrap = {"id": "p99", "stream": st["id"], "heading": False, "starts_fresh": True,
             "open_end": True, "segs": [{"text": "ה'", "lines": [{}]}]}
    a["paragraphs"].append(scrap)
    st["paragraphs"].append("p99")
    for p in a["paragraphs"]:
        if p["id"] in st["paragraphs"]:
            p.pop("own_starts_fresh", None), p.pop("own_open_end", None)
    flow.mark_stream_ends(a["paragraphs"], a["streams"])
    nxt = np.zeros((1400, 1100), np.uint8)
    column(nxt, 100, 1000, 100, 20, short=(5,))
    links = flow.link_pages([_as_page("a", a), _as_page("b", analyse(nxt))])
    assert len(links) == 1 and not links[0][0].endswith("/p99")


def test_running_head_over_a_rule_over_two_columns_stays_whole():
    """A running head centred over two columns, a rule under it: the word
    space in the head that sits over the gutter is a word space (the
    columns beyond the rule say nothing about the head's row)."""
    ink = np.zeros((1400, 1100), np.uint8)
    ink[60:60 + XH, 380:520] = 255                   # "running"
    ink[60:60 + XH, 545:700] = 255                   # "head", 25 px on, over the gutter
    ink[100:103, 100:1000] = 255                     # the rule
    for x0, x1 in ((540, 1000), (100, 505)):
        column(ink, x0, x1, 140, 20)
    lines, _, _ = flow.find_lines(ink)
    assert [l.bbox[0::2] for l in lines if l.bbox[1] < 90] == [[380, 700]]
    assert all(l.bbox[2] - l.bbox[0] < 500 for l in lines if l.bbox[1] > 130)


def test_small_note_size_is_a_level_of_its_own():
    """Three lines of notes clearly smaller than the text are their own
    level, though fewer than a stream usually needs."""
    def blk(size, n, y):
        return flow.Block([flow.Line([100, y + 30 * i, 1000, y + 30 * i + 25], size, 25) for i in range(n)])
    assert len(flow._levels([blk(20.0, 30, 0), blk(14.0, 3, 1000)])) == 2


def test_word_beside_a_line_across_a_gutter_is_not_hung_on_it():
    """A lone word at the edge of one column, a narrow gutter from a line of
    the other: it has its own column's lines above it, so it is not added
    to the other column's line."""
    left = [flow.Line([100, 100 + 40 * i, 480, 125 + 40 * i], 20.0, 25) for i in range(4)]
    right = flow.Line([500, 220, 900, 245], 20.0, 25)
    word = {"left": 440, "top": 222, "width": 40, "height": 20, "text": "סוף.", "conf": 92,
            "block_num": 1, "par_num": 1, "line_num": 1}
    ink = np.zeros((400, 1000), np.uint8)
    ink[222:242, 440:480] = 255
    lines = left[:3] + [right]
    out = flow.orphan_lines(ink, lines, [word], "rtl")
    assert right.bbox == [500, 220, 900, 245] and len(out) == 1


def test_lone_page_number_read_by_ocr_becomes_a_line():
    """A one-digit page number is too small for the line finder; OCR is sure
    of it, so it becomes a line of its own. A lone stop is not kept."""
    ink = np.zeros((1400, 1100), np.uint8)
    column(ink, 100, 1000, 200, 10)
    lines, _, _ = flow.find_lines(ink)
    digit = {"left": 1000, "top": 60, "width": 14, "height": 22, "text": "8", "conf": 93,
             "block_num": 9, "par_num": 1, "line_num": 1}
    stop = dict(digit, left=500, text=".", block_num=10)
    out = flow.orphan_lines(ink, lines, [digit, stop], "rtl")
    assert [l.text for l in out] == ["8"]


def test_first_and_last_word_of_a_line_go_back_to_it():
    """OCR puts a line's first and last words, which the line finder left
    out, in one line of its own: each goes back to the line beside it."""
    ln = flow.Line([200, 200, 800, 230], 20.0, 30)
    ws = [{"left": 810, "top": 205, "width": 14, "height": 20, "text": "ד.", "conf": 92},
          {"left": 170, "top": 205, "width": 22, "height": 20, "text": "ה'", "conf": 90}]
    for w in ws:
        w.update(block_num=1, par_num=1, line_num=1)
    ink = np.zeros((400, 1100), np.uint8)
    out = flow.orphan_lines(ink, [ln], ws, "rtl")
    assert out == [] and ln.bbox == [170, 200, 824, 230]


def test_centred_short_line_is_a_heading_in_body_size():
    """A short line centred over a column ("סימן ב" in bold body type) is a
    heading; the short last line of a paragraph, flush to the start, is not."""
    ink = np.zeros((1400, 1100), np.uint8)
    column(ink, 100, 1000, 100, 8, short=(7,))
    draw_line(ink, 480, 620, 100 + 9 * PITCH)        # centred
    column(ink, 100, 1000, 100 + 11 * PITCH, 8)
    r = analyse(ink)
    heads = [s for s in r["segments"] if s["role"] == "heading"]
    assert len(heads) == 1 and heads[0]["bbox"][0] >= 470


def test_dangling_bracket_closes_a_paragraph():
    """Rashi-script OCR reads a closing ':' as '[' or ']' glued to the last
    word: the paragraph ends there. A matched bracket does not close it."""
    assert flow.closes("ומתרגמינן רשוותיה]")
    assert flow.closes("והעני פטור[")
    assert not flow.closes("כמו שכתוב [שם] ולא")
    assert not flow.closes("(שבת דף קנ\"ו) ואמר")
    assert not flow.paragraph_open("סוף הדבור:", False, False, (":",))
    assert flow.paragraph_open("והיה כאשר", False, False, (":",))


def _blocks_of(x0, x1, y0, pitch, sizes, height=28, body=14.0):
    """Blocks of the given numbers of lines, stacked at one pitch (a
    paragraph break between blocks, no extra space)."""
    out, y = [], y0
    for n in sizes:
        out.append(flow.Block([flow.Line([x0, y + pitch * i, x1, y + pitch * i + height], body, height)
                               for i in range(n)]))
        y += pitch * n
    return out


def test_talmud_page_of_short_paragraphs_is_found_by_column_runs():
    """A Talmud page whose columns are all short paragraphs (no block of six
    lines): the blocks stacked in one column at one pitch are read as one
    column, so the central text and the commentaries beside it are found."""
    centre = _blocks_of(400, 700, 100, 50, [2, 2, 2, 2, 2], height=34, body=15.0)
    right = _blocks_of(720, 1000, 100, 36, [3, 2, 3, 3])
    left = _blocks_of(100, 380, 100, 36, [2, 3, 3, 3])
    body = centre + right + left
    assert flow.talmud_streams(body)
    assert all(b.level == 0 for b in centre)
    assert all(b.level == 1 and b.lane == "right" for b in right)
    assert all(b.level == 1 and b.lane == "left" for b in left)


def test_commentary_that_ends_high_on_a_talmud_page_does_not_run_on():
    """A commentary column that stops with white under it, while the central
    text runs on far below, ended there (its closing stop may be too small
    to read); a column with text under it may run on."""
    centre = _blocks_of(400, 700, 100, 50, [20])
    side = _blocks_of(720, 1000, 100, 36, [8])
    assert flow._room_below(side[0].lines[-1], centre + side)
    under = _blocks_of(720, 1000, 100 + 36 * 8, 36, [4])
    assert not flow._room_below(side[0].lines[-1], centre + side + under)
    assert not flow._room_below(centre[0].lines[-1], centre + side)


def test_side_commentary_does_not_run_on_into_the_next_central_text():
    """Rashi script measures like square type: a side column's open end is
    not continued by the central text of the next page."""
    st = {"size": 9.0, "lane": "right", "level": 1}
    centre = {"size": 10.0, "lane": "", "level": 0}
    other_side = {"size": 10.0, "lane": "left", "level": 1}
    assert flow._match_stream(st, [centre]) is None
    assert flow._match_stream(st, [centre, other_side]) is other_side


def test_widely_spaced_verses_are_a_level_over_close_set_commentary():
    """Verses a little larger than the commentary under them (closer in size
    than LEVEL_STEP) but set at twice its line spacing are a level of their
    own; at the same spacing the same sizes stay one level."""
    def blk(size, n, y, pitch):
        return flow.Block([flow.Line([100, y + pitch * i, 1000, y + pitch * i + 30], size, 30)
                           for i in range(n)])
    rashi = [blk(15.0, 4, 1000, 36), blk(16.0, 27, 1200, 36), blk(17.0, 32, 1200, 36)]
    assert len(flow._levels([blk(20.0, 11, 100, 70)] + rashi)) == 2
    assert len(flow._levels([blk(20.0, 11, 100, 36)] + rashi)) == 1


def test_a_few_close_set_lines_under_the_verses_are_a_level():
    """Three lines of commentary under the verses on a page that is mostly
    verses: a little smaller (under LEVEL_STEP apart) but set at half the
    verses' line spacing, so a level of their own."""
    def blk(size, n, y, pitch):
        return flow.Block([flow.Line([100, y + pitch * i, 1000, y + pitch * i + 30], size, 30)
                           for i in range(n)])
    assert len(flow._levels([blk(19.0, 11, 100, 70), blk(16.0, 3, 1000, 36)])) == 2
    assert len(flow._levels([blk(19.0, 11, 100, 70), blk(16.0, 3, 1000, 60)])) == 1


def test_page_whose_kind_differs_from_the_book_is_flagged_for_review():
    kinds = {f"p{i}/0": "talmud" for i in range(4)}
    kinds["p4/0"] = "plain"
    assert flow.pages_to_review(kinds) == ["p4/0"]
    # no clear majority (a book that changes layout): nothing flagged
    assert flow.pages_to_review({"a/0": "talmud", "b/0": "plain", "c/0": "plain", "d/0": "talmud"}) == []


def _stuck_lines(n_lines: int, width: int, line_pitch: int, body: int = 20, bridge: int = 4) -> np.ndarray:
    """n lines of solid letter bodies, each tied to the next by a thin stroke
    (a descender meeting an ascender)."""
    ink = np.zeros((n_lines * line_pitch + 20, width + 20), np.uint8)
    for k in range(n_lines):
        y = 10 + k * line_pitch
        ink[y:y + body, 10:10 + width] = 255
        if k + 1 < n_lines:
            ink[y + body:y + line_pitch, 12:12 + bridge] = 255
    return ink


def test_split_tall_finds_lines_set_tighter_than_the_page():
    # three lines 36 px apart where the page's lines are 46 px apart:
    # 108 px reads as two lines by height, but holds three
    ink = _stuck_lines(3, 120, 36)
    box = [10, 10, 130, 10 + 2 * 36 + 20]
    parts = flow._split_tall(ink, box, 46.0)
    assert len(parts) == 3
    assert [p[1] for p in parts] == sorted(p[1] for p in parts)


def test_split_tall_cuts_a_narrow_line_end_piece():
    # a word at a line end whose descender meets the ascender below: the
    # thin stroke is a large share of so narrow a piece
    ink = _stuck_lines(2, 30, 36, bridge=5)
    # open letters: a full stroke on top, thin strokes under it
    for y in (10, 46):
        ink[y + 5:y + 20, 20:40] = 0
    box = [10, 10, 40, 10 + 36 + 20]
    parts = flow._split_tall(ink, box, 37.5)
    assert len(parts) == 2
    assert parts[0][3] <= parts[1][1]


def test_a_piece_inside_a_lines_box_is_folded_into_it():
    # a word left on its own inside a line's box would be read twice
    line, word, below = [100, 400, 900, 444], [300, 402, 380, 452], [100, 452, 900, 496]
    out = flow._absorb_inside([word, line, below])
    assert sorted(out) == [[100, 400, 900, 452], below]


def test_a_pointed_verse_is_not_scored_as_junk_and_stays_square_type():
    from sefer_ocr import rashi
    verse = "מִן הַמֵּצַר קָרָאתִי יָּהּ"
    assert rashi.score(verse, 80) == 80
    assert rashi._pointed(verse)
    # a stray mark or two on an unpointed Rashi line does not count
    assert not rashi._pointed("ויש לדקדק בהנך תלת בבי חלוקות דנקיט ְ ָ ִ")


def test_a_piece_reaching_past_a_line_or_holding_its_first_word_is_folded_in():
    # Dicta 004_p2: a piece 2 px past the line's end; 002_p6: a piece with
    # the line's first word, which the line's box lost
    line = [101, 1626, 755, 1657]
    assert flow._absorb_inside([line, [588, 1627, 757, 1656]]) == [[101, 1626, 757, 1657]]
    line = [878, 1678, 1553, 1723]
    assert flow._absorb_inside([line, [1505, 1679, 1616, 1715]]) == [[878, 1678, 1616, 1723]]
    # a line of the next column in the same row stays apart
    other = [92, 1679, 838, 1726]
    assert sorted(flow._absorb_inside([line, other])) == [other, line]


def test_a_short_last_word_joins_its_line_but_a_margin_note_does_not():
    xh = 20
    lines = [[100, 100, 900, 130], [60, 140, 900, 170], [60, 180, 900, 210]]
    # a short word ('לי') a word space past the first line's end, where
    # the lines below end too: it joins
    out = flow._attach_small(lines, [[70, 104, 90, 128]], xh)
    assert out[0] == [70, 100, 900, 130]
    # a note beyond the column edge the other lines keep stays out
    out = flow._attach_small(lines, [[20, 144, 40, 166]], xh)
    assert out == lines
    # a speck far from any line stays out
    assert flow._attach_small(lines, [[400, 300, 410, 310]], xh) == lines


def test_short_gutter_over_a_wider_column_is_cut():
    """Two commentary columns side by side for a few lines over the middle
    of a Talmud page (Tosafot and Rashi over the Gemara): the white between
    them runs down only those lines, then into the Gemara's text. A line
    read across it is cut there; the Gemara's lines below stay whole."""
    ink = np.zeros((900, 1100), np.uint8)
    rows = [100 + i * PITCH for i in range(5)]
    for y in rows:
        draw_line(ink, 100, 500, y)
        draw_line(ink, 540, 1000, y)
    boxes = [[100, y, 1000, y + XH] for y in rows]
    column(ink, 300, 800, 100 + 5 * PITCH, 8)
    boxes += [[300, 100 + (5 + i) * PITCH, 800, 100 + (5 + i) * PITCH + XH] for i in range(8)]
    out = flow.cut_at_channels(boxes, ink, PITCH, XH)
    assert sorted(b[0::2] for b in out if b[1] == rows[2]) == [[100, 500], [540, 1000]]
    assert [b for b in out if b[1] > rows[-1]] == boxes[5:]


def test_heading_over_a_short_gutter_is_not_cut():
    """A heading centred over two columns, with the gutter's white under a
    word space of it, stays whole: its ends are not the columns' edges."""
    ink = np.zeros((900, 1100), np.uint8)
    ink[100:100 + XH, 300:505] = 255
    ink[100:100 + XH, 535:800] = 255
    boxes = [[300, 100, 800, 100 + XH]]
    for i in range(6):
        y = 100 + (i + 1) * PITCH
        draw_line(ink, 100, 500, y)
        draw_line(ink, 540, 1000, y)
        boxes += [[100, y, 500, y + XH], [540, y, 1000, y + XH]]
    out = flow.cut_at_channels(boxes, ink, PITCH, XH)
    assert [300, 100, 800, 100 + XH] in out


def test_line_tied_across_a_gutter_by_a_note_in_it_is_cut():
    """A line of one column joined to the line beside it by a small
    reference printed in the gutter between them (Torah Or on a Talmud
    page): the columns above and below show the gutter, so it is cut
    there, and the note becomes a piece of its own."""
    ink = np.zeros((900, 1100), np.uint8)
    boxes = []
    for i in range(9):
        y = 100 + i * PITCH
        if i == 4:
            draw_line(ink, 100, 980, y)
            boxes.append([100, y, 980, y + XH])
            continue
        draw_line(ink, 100, 500, y)
        draw_line(ink, 540, 980, y)
        boxes += [[100, y, 500, y + XH], [540, y, 980, y + XH]]
    ink[260:260 + XH, 500:540] = 0
    ink[262:268, 512:528] = 255          # the note in the gutter
    out = flow.cut_at_column_edges(boxes, ink, PITCH, XH)
    row = sorted(b[0::2] for b in out if 255 <= b[1] <= 265)
    assert row[0][0] == 100 and row[0][1] <= 501 and row[-1][0] >= 539 and row[-1][1] == 980
    assert any(512 <= b[0] and b[2] <= 528 for b in out)


def test_heading_over_two_columns_is_not_cut_at_their_edges():
    ink = np.zeros((900, 1100), np.uint8)
    draw_line(ink, 100, 980, 100)
    boxes = [[100, 100, 980, 100 + XH]]
    for i in range(1, 6):
        y = 100 + i * PITCH
        draw_line(ink, 100, 500, y)
        draw_line(ink, 540, 980, y)
        boxes += [[100, y, 500, y + XH], [540, y, 980, y + XH]]
    assert [100, 100, 980, 100 + XH] in flow.cut_at_column_edges(boxes, ink, PITCH, XH)


def test_stop_read_as_a_stray_bracket_closes_the_line():
    assert flow.closes("ומתרגמינן רשוותיה]]")
    assert flow.closes("ממקום הנחה[]")
    assert not flow.closes('ראה [פ"נ]')
    assert not flow.closes("(שבת דף ב.)")


def test_rule_across_the_text_splits_the_page_into_bands():
    """Mikraot Gedolot: a rule drawn across the text width under the verses
    starts a new band; a rule above all the text (under the running head)
    and a rule with under three lines below it do not."""
    top = _blocks_of(100, 1000, 100, 36, [6])
    low = _blocks_of(100, 1000, 400, 36, [8])
    body = top + low
    assert flow._bands(body, [[100, 360, 1000, 362]]) == [top, low]
    assert flow._bands(body, [[100, 80, 1000, 82]]) == [body]
    assert flow._bands(body, [[100, 650, 1000, 652]]) == [body]
    # a short rule (a footnote separator) is not across the text
    assert flow._bands(body, [[700, 360, 1000, 362]]) == [body]


def test_columns_of_different_size_or_each_under_a_title_are_split():
    """Verses beside Onkelos (different type sizes) are two levels; two
    commentaries each under its own title are two lanes, titles marked as
    heads; two untitled columns of one size are one text."""
    verses = _blocks_of(560, 1000, 100, 40, [6], body=18.0)
    onkelos = _blocks_of(100, 500, 100, 40, [6], body=14.0)
    assert flow._split_sides(verses + onkelos)
    assert verses[0].level == 0 and onkelos[0].level == 1

    def titled(x0, x1):
        t = flow.Block([flow.Line([x0 + 120, 60, x1 - 120, 88], 14.0, 28)])
        return [t] + _blocks_of(x0, x1, 100, 36, [6])
    right, left = titled(560, 1000), titled(100, 500)
    assert flow._split_sides(right + left)
    assert right[1].lane == "right" and left[1].lane == "left"
    assert right[0].role == "head" and left[0].role == "head"

    assert not flow._split_sides(_blocks_of(560, 1000, 100, 36, [6]) + _blocks_of(100, 500, 100, 36, [6]))


def test_centred_lines_of_verse_are_found_but_prose_is_not():
    def ln(x0, x1, i):
        return flow.Line([x0, 100 + 40 * i, x1, 128 + 40 * i], 14.0, 28)
    poem = [ln(300 + 20 * (i % 3), 800 - 20 * (i % 3), i) for i in range(8)]
    poem[0] = ln(100, 1000, 0)
    assert flow.verse_lines(poem)
    prose = [ln(100, 1000, i) for i in range(7)] + [ln(600, 1000, 7)]
    assert not flow.verse_lines(prose)
    assert not flow.verse_lines(poem[:3])


def test_line_across_a_column_rule_is_cut_in_two():
    ink = np.zeros((300, 1100), np.uint8)
    ink[100:120, 100:490] = 255
    ink[100:120, 510:1000] = 255
    out = flow.cut_at_rules([[100, 98, 1000, 122]], [[498, 50, 502, 250]], ink)
    assert out == [[100, 98, 490, 122], [510, 98, 1000, 122]]
    # a box that only touches the rule at its end is kept whole
    assert flow.cut_at_rules([[100, 98, 510, 122]], [[498, 50, 502, 250]], ink) == [[100, 98, 510, 122]]


def test_order_row_follows_each_rows_own_script():
    from sefer_ocr.flow import order_row

    def row(*pairs):
        return [{"text": t, "left": x} for t, x in pairs]

    def text(ws):
        return " ".join(w["text"] for w in ws)

    # an English line in a Hebrew book reads left to right
    assert text(order_row(row(("STATE", 0), ("UNIVERSITY", 100)), "rtl")) == "STATE UNIVERSITY"
    # Hebrew reads right to left
    assert text(order_row(row(("עולם", 0), ("של", 50), ("ריבונו", 100)), "rtl")) == "ריבונו של עולם"
    # English words inside a Hebrew line keep their own order
    assert text(order_row(row(("והשמחה", 0), ("Bar", 50), ("Mitzvah", 80), ("בשמחת", 120)), "rtl")) == \
        "בשמחת Bar Mitzvah והשמחה"
    # and Hebrew words inside an English line theirs
    assert text(order_row(row(("he", 0), ("answered", 20), ("שלום", 80), ("עליכם", 40), ("politely", 160)),
                          "ltr")) == "he answered שלום עליכם politely"


def test_columns_on_offset_line_steps_have_a_page_gutter():
    """Two columns whose lines are set on different steps, so that few rows
    have text on both sides of the gutter (Pninei Simcha p.49, where lines
    of both columns at its foot were read as one): the gutter running down
    the page is still found."""
    ink = np.zeros((1400, 1100), np.uint8)
    for i in range(26):
        draw_line(ink, 600, 1000, 100 + i * PITCH)
        draw_line(ink, 100, 550, 117 + i * PITCH)
    lines, _, xh = flow.find_lines(ink)
    gutters = flow.page_gutters(ink, [l.bbox for l in lines], PITCH, xh)
    assert gutters and 545 <= gutters[0][0] and gutters[0][1] <= 605


def test_a_line_running_far_past_its_column_does_not_join_it():
    """An ornament or a separator read as a line under the last column runs
    across the gutter: it does not become the column's last line."""
    lines = [flow.Line([100, 100 + i * PITCH, 500, 100 + i * PITCH + XH], XH, XH) for i in range(6)]
    lines.append(flow.Line([300, 100 + 6 * PITCH, 700, 100 + 6 * PITCH + XH], XH, XH))
    blocks = flow.build_blocks(lines)
    assert len(blocks) == 2 and len(blocks[0].lines) == 6


def test_two_paragraphs_do_not_share_one_continuation():
    """Pninei Simcha pp. 123-124 (the real layouts' streams and end
    paragraphs): the main text and the notes of p. 123 both end open, and
    p. 124 has one stream only, whose type (13) is near enough to the notes'
    (11). Both were linked to its first paragraph; the main text keeps it."""
    def para(i, open_end, fresh, first=False, last=False):
        return {"id": i, "open_end": open_end, "starts_fresh": fresh, "first_in_stream": first, "last_in_stream": last}
    p123 = {"key": "p123",
            "streams": [{"id": "0:0", "page": 0, "level": 0, "lane": "", "band": 0, "size": 13.0,
                         "paragraphs": ["p1", "p2", "p3", "p4"]},
                        {"id": "0:1", "page": 0, "level": 1, "lane": "", "band": 0, "size": 11.0,
                         "paragraphs": ["p6", "p24", "p25"]}],
            "paragraphs": {"p1": para("p1", False, False, first=True), "p2": para("p2", False, True),
                           "p3": para("p3", False, True), "p4": para("p4", True, True, last=True),
                           "p6": para("p6", False, True), "p24": para("p24", False, True),
                           "p25": para("p25", True, True, last=True)}}
    p124 = {"key": "p124",
            "streams": [{"id": "0:0", "page": 0, "level": 0, "lane": "", "band": 0, "size": 13.0,
                         "paragraphs": ["p1", "p17"]}],
            "paragraphs": {"p1": para("p1", False, False, first=True), "p17": para("p17", True, True, last=True)}}
    assert flow.link_pages([p123, p124]) == [("p123/p4", "p124/p1")]
    # the notes go on in the next page's notes when it has them, as before
    notes = {"id": "0:1", "page": 0, "level": 1, "lane": "", "band": 0, "size": 11.0, "paragraphs": ["p20"]}
    p124b = {**p124, "streams": p124["streams"] + [notes],
             "paragraphs": {**p124["paragraphs"], "p20": para("p20", False, False, first=True)}}
    assert flow.link_pages([p123, p124b]) == [("p123/p4", "p124/p1"), ("p123/p25", "p124/p20")]
    # alone, the notes still run on into a page whose only stream is near their size
    only_notes = {**p123, "streams": p123["streams"][1:]}
    assert flow.link_pages([only_notes, p124]) == [("p123/p25", "p124/p1")]
