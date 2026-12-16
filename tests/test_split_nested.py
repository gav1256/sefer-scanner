"""Round 14: a line set apart as a block of its own between the lines of
another block of its stream is read where it stands (flow.split_nested)."""
from sefer_ocr import flow


def _ln(x0, y, x1, h=20, text=""):
    return flow.Line([x0, y, x1, y + h], 0.6 * h, h, text)


def _ys(blocks):
    return [l.bbox[1] for b in blocks for l in b.lines]


def test_a_heading_between_a_blocks_lines_is_read_between_them():
    col = flow.Block([_ln(100, 100 + 30 * i, 500) for i in range(5)] + [_ln(100, 280 + 30 * i, 500) for i in range(5)])
    head = flow.Block([_ln(150, 250, 450, h=26)], role="heading")
    # by their middles alone the heading came after the whole column
    assert _ys(flow.order_blocks([col, head], "rtl")) == [100, 130, 160, 190, 220, 280, 310, 340, 370, 400, 250]
    out = flow.order_blocks(flow.split_nested([col, head], "rtl"), "rtl")
    assert _ys(out) == [100, 130, 160, 190, 220, 250, 280, 310, 340, 370, 400]
    assert [b.role for b in out] == ["", "heading", ""]


def test_lines_whose_boxes_reach_into_a_heading_stay_on_their_side():
    """Vilna: line boxes overlap by a few rows; a line under a heading whose
    box reaches up into it is still under it (Berakhot 20b)."""
    ys = [731, 756, 791, 815, 842, 900, 928, 956]
    col = flow.Block([flow.Line([430, y, 826, y + (25 if y == 900 else 30)], 14.0, 30) for y in ys])
    head = flow.Block([flow.Line([429, 870, 826, 909], 16.0, 39)], role="heading")
    out = flow.order_blocks(flow.split_nested([col, head], "rtl"), "rtl")
    assert _ys(out) == [731, 756, 791, 815, 842, 870, 900, 928, 956]


def test_a_rows_first_word_set_apart_goes_before_the_rest_of_its_row():
    lines = [_ln(100, 100, 500), _ln(100, 130, 500), _ln(100, 160, 440), _ln(100, 190, 500)]
    col = flow.Block(lines)
    word = flow.Block([_ln(450, 158, 500, h=24)])          # rtl: the row's start is on the right
    out = flow.order_blocks(flow.split_nested([col, word], "rtl"), "rtl")
    assert [(l.bbox[0], l.bbox[1]) for b in out for l in b.lines] == [(100, 100), (100, 130), (450, 158), (100, 160), (100, 190)]


def test_blocks_beside_each_other_or_a_drop_cap_are_left_alone(monkeypatch):
    col = flow.Block([_ln(100, 100 + 30 * i, 400) for i in range(6)])
    other = flow.Block([_ln(450, 100 + 30 * i, 800) for i in range(6)])
    assert flow.split_nested([col, other], "rtl") == [col, other]
    # a drop cap beside the paragraph's first lines: no line of the paragraph over it
    para = flow.Block([_ln(100, 100, 400), _ln(100, 130, 400)] + [_ln(100, 160 + 30 * i, 480) for i in range(4)])
    cap = flow.Block([_ln(410, 98, 480, h=55)])
    assert flow.split_nested([para, cap], "rtl") == [para, cap]
    # the switch
    col = flow.Block([_ln(100, 100 + 30 * i, 500) for i in range(3)] + [_ln(100, 220, 500)])
    head = flow.Block([_ln(150, 190, 450, h=26)])
    monkeypatch.setattr(flow, "SPLIT_NESTED", False)
    assert flow.split_nested([col, head], "rtl") == [col, head]
