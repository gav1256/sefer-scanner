"""Round 15: two blocks of a stream whose lines take turns down one column
(Pninei Simcha 359: a blessing's full lines, and the short centred line
that ends each) are read line by line (flow.merge_interleaved)."""
from sefer_ocr import flow


def _ln(x0, y, x1, h=30):
    return flow.Line([x0, y, x1, y + h], 0.6 * h, h, "")


def _ys(blocks):
    return [l.bbox[1] for b in blocks for l in b.lines]


def test_full_lines_and_the_short_lines_between_them_are_read_in_turn():
    full = flow.Block([_ln(100, 100 + 80 * i, 900, h=36) for i in range(4)])
    short = flow.Block([_ln(400, 140 + 80 * i, 850) for i in range(4)])
    assert _ys(flow.order_blocks([full, short], "rtl")) == [100, 180, 260, 340, 140, 220, 300, 380]
    out = flow.order_blocks(flow.split_nested([full, short], "rtl"), "rtl")
    assert _ys(out) == [100, 140, 180, 220, 260, 300, 340, 380]


def test_the_short_lines_may_go_on_under_the_full_ones():
    full = flow.Block([_ln(100, 100 + 80 * i, 900, h=36) for i in range(3)])
    short = flow.Block([_ln(400, 140 + 80 * i, 850) for i in range(3)] + [_ln(400, 380, 850)])
    out = flow.order_blocks(flow.split_nested([full, short], "rtl"), "rtl")
    assert _ys(out) == [100, 140, 180, 220, 260, 300, 380]


def test_columns_side_by_side_stacked_blocks_and_the_switch_are_left_alone(monkeypatch):
    a = flow.Block([_ln(100, 100 + 40 * i, 400) for i in range(5)])
    b = flow.Block([_ln(500, 100 + 40 * i, 800) for i in range(5)])
    assert flow.merge_interleaved([a, b]) == [a, b]                       # side by side, row by row
    c = flow.Block([_ln(100, 400 + 40 * i, 800) for i in range(3)])
    assert flow.merge_interleaved([a, c]) == [a, c]                       # one under the other
    two = flow.Block([_ln(400, 120, 800), _ln(400, 150, 800)])            # two lines together between A's
    a2 = flow.Block([_ln(100, 80, 900), _ln(100, 190, 900)])
    assert flow.merge_interleaved([a2, two]) == [a2, two]
    full = flow.Block([_ln(100, 100 + 80 * i, 900, h=36) for i in range(3)])
    short = flow.Block([_ln(400, 140 + 80 * i, 850) for i in range(3)])
    monkeypatch.setattr(flow, "INTERLEAVE", False)
    assert flow.merge_interleaved([full, short]) == [full, short]
