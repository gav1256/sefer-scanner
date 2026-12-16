"""Round 15: a block whose lines stand closer than its type is tall holds
no lines of text (boxes of a line and a slice of the next, stacked), and
is no level of type of its own (flow._levels; rashi_script_book p70)."""
from sefer_ocr import flow


def _blk(size, n, y, pitch, x0=100, x1=1000):
    return flow.Block([flow.Line([x0, y + pitch * i, x1, y + pitch * i + int(1.2 * size)], size, int(1.2 * size))
                       for i in range(n)])


def test_overlapping_boxes_in_large_type_are_not_the_main_text(monkeypatch):
    text = [_blk(29.0, 40, 0, 60), _blk(29.0, 32, 2500, 60), _blk(20.0, 6, 4500, 45, 100, 500)]
    junk = _blk(64.0, 8, 4900, 51, 100, 500)       # type 64 tall, lines 51 apart
    assert flow._levels(text + [junk]) == [29.0, 20.0]
    monkeypatch.setattr(flow, "LEVEL_PITCH", False)
    assert flow._levels(text + [junk])[0] == 64.0


def test_large_type_set_wide_apart_is_still_a_level():
    verses = _blk(40.0, 8, 0, 70)
    com = _blk(20.0, 60, 700, 40)
    assert flow._levels([verses, com]) == [40.0, 20.0]
