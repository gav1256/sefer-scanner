"""Round 12: a line's box that reaches into the line above or below (a
strip of that line's letters, cut through) is trimmed back to its own line
(flow.trim_slices): such a line measured as type twice its size and left
its column's block."""
import numpy as np

from sefer_ocr import flow, layout as L

XH = 12.0


def _text(ink, x0, x1, y, body=12, word=30, space=8):
    """A line of text: word boxes with a denser top and bottom row (as letters have)."""
    x = x0
    while x + 6 < x1:
        e = min(x + word, x1)
        ink[y:y + body, x:e:3] = 255          # stems
        ink[y:y + 3, x:e] = 255               # the letters' roofs
        ink[y + body - 3:y + body, x:e] = 255   # ... and feet
        x = e + space


def _page():
    ink = np.zeros((300, 700), np.uint8)
    for i in range(5):
        _text(ink, 50, 650, 40 + 26 * i)          # lines at y 40, 66, 92, 118, 144; white of 14 rows between
    return ink


def test_a_strip_of_the_line_below_is_taken_off_the_box():
    ink = _page()
    good = [[50, 40 + 26 * i, 650, 52 + 26 * i] for i in range(5)]
    boxes = [list(b) for b in good]
    boxes[1] = [50, 66, 650, 97]                  # 5 rows into the line at 92..104
    assert L.body_height(ink, boxes[1]) > 20      # measures as type twice its size
    out = flow.trim_slices(boxes, ink, XH)
    assert out[1][1] == 66 and out[1][3] <= 92 and out[1][3] >= 78
    assert L.body_height(ink, out[1]) <= 13
    assert [out[i] for i in (0, 2, 3, 4)] == [good[i] for i in (0, 2, 3, 4)]


def test_a_strip_of_the_line_above_is_taken_off_too_and_the_switch_turns_it_off(monkeypatch):
    ink = _page()
    boxes = [[50, 40 + 26 * i, 650, 52 + 26 * i] for i in range(5)]
    boxes[2] = [50, 73, 650, 104]                 # 5 rows of the line at 66..78
    out = flow.trim_slices(boxes, ink, XH)
    assert out[2][3] == 104 and 78 <= out[2][1] <= 92
    monkeypatch.setattr(flow, "TRIM_SLICES", False)
    assert flow.trim_slices(boxes, ink, XH) is boxes


def test_a_lines_own_marks_under_it_stay():
    """Vowel points under a line are a band of their own at the box's
    bottom, thin and sparse, and no other line's box holds them; a second
    full band that no other line's box holds (two lines found as one) is
    not a strip either."""
    ink = _page()
    ink[57:59, 60:640:14] = 255                   # points under the first line
    ink[57:59, 61:641:14] = 255
    boxes = [[50, 40, 650, 59]] + [[50, 40 + 26 * i, 650, 52 + 26 * i] for i in range(1, 5)]
    assert flow.trim_slices(boxes, ink, XH)[0] == [50, 40, 650, 59]
    # dense points, cut through by the box: still no other line's box holds them
    ink[57:60, 60:640] = 255
    boxes[0] = [50, 40, 650, 59]
    assert flow.trim_slices(boxes, ink, XH)[0] == [50, 40, 650, 59]
    two = [[50, 40, 650, 78]] + [[50, 40 + 26 * i, 650, 52 + 26 * i] for i in range(2, 5)]   # lines 1 and 2 in one box
    assert flow.trim_slices(two, ink, XH)[0] == [50, 40, 650, 78]


def test_short_pieces_and_low_boxes_are_left_alone():
    ink = _page()
    boxes = [[50, 40, 650, 52], [50, 66, 90, 97], [50, 92, 650, 104]]       # a piece 40 wide reaching down
    assert flow.trim_slices(boxes, ink, XH) == boxes
