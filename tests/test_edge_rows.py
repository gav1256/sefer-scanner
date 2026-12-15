"""Round 11: cut_at_column_edges for rows of two columns that stand together
(each runs through beside the others), and for the columns' first row."""
import numpy as np

from sefer_ocr import flow
from tests.test_flow import PITCH, XH, draw_line

L0, L1, R0, R1 = 100, 500, 540, 980      # the two columns; the gutter is 500..540


def _page(rows: dict, n: int = 9, note: bool = False, top: int = 100):
    """N rows of two columns. ROWS: {row: kind} for the rows that are not two
    lines: "tied" one box over both columns' lines (white in the gutter, or
    a small note there), "text" one line of running text across."""
    ink = np.zeros((top + (n + 3) * PITCH, 1100), np.uint8)
    boxes = []
    for i in range(n):
        y = top + i * PITCH
        kind = rows.get(i)
        if kind == "text":
            draw_line(ink, L0, R1, y)
            ink[y:y + XH, L1 - 10:R0 + 10] = 255         # a word across the gutter
            boxes.append([L0, y, R1, y + XH])
            continue
        draw_line(ink, L0, L1, y)
        draw_line(ink, R0, R1, y)
        if kind == "tied":
            if note:
                ink[y + 2:y + 8, L1 + 12:R0 - 12] = 255
            boxes.append([L0, y, R1, y + XH])
        else:
            boxes += [[L0, y, L1, y + XH], [R0, y, R1, y + XH]]
    return ink, boxes


def _whole(out, i, top=100):
    return [L0, top + i * PITCH, R1, top + i * PITCH + XH] in out


def _halves(out, i, top=100):
    row = sorted(b for b in out if abs(b[1] - (top + i * PITCH)) <= 8 and b[2] - b[0] > 100)
    return len(row) == 2 and row[0][0] == L0 and row[0][2] <= L1 + 1 and row[1][0] >= R0 - 1 and row[1][2] == R1


def test_three_tied_rows_together_are_all_cut():
    """Each of three rows tied by a reference in the gutter runs through
    beside the other two: before, that forbade the cut of every one."""
    ink, boxes = _page({3: "tied", 4: "tied", 5: "tied"}, note=True)
    out = flow.cut_at_column_edges(boxes, ink, PITCH, XH)
    assert all(_halves(out, i) for i in (3, 4, 5))
    assert sum(1 for b in out if L1 < b[0] and b[2] < R0) == 3          # the notes: pieces of their own


def test_without_the_wider_evidence_tied_rows_stay(monkeypatch):
    monkeypatch.setattr(flow, "EDGE_TIED", False)
    ink, boxes = _page({3: "tied", 4: "tied", 5: "tied"}, note=True)
    out = flow.cut_at_column_edges(boxes, ink, PITCH, XH)
    assert all(_whole(out, i) for i in (3, 4, 5))
    # one tied row alone was cut before and is now
    ink, boxes = _page({4: "tied"}, note=True)
    assert _halves(flow.cut_at_column_edges(boxes, ink, PITCH, XH), 4)


def test_a_line_of_running_text_between_tied_rows_forbids_the_cut():
    """Two lines across between the columns' rows, one of them running text
    (a word of it lies across the white): no row here is cut."""
    ink, boxes = _page({4: "tied", 5: "text"})
    out = flow.cut_at_column_edges(boxes, ink, PITCH, XH)
    assert _whole(out, 4) and _whole(out, 5)


def test_first_rows_of_two_columns_are_cut_and_a_heading_over_them_is_not():
    """The first two rows of Rashi and Tosafot at the top of a Talmud page,
    read as one line each, with a heading over them: the rows are cut (the
    first has the columns under it only), the heading stays whole."""
    ink, boxes = _page({0: "text", 1: "tied", 2: "tied"})
    out = flow.cut_at_column_edges(boxes, ink, PITCH, XH)
    assert _whole(out, 0) and _halves(out, 1) and _halves(out, 2)
    # the last rows, with text across under them
    ink, boxes = _page({6: "tied", 7: "tied", 8: "text"})
    out = flow.cut_at_column_edges(boxes, ink, PITCH, XH)
    assert _halves(out, 6) and _halves(out, 7) and _whole(out, 8)


def test_a_first_row_alone_is_cut_only_when_it_is_a_row_of_the_columns():
    ink, boxes = _page({0: "tied"})
    assert _halves(flow.cut_at_column_edges(boxes, ink, PITCH, XH), 0)
    # a heading with white at the gutter that does not start where the column does
    ink, boxes = _page({0: "tied"})
    ink[100:100 + XH, L0:L0 + 80] = 0
    boxes[0] = [L0 + 80, 100, R1, 100 + XH]
    assert boxes[0] in flow.cut_at_column_edges(boxes, ink, PITCH, XH)
    # ... or that is set in larger type than the columns' lines
    ink, boxes = _page({0: "tied"}, top=140)
    ink[100:140 + XH, L0:L1] = ink[140:140 + XH, L0:L1].any(0)
    ink[100:140 + XH, R0:R1] = ink[140:140 + XH, R0:R1].any(0)
    ink[100:140 + XH][ink[100:140 + XH] > 0] = 255
    boxes[0] = [L0, 100, R1, 140 + XH]
    assert boxes[0] in flow.cut_at_column_edges(boxes, ink, PITCH, XH)


def test_a_row_is_not_cut_where_the_white_is_a_word_space_or_a_piece_a_word():
    """The wider evidence asks more of the line itself: white wider than its
    word spaces, and a column's line on both sides."""
    assert flow._word_gap(np.array([[1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1]], bool), 20.0) == 7.0
    ink, boxes = _page({3: "tied", 4: "tied", 5: "tied"})
    wide = np.zeros_like(ink)
    for b in boxes:                      # the same page set with word spaces as wide as the gutter
        y = b[1]
        for x in range(b[0], b[2] - 40, 80):
            wide[y:y + XH, x:x + 40] = 255
        wide[y:y + XH, b[2] - 40:b[2]] = 255
    for i in (3, 4, 5):
        wide[100 + i * PITCH:100 + i * PITCH + XH, L1:R0] = 0
    out = flow.cut_at_column_edges(boxes, wide, PITCH, XH)
    assert all(_whole(out, i) for i in (3, 4, 5))


def test_a_heading_beyond_the_first_rows_does_not_forbid_their_cut():
    """A line across that lies beyond the columns' lines found (the page's
    heading over the first rows) says nothing about the white between the
    columns under it: the second row is cut though the heading is near."""
    ink, boxes = _page({0: "text", 1: "tied", 2: "tied", 3: "tied"})
    out = flow.cut_at_column_edges(boxes, ink, PITCH, XH)
    assert _whole(out, 0) and all(_halves(out, i) for i in (1, 2, 3))
