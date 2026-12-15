"""flow.cut_at_size_change: a line cut where a column of its neighbours ends
and its type changes size there (a margin reference glued to a body line)."""
import numpy as np

from sefer_ocr import flow

XH, PITCH = 20.0, 34.0


def _words(ink, x0, x1, y, h, w=40, gap=12):
    """Words as blocks of ink H tall from X0 to X1 on the row at Y."""
    x = x0
    while x + w <= x1:
        ink[y:y + h, x:x + w] = 255
        x += w + gap
    return [x0, y, x - gap, y + h]


def _page(note_h=10, note_x=(40, 170), glued_row=2, rows=6, note_rows=(0, 4)):
    """A column of body lines from x 200 on; left of it a column of notes
    in smaller type (lines of their own on NOTE_ROWS), and on GLUED_ROW a
    note close enough to the body line to have been read as one line."""
    ink = np.zeros((400, 900), np.uint8)
    boxes, notes = [], []
    for r in range(rows):
        y = 40 + int(r * PITCH)
        b = _words(ink, 200, 830, y, 20)
        if r == glued_row:
            n = _words(ink, note_x[0], note_x[1], y + (20 - note_h) // 2, note_h, w=28, gap=8)
            b = [n[0], y, b[2], y + 20]
        elif r in note_rows:
            notes.append(_words(ink, 40, 150, y + (20 - note_h) // 2, note_h, w=28, gap=8))
        boxes.append(b)
    return ink, boxes + notes


def test_margin_note_in_smaller_type_is_cut_off():
    ink, boxes = _page()
    out = flow.cut_at_size_change(boxes, ink, PITCH, XH)
    assert len(out) == len(boxes) + 1
    glued = boxes[2]
    parts = sorted(b for b in out if b not in boxes)
    assert len(parts) == 2
    note, body = parts
    assert note[0] == glued[0] and note[2] <= 172 and body[0] == 200 and body[2] == glued[2]
    # each piece is as tall as its own ink
    assert note[3] - note[1] == 10 and body[3] - body[1] == 20
    # the other lines are as they were
    assert all(b in out for i, b in enumerate(boxes) if i != 2)


def test_same_size_line_that_starts_further_out_is_left_whole():
    ink, boxes = _page(note_h=20)
    assert flow.cut_at_size_change(boxes, ink, PITCH, XH) == boxes


def test_large_first_word_is_no_change_of_type():
    ink, boxes = _page()
    # the glued row: one word of large type right of the edge, nothing left of it
    ink[:] = 0
    boxes = []
    for r in range(6):
        y = 40 + int(r * PITCH)
        if r == 2:
            ink[y - 10:y + 22, 120:190] = 255          # one large word, outside the column
            b = _words(ink, 200, 830, y, 20)
            boxes.append([120, y - 10, b[2], y + 22])
        else:
            boxes.append(_words(ink, 200, 830, y, 20))
    assert flow.cut_at_size_change(boxes, ink, PITCH, XH) == boxes


def test_a_verse_number_beside_its_line_stays():
    ink, boxes = _page(note_x=(140, 172))       # 28 px of small type: under SIZE_MIN_WIDTH letter heights
    assert flow.cut_at_size_change(boxes, ink, PITCH, XH) == boxes


def test_a_lone_note_with_no_column_of_notes_near_it_stays():
    ink, boxes = _page(note_rows=())
    assert flow.cut_at_size_change(boxes, ink, PITCH, XH) == boxes


def test_no_column_edge_no_cut():
    # the same line alone on the page: nothing says where a column begins
    ink, boxes = _page()
    assert flow.cut_at_size_change([boxes[2]], ink, PITCH, XH) == [boxes[2]]


def test_switch(monkeypatch):
    ink, boxes = _page()
    monkeypatch.setattr(flow, "SIZE_CUT", False)
    assert flow.cut_at_size_change(boxes, ink, PITCH, XH) == boxes


def test_piece_size_is_taken_word_by_word():
    sub = np.zeros((40, 300), bool)
    for k in range(5):
        sub[10:30, 10 + 55 * k:50 + 55 * k] = True
    sub[0:40, 10:14] = True          # a stroke of the line above runs through the first word
    hs = flow.piece_size(sub, XH)
    assert len(hs) == 5 and float(np.median(hs)) == hs[-1] and hs[0] > hs[-1]
