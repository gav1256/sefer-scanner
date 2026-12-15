"""Round 12: the rows of the two commentaries over the central text of a
Talmud page (or under it), read as one line each, are cut in a second pass
once the page is known for a Talmud page (flow.rows_over_centre)."""
import numpy as np

from sefer_ocr import flow

W, H = 1200, 1400


def _draw(ink, x0, x1, y, body, word=34, space=8, skip=None):
    """A line of 'words' (ink boxes) from x0 to x1; SKIP = (a, b): no ink there."""
    x = x0
    while x < x1:
        e = min(x + word, x1)
        if not (skip and x < skip[1] and e > skip[0]) and e - x > 6:
            ink[y:y + body, x:e] = 255
        x = e + space
    return ink


def _line(ink, x0, x1, y, body, **kw):
    _draw(ink, x0, x1, y, body, **kw)
    cols = np.nonzero(ink[y:y + body, x0:x1].any(0))[0]
    return flow.Line([x0 + int(cols[0]), y, x0 + int(cols[-1]) + 1, y + body], float(body), body)


def _page(rows=3, row_gap=(588, 616), rows_body=12, under=0):
    """Gemara (x 400-800) between two commentaries (100-380, 820-1100);
    over it ROWS rows of the two commentaries, each ONE line with the
    white ROW_GAP between its halves; UNDER more such rows below it."""
    ink = np.zeros((H, W), np.uint8)
    lines, top = [], 100
    ys = [top + 26 * i for i in range(rows)]
    y0 = top + 26 * rows + 4
    for y in ys:
        lines.append(_line(ink, 100, 1100, y, rows_body, skip=row_gap))
    n = 30
    for i in range(n):
        lines.append(_line(ink, 400, 800, y0 + 32 * i, 16, word=40))
    for i in range(int(n * 32 / 26)):
        lines.append(_line(ink, 820, 1100, y0 + 26 * i, 12))
        lines.append(_line(ink, 100, 380, y0 + 26 * i, 12))
    yb = y0 + 32 * n + 6
    for i in range(under):
        lines.append(_line(ink, 100, 1100, yb + 26 * i, 12, skip=row_gap))
    return ink, lines, ys, yb


def _cut(ink, lines):
    return flow.rows_over_centre(lines, ink, [], 12.0)


def test_rows_of_two_commentaries_over_and_under_the_central_text_are_cut():
    ink, lines, ys, yb = _page(rows=3, under=2)
    out = _cut(ink, lines)
    assert len(out) == len(lines) + 5
    for y in ys + [yb, yb + 26]:
        row = sorted(l.bbox for l in out if l.bbox[1] == y)
        assert len(row) == 2 and row[0][2] <= 588 and row[1][0] >= 616     # each half ends at the white
        assert row[0][0] == 100 and row[1][2] == 1100
    # the other lines are the same objects, in page order
    assert {id(l) for l in lines if l.bbox[2] - l.bbox[0] < 900} <= {id(l) for l in out}
    assert [l.bbox[1] for l in out] == sorted(l.bbox[1] for l in out)


def test_nothing_is_cut_when_switched_off_or_on_a_page_with_no_central_text(monkeypatch):
    ink, lines, _, _ = _page()
    monkeypatch.setattr(flow, "TALMUD_ROWS", False)
    assert _cut(ink, lines) is lines
    monkeypatch.setattr(flow, "TALMUD_ROWS", True)
    # one column of prose with a line set in two halves (a poem, a table row): no Talmud page
    ink = np.zeros((H, W), np.uint8)
    prose = [_line(ink, 100, 1100, 100 + 30 * i, 14, skip=(588, 616) if i < 3 else None) for i in range(36)]
    assert _cut(ink, prose) is prose


def test_a_row_with_no_wide_white_over_the_centre_stays_whole():
    # the white is no wider than a word space or two: a commentary's line right across (it ends the page's top)
    ink, lines, _, _ = _page(rows=2, row_gap=(596, 606))
    assert _cut(ink, lines) is lines
    # a wide white, but far from the central column's middle (an indent after a heading word)
    ink, lines, _, _ = _page(rows=2, row_gap=(180, 210))
    assert _cut(ink, lines) is lines


def test_a_heading_in_large_type_over_the_page_is_not_a_row():
    ink, lines, _, _ = _page(rows=1, rows_body=22)
    assert _cut(ink, lines) is lines


def test_lines_of_the_central_text_and_of_one_commentary_are_never_cut():
    """A Gemara line with a wide white in it (before a new Mishnah) lies in
    the central column; a commentary's line with one lies beside it."""
    ink, lines, ys, _ = _page(rows=0)
    g = next(l for l in lines if l.bbox[0] == 400)
    ink[g.bbox[1]:g.bbox[3], 580:625] = 0
    assert _cut(ink, lines) is lines
