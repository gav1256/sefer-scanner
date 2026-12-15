"""Round 11: the Talmud page's streams. Margin notes are told from the
commentary by their type size; the central text is the widest set column
of those that pass for one; columns are compared where they stand side by
side; the line spacing is measured to a fraction of a pixel."""
import numpy as np

from sefer_ocr import flow


def _col(x0, x1, y0, pitch, n, height=24, body=12.0):
    return flow.Block([flow.Line([x0, y0 + pitch * i, x1, y0 + pitch * i + height], body, height) for i in range(n)])


def _vilna():
    """Gemara between Rashi and Tosafot, a column of notes in small type
    beyond each commentary: the left one as wide as half a commentary column
    (so the width test alone files it with the commentary)."""
    gemara = _col(400, 700, 100, 30, 30, height=28, body=14.0)
    rashi = _col(720, 980, 100, 26, 34)
    tosafot = _col(120, 380, 100, 26, 34)
    notes_wide = _col(-30, 105, 100, 18, 30, height=16, body=8.0)     # 135 wide: over half of 260
    notes_narrow = _col(1000, 1080, 100, 18, 30, height=16, body=8.0)
    return gemara, rashi, tosafot, notes_wide, notes_narrow


def test_a_column_of_small_type_beside_the_commentary_is_margin_notes():
    gemara, rashi, tosafot, wide, narrow = _vilna()
    body = [gemara, rashi, tosafot, wide, narrow]
    assert flow.talmud_streams(body)
    assert gemara.level == 0 and (rashi.level, rashi.lane) == (1, "right") and (tosafot.level, tosafot.lane) == (1, "left")
    assert (narrow.level, narrow.lane) == (2, "right")       # by its width and place, as before
    assert (wide.level, wide.lane) == (2, "left")            # by its type size


def test_without_the_size_test_a_wide_note_column_is_commentary(monkeypatch):
    monkeypatch.setattr(flow, "MARGIN_BY_SIZE", False)
    gemara, rashi, tosafot, wide, narrow = _vilna()
    assert flow.talmud_streams([gemara, rashi, tosafot, wide, narrow])
    assert (wide.level, wide.lane) == (1, "left") and narrow.level == 2


def test_notes_set_between_the_commentaries_lines_are_margin_notes_and_commentary_is_not():
    """A block of notes in small type under a commentary that ends, in the
    commentary's own column, is notes; a short block of the commentary's own
    size there stays commentary; so does one a little smaller (a size
    measured on a few lines moves by a pixel)."""
    gemara, rashi, tosafot, wide, narrow = _vilna()
    rashi.lines = rashi.lines[:20]
    under = _col(720, 980, 100 + 26 * 20 + 20, 18, 8, height=16, body=8.0)
    more = _col(720, 980, 100 + 26 * 20 + 190, 26, 4)
    smaller = _col(720, 980, 100 + 26 * 20 + 300, 26, 3, body=11.0)
    assert flow.talmud_streams([gemara, rashi, tosafot, wide, narrow, under, more, smaller])
    assert (under.level, under.lane) == (2, "right")
    assert (more.level, more.lane) == (1, "right") and (smaller.level, smaller.lane) == (1, "right")


def test_small_type_inside_the_central_column_stays_out_of_the_margin():
    """The size test is for what stands beside the central text: a line or
    two in its column (a word carried over, a mark) keeps its level."""
    gemara, rashi, tosafot, wide, narrow = _vilna()
    inside = _col(450, 650, 100 + 30 * 30 + 4, 18, 2, height=16, body=8.0)
    assert flow.talmud_streams([gemara, rashi, tosafot, wide, narrow, inside])
    assert inside.level == 0


def test_the_central_text_is_not_a_commentary_between_two_note_columns():
    """A long commentary with a column of notes on each side passes the same
    test as the Gemara between its commentaries (it is set wider than the
    notes): the central text is the one set widest, though it is shorter."""
    gemara = _col(400, 700, 100, 30, 20, height=28, body=14.0)
    rashi = _col(720, 980, 100, 26, 44)
    tosafot = _col(120, 380, 100, 26, 44)
    notes_r = _col(1000, 1130, 100, 18, 50, height=16, body=8.0)
    notes_l = _col(-30, 100, 100, 18, 50, height=16, body=8.0)
    # under the Gemara the commentaries run on: Tosafot there has notes on its left and (far) on its right
    body = [rashi, tosafot, notes_r, notes_l, gemara]
    assert flow.talmud_streams(body)
    assert gemara.level == 0 and rashi.level == 1 and tosafot.level == 1
    assert (notes_r.level, notes_l.level) == (2, 2)


def test_the_commentary_size_is_not_taken_from_a_note_column_next_to_the_centre():
    """Where the commentary on one side is too short to count as a column
    (or wraps over the central text), the column found next to the central
    text is one of notes: the commentary's size still comes from the larger
    type beside the centre, and the notes stay notes."""
    gemara = _col(400, 700, 100, 30, 30, height=28, body=14.0)
    tosafot = _col(120, 380, 100, 26, 34)
    rashi_short = [_col(720, 980, 100 + 140 * k, 26, 4) for k in range(3)]      # no run of six lines
    notes = _col(1000, 1130, 100, 18, 50, height=16, body=8.0)
    body = [gemara, tosafot, notes, *rashi_short]
    assert flow.talmud_streams(body)
    assert all((b.level, b.lane) == (1, "right") for b in rashi_short)
    assert (notes.level, notes.lane) == (2, "right") and tosafot.level == 1


def test_columns_are_compared_where_they_stand_side_by_side():
    """The Gemara widens under a commentary that ends (an L): over the whole
    column its right edge is the wide part's, and Rashi, beside the narrow
    part, would not count as standing to its right."""
    narrow = [flow.Line([400, 100 + 30 * i, 700, 128 + 30 * i], 14.0, 28) for i in range(16)]
    wide = [flow.Line([400, 100 + 30 * i, 980, 128 + 30 * i], 14.0, 28) for i in range(16, 30)]
    gemara = flow.Block(narrow + wide)
    rashi = _col(720, 980, 100, 26, 18)
    tosafot = _col(120, 380, 100, 26, 34)
    assert gemara.edges() == (400.0, 980.0)
    body = [gemara, rashi, tosafot]
    assert flow.talmud_streams(body)
    assert gemara.level == 0 and (rashi.level, rashi.lane) == (1, "right") and (tosafot.level, tosafot.lane) == (1, "left")
    for b in body:
        b.level, b.lane = -1, ""
    flow.TALMUD_LOCAL_EDGES, was = False, flow.TALMUD_LOCAL_EDGES
    try:
        assert not flow.talmud_streams(body)
    finally:
        flow.TALMUD_LOCAL_EDGES = was


def test_line_spacing_is_measured_finely_when_the_type_is_larger_too():
    """28 px against 26 is under the 1.08 asked of the central text; 28.4
    against 25.8, which is what the page has, is over the finer test's
    1.05, and the central type is clearly larger."""
    def col(x0, x1, pitch, n, height, body):
        return flow.Block([flow.Line([x0, int(100 + pitch * i), x1, int(100 + pitch * i) + height], body, height)
                           for i in range(n)])
    gemara = col(400, 700, 27.6, 30, 28, 14.0)
    rashi, tosafot = col(720, 980, 25.8, 32, 24, 12.0), col(120, 380, 25.8, 32, 24, 12.0)
    assert gemara.pitch == 28.0 and rashi.pitch == 26.0
    assert 27.5 < flow._fine_pitch(gemara) < 27.7 and 25.7 < flow._fine_pitch(rashi) < 25.9
    assert flow.talmud_streams([gemara, rashi, tosafot]) and gemara.level == 0
    # three columns of ONE type size a hair apart in spacing are no Talmud page
    same = [col(400, 700, 27.6, 30, 24, 12.0), col(720, 980, 25.8, 32, 24, 12.0), col(120, 380, 25.8, 32, 24, 12.0)]
    assert not flow.talmud_streams(same)


def test_three_columns_of_one_text_are_still_no_talmud_page():
    cols = [_col(x, x + 280, 100, 26, 30) for x in (100, 400, 700)]
    assert not flow.talmud_streams(cols)
    assert all(b.level == -1 for b in cols)


def test_a_wide_text_in_smaller_type_under_the_central_text_is_a_commentary(monkeypatch):
    """Round 12: under the Rambam and the Kesef Mishneh stand Migdal Oz and
    Hagahot Maimoniyot, in smaller type and in lines longer than the
    commentary's beside the central text: a further commentary, not notes
    of the margin. A column of notes beside the central text stays notes."""
    gemara, rashi, tosafot, wide, narrow = _vilna()
    rashi.lines, tosafot.lines = rashi.lines[:30], tosafot.lines[:30]
    lower = _col(120, 540, 100 + 30 * 30 + 20, 22, 8, height=20, body=10.0)     # 420 wide, the commentary 260
    body = [gemara, rashi, tosafot, wide, narrow, lower]
    assert flow.talmud_streams(body)
    assert (lower.level, lower.lane) == (1, "left")
    assert (wide.level, narrow.level) == (2, 2)
    monkeypatch.setattr(flow, "MARGIN_BESIDE", False)       # as round 11 had it
    assert flow.talmud_streams(body)
    assert lower.level == 2


def test_a_narrow_block_of_small_type_under_the_central_text_is_still_notes():
    gemara, rashi, tosafot, wide, narrow = _vilna()
    rashi.lines, tosafot.lines = rashi.lines[:30], tosafot.lines[:30]
    low_notes = _col(120, 330, 100 + 30 * 30 + 20, 18, 8, height=16, body=8.0)   # narrower than a commentary column
    assert flow.talmud_streams([gemara, rashi, tosafot, wide, narrow, low_notes])
    assert low_notes.level == 2
