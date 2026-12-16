"""Round 14: the fine line-spacing test of a Talmud page's central text
(flow.PITCH_FINE), and the side a commentary set across the foot of the
page is filed with (flow.WIDE_LANE)."""
from sefer_ocr import flow


def _col(x0, x1, n, pitch, body, y0=100):
    return flow.Block([flow.Line([x0, int(y0 + pitch * i), x1, int(y0 + pitch * i) + 20], body, 20) for i in range(n)])


def test_a_central_text_set_four_percent_wider_in_clearly_larger_type_is_wider_set():
    """Round 14: PITCH_FINE 1.03 (Berakhot 20b's central text is set 1.062
    wider than its commentaries: 1.05 left a margin of 0.012)."""
    m = _col(400, 800, 30, 27.0, 14.0)
    side = [_col(100, 380, 40, 26.0, 12.0), _col(820, 1100, 40, 26.0, 12.0)]
    assert flow._wider_set(m, *side)                        # 1.038 wider, type 1.17 larger
    assert not flow._wider_set(_col(400, 800, 30, 27.0, 12.5), *side)   # type only 1.04 larger
    assert not flow._wider_set(_col(400, 800, 30, 26.5, 14.0), *side)   # 1.019 wider


def _wide_page():
    cen = _col(400, 800, 20, 32.0, 14.0, y0=100)                # the central text, down to y 740
    left = _col(100, 380, 31, 26.0, 12.0, y0=100)               # a commentary down to y 900 ...
    right = _col(820, 1100, 15, 26.0, 12.0, y0=100)             # ... the other ends at y 484
    under = _col(150, 1100, 8, 26.0, 12.0, y0=925)              # across the page under both, its middle right of the centre's
    return [cen, left, right, under]


def test_a_commentary_across_the_foot_goes_on_from_the_column_that_runs_down_to_it(monkeypatch):
    """Round 14 (Avodah Zarah 20a): Tosafot set across the page under the
    Gemara took Rashi's side whenever its middle leant that way."""
    blocks = _wide_page()
    assert flow.assign_streams(blocks, "rtl", []) == "talmud"
    cen, left, right, under = blocks
    assert (cen.level, left.level, left.lane, right.lane) == (0, 1, "left", "right")
    assert (under.level, under.lane) == (1, "left")
    monkeypatch.setattr(flow, "WIDE_LANE", False)
    blocks = _wide_page()
    flow.assign_streams(blocks, "rtl", [])
    assert blocks[3].lane == "right"


def test_a_second_block_across_the_foot_goes_on_from_the_first_and_a_tie_keeps_the_side():
    """Sukkah 30b: Tosafot across the page under the Gemara, and more of it
    across the page under that; Shabbat 75a: a block across the page under
    two columns that end on the same row is left on its side."""
    blocks = _wide_page()
    lower = _col(150, 1100, 6, 26.0, 12.0, y0=1140)          # its middle right of the centre's
    blocks.append(lower)
    flow.assign_streams(blocks, "rtl", [])
    assert (blocks[3].lane, lower.level, lower.lane) == ("left", 1, "left")
    cen = _col(400, 800, 20, 32.0, 14.0, y0=100)
    left = _col(100, 380, 31, 26.0, 12.0, y0=100)
    right = _col(820, 1100, 31, 26.0, 12.0, y0=100)           # both end on y 900
    under = _col(150, 1100, 8, 26.0, 12.0, y0=925)
    flow.assign_streams([cen, left, right, under], "rtl", [])
    assert (left.lane, right.lane, under.lane) == ("left", "right", "right")


def test_under_two_columns_ending_on_one_row_a_first_line_under_one_of_them_tells():
    """Chullin 100a: Rashi and Tosafot end on the same row over a block
    across the page whose first line stands under Tosafot alone."""
    cen = _col(400, 800, 20, 32.0, 14.0, y0=100)
    left = _col(100, 380, 31, 26.0, 12.0, y0=100)
    right = _col(820, 1100, 31, 26.0, 12.0, y0=100)
    under = _col(150, 1100, 8, 26.0, 12.0, y0=925)
    under.lines[0].bbox = [110, 925, 370, 945]
    flow.assign_streams([cen, left, right, under], "rtl", [])
    assert under.lane == "left"


def test_the_central_texts_own_type_is_central_where_its_lines_run_closer(monkeypatch):
    """Bomberg Bava Batra 150a: the Gemara widens under a short commentary,
    its lines a little closer (0.915 of the column's spacing above): in
    the central text's own type, clearly larger than the commentaries', it
    is still the central text."""
    def page():
        cen = _col(400, 800, 12, 32.0, 14.0, y0=100)
        left = _col(100, 380, 13, 26.0, 12.0, y0=100)
        right = _col(820, 1100, 40, 26.0, 12.0, y0=100)
        wider = _col(100, 800, 10, 29.3, 14.0, y0=480)
        return [cen, left, right, wider]
    blocks = page()
    assert flow.assign_streams(blocks, "rtl", []) == "talmud"
    assert (blocks[3].level, blocks[2].level) == (0, 1)
    monkeypatch.setattr(flow, "CENTRAL_BY_SIZE", False)
    blocks = page()
    flow.assign_streams(blocks, "rtl", [])
    assert blocks[3].level == 1
