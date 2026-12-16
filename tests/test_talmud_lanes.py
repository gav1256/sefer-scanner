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
