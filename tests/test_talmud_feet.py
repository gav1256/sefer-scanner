"""Round 14: on a Talmud page the commentaries running on under a rule
below the Gemara are not footnotes; notes in clearly smaller type are
(elements._footnotes)."""
import numpy as np

from sefer_ocr import elements


def _seg(i, box, body, stream, n=3):
    x0, y0, x1, y1 = box
    h = (y1 - y0) // n
    return {"id": f"s{i}", "bbox": list(box), "role": "", "kind": "text", "stream": stream, "para": f"p{i}",
            "text": "שורה", "lines": [{"bbox": [x0, y0 + k * h, x1, y0 + (k + 1) * h], "body": body, "height": h,
                                        "text": "שורה של טקסט", "conf": 90} for k in range(n)]}


def _lay(kinds):
    segs = [_seg(1, (300, 100, 900, 700), 20, "0:0", 20),       # the central text, in large type
            _seg(2, (100, 100, 280, 1200), 12, "0:1r", 40),     # a commentary beside it ...
            _seg(3, (300, 760, 900, 1100), 12, "0:1r", 12),     # ... running on under a rule below it
            _seg(4, (100, 1220, 900, 1300), 7, "0:1r", 5)]      # notes across the foot, in small type
    return {"segments": segs, "paragraphs": [{"id": f"p{i}", "segs": [f"s{i}"], "stream": s["stream"]}
                                             for i, s in enumerate(segs, 1)],
            "streams": [{"id": "0:0", "paragraphs": ["p1"], "level": 0},
                        {"id": "0:1r", "paragraphs": ["p2", "p3", "p4"], "level": 1}],
            "page_kinds": kinds}


def _feet(lay):
    gray = np.full((1400, 1000), 255, np.uint8)
    pg = elements.Page(gray, gray < 128, lay["segments"])
    rule = {"type": "rule", "bbox": [300, 730, 900, 734], "holds": []}
    elements._footnotes(lay, pg, [rule])
    return [s["id"] for s in lay["segments"] if s.get("role") == "footnote"]


def test_commentary_under_a_rule_on_a_talmud_page_is_not_footnotes(monkeypatch):
    # the notes in type smaller than the commentary's are footnotes; the commentary stays
    assert _feet(_lay(["talmud"])) == ["s4"]
    # on a page of plain text everything under the rule is, as before
    assert _feet(_lay(["plain"])) == ["s3", "s4"]
    monkeypatch.setattr(elements, "FOOT_TALMUD", False)
    assert _feet(_lay(["talmud"])) == ["s3", "s4"]
