from sefer_ocr import google_ocr as G


def word(t, x, y, br="SPACE"):
    syms = [{"text": c} for c in t]
    syms[-1]["property"] = {"detectedBreak": {"type": br}}
    return {"boundingBox": {"vertices": [{"x": x, "y": y}, {"x": x + 20, "y": y}, {"x": x + 20, "y": y + 10},
                                         {"x": x, "y": y + 10}]}, "symbols": syms}


def ans(ws):
    return {"fullTextAnnotation": {"pages": [{"blocks": [{"paragraphs": [{"words": ws}]}]}]}}


def seg(kind, lines):
    return {"kind": kind, "text": " ".join(lines_[0] for lines_ in lines),
            "lines": [{"text": t, "bbox": b} for t, b in lines]}


def test_latin_line_replaced_hebrew_kept():
    lay = {"segments": [seg("text", [("Abrabam bigh", [0, 0, 100, 12]), ("יום", [0, 20, 100, 32])]),
                        seg("keep", [("ויבוא", [0, 40, 100, 52])])]}
    a = ans([word("Abraham", 2, 1), word("high", 40, 1, "EOL_SURE_SPACE"), word("-", 40, 21),
             word("ויבא", 2, 41)])
    st = G.apply(lay, a)
    assert st == {"lines": 1, "segments": 1}
    s = lay["segments"][0]
    assert s["text"] == "Abraham high יום" and s["text_ocr"] == "Abrabam bigh יום"
    assert lay["segments"][1]["lines"][0]["text"] == "ויבוא"


def test_hyphen_joins_across_lines():
    lay = {"segments": [seg("text", [("exarn", [0, 0, 100, 12]), ("ple text", [0, 20, 100, 32])])]}
    a = ans([word("exam", 2, 1, "HYPHEN"), word("ple", 2, 21), word("text", 40, 21)])
    G.apply(lay, a)
    assert lay["segments"][0]["text"] == "example text"
