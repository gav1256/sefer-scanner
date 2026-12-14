from pathlib import Path
import numpy as np

from PIL import Image, ImageDraw, ImageFilter

from sefer_ocr import rescan as R

from .conftest import TEXT, _font, needs_tesseract


def _slots(nums, w=2.5):
    return [[(n, w)] if n else [] for n in nums]


def _problems(nums):
    c, s = R.fit_numbers(_slots(nums))
    return R.sequence_problems(_slots(nums), c, s), s


def test_missing_pages_found_through_unread_numbers_and_slips():
    nums = [n for n in range(1, 31) if n not in (24, 25)]
    nums[9] = None      # a number OCR did not read
    nums[14] = 75       # a misread number
    probs, step = _problems(nums)
    assert step == 1.0
    assert probs == [{"type": "missing", "after": 22, "before": 23, "numbers": [24, 25], "count": 2,
                      "exact": True}]


def test_out_of_order():
    probs, _ = _problems(list(range(1, 12)) + list(range(13, 21)) + [12] + list(range(21, 26)))
    assert [p["type"] for p in probs] == ["out_of_order"]
    assert probs[0]["number"] == 12 and (probs[0]["after"], probs[0]["before"]) == (10, 11)
    # the same number twice is most often a misread digit, not a page sent twice
    probs, _ = _problems([1, 2, 3, 4, 5, 5, 6, 7, 8])
    assert probs == []


def test_folio_numbering():
    # a daf numbered on both sides: daf 5 missing
    probs, step = _problems([2, 2, 3, 3, 4, 4, 6, 6, 7, 7])
    assert step == 0.5 and probs[0]["numbers"] == [5]
    # numbered on the front of each leaf only
    probs, step = _problems([2, None, 3, None, 4, None, 6, None, 7, None, 8])
    assert step == 0.5 and probs[0]["numbers"] == [5]


def test_unnumbered_plates_are_not_missing_pages():
    # two picture pages without numbers between p. 10 and p. 11
    probs, _ = _problems(list(range(1, 11)) + [None, None] + list(range(11, 20)))
    assert probs == []


def test_number_candidates_english_and_hebrew():
    box = [0, 0, 1000, 1500]
    lines = [{"bbox": [100, 1420, 140, 1450], "text": "27", "conf": 90},
             {"bbox": [100, 40, 900, 80], "text": "CHAPTER 3 THE GATES", "conf": 90},
             {"bbox": [100, 600, 900, 640], "text": "In 1948 the 12 tribes", "conf": 90}]
    c = R.number_candidates(lines, box, set(), hebrew=False)
    assert c[0][0] == 27 and 1948 not in dict(c) and 12 not in dict(c)
    heb = [{"bbox": [100, 30, 900, 70], "text": "הלכות שבת קכג", "conf": 85}]
    assert R.number_candidates(heb, box, set(), hebrew=True)[0][0] == 123


def _page(path: Path, n: int | None, blur: float = 0, crop_bottom: int = 0):
    im = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(im)
    f = _font(34)
    y = 160
    for _ in range(5):
        for line in TEXT:
            d.text((150, y), line, font=f, fill="black")
            y += 52
        y += 30
    if n:
        d.text((600, 1640), str(n), font=f, fill="black")
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    if crop_bottom:
        im = im.crop((0, 0, 1240, 1754 - crop_bottom))
    im.save(path)


@needs_tesseract
def test_check_book(tmp_path):
    """Seven photos of a book: p. 15 never taken, p. 13 out of focus (so far
    that OCR suffers: a softer photo that still reads well is not called
    blurred), p. 17
    cut off at the foot."""
    from sefer_ocr.extract import extract
    src = tmp_path / "src"
    src.mkdir()
    imgs = []
    for i, n in enumerate([11, 12, 13, 14, 16, 17, 18], 1):
        p = src / f"img{i:02d}.png"
        _page(p, n, blur=4.5 if n == 13 else 0, crop_bottom=460 if n == 17 else 0)
        imgs.append(p)
    extract(imgs, tmp_path / "work", adapt="off")
    rep = R.check(tmp_path / "work")
    assert (tmp_path / "work" / "rescan.json").exists()
    acts = [(e["action"], e.get("where", e.get("after"))["image"]) for e in rep["rescan"]
            if e["action"] not in ("order", "assumed")]
    assert ("add", 4) in acts, rep["rescan"]
    missing = next(e for e in rep["rescan"] if e["action"] == "add")
    assert "p. 15" in missing["text"] and "image 4" in missing["text"] and "image 5" in missing["text"]
    retake = {e["where"]["image"]: e["text"] for e in rep["rescan"] if e["action"] == "retake"}
    assert "blurred" in retake.get(3, ""), rep["rescan"]
    assert "cut off" in retake.get(6, ""), rep["rescan"]
    assert set(retake) == {3, 6}
    assert "image 3 (img03.png)" in R.summary(rep)


def test_unclear_spot_and_typed_fix(tmp_path):
    import json
    import numpy as np
    work = tmp_path / "work"
    (work / "layout").mkdir(parents=True)
    (work / "pages").mkdir()
    Image.new("RGB", (1000, 1400), "white").save(work / "pages" / "p001.png")
    good = "The priests entered from the east in the morning"

    def seg(i, y, conf, text=good):
        return {"id": f"s{i}", "kind": "text", "bbox": [100, y, 900, y + 40], "text": text, "stream": "0:0",
                "lines": [{"bbox": [100, y, 900, y + 40], "text": text, "conf": conf, "height": 40, "body": 20}]}
    segs = [seg(i, 100 + 60 * i, 92) for i in range(1, 12)] + [seg(12, 900, 30, "Tha pri3sts ent ered frorn tbe")]
    lay = {"image": "p001.png", "size": [1000, 1400], "segments": segs, "direction": "ltr", "gutter": None,
           "streams": [{"id": "0:0", "page": 0}], "source": "p001.png"}
    (work / "layout" / "p001.json").write_text(json.dumps(lay))
    rep = R.check(work)
    spots = [e for e in rep["rescan"] if e["action"] == "unclear"]
    assert len(spots) == 1 and spots[0]["seg"] == "s12"
    crop = work / spots[0]["crop"]
    assert crop.exists() and np.array(Image.open(crop)).shape[0] > 40
    R.set_text(work, "p001", "s12", "The priests entered from the east", "typed")
    fixed = json.loads((work / "layout" / "p001.json").read_text())["segments"][-1]
    assert fixed["text"] == "The priests entered from the east" and fixed["fixed_by"] == "typed"
    assert fixed["ocr_text"].startswith("Tha")
    assert not [e for e in R.check(work)["rescan"] if e["action"] == "unclear"]


@needs_tesseract
def test_turned_page_found(tmp_path):
    import numpy as np
    p = tmp_path / "pg.png"
    _page(p, 12)
    g = np.array(Image.open(p).convert("L"))
    box = [0, 0, g.shape[1], g.shape[0]]
    assert R.turned(g, box, False) == 0
    assert R.turned(np.ascontiguousarray(np.rot90(g, 2)), box, False) == 180
    side = np.ascontiguousarray(np.rot90(g, 1))     # turned a quarter anticlockwise
    assert R.turned(side, [0, 0, side.shape[1], side.shape[0]], False) == 90


def test_swapped_pairs():
    """Facing pages saved the wrong way round (299, 298, 301, 300...)."""
    c = lambda n: [(n, 2.5)] if n else []
    assert R.swapped_pairs([c(1), c(3), c(2), c(4), c(6), c(5)]) == [1, 4]
    assert R.swapped_pairs([c(1), c(2), c(3), c(None)]) == []
    # one misread number (125 for 135, a stray 925) does not turn good pages round
    assert R.swapped_pairs([c(n) for n in [133, 134, 125, 136, 137, 925, 139, 140]]) == []
    assert R.swapped_pairs([c(n) for n in [159, 160, 1, 162, 163, 444, 165]]) == []
    # small figures at the foot of the text (4, 5, 8, 10) do not either
    assert R.swapped_pairs([c(n) for n in [37, 38, 4, 5, None, 8, 43, 10, 45, 46, 47]]) == []
    # a real swapped pair beside a misread is still turned
    assert R.swapped_pairs([c(n) for n in [10, 11, 13, 12, 14, 95, 16, 17]]) == [2]
    # a whole book saved that way: pairs whose numbers were not read turn too
    nums = [2, 1, 4, 3, 6, 5, 8, 7, None, None, 12, 11, 14, 13, 16, 15, 18, 17]
    assert R.swapped_pairs([c(n) for n in nums]) == list(range(0, 18, 2))


@needs_tesseract
def test_number_in_an_oval_and_a_border(tmp_path):
    """The page number printed in an oval inside a lace border at the foot
    is read on its own; the border is not a line of text."""
    im = Image.new("L", (1200, 1700), 255)
    d = ImageDraw.Draw(im)
    f = _font(34)
    y = 150
    for line in TEXT * 3:
        d.text((150, y), line, font=f, fill=0)
        y += 52
    for x in range(20, 1180, 24):                     # a lace border
        d.ellipse((x, 1585, x + 18, 1603), outline=0, width=2)
        d.line((x + 9, 1580, x + 9, 1608), fill=0, width=1)
    d.ellipse((520, 1565, 680, 1625), fill=255, outline=0, width=3)
    d.text((560, 1574), "246", font=_font(36), fill=0)
    gray = np.array(im)
    cands = R.printed_number(gray, [0, 0, 1200, 1700])
    assert cands and cands[0][0] == 246, cands
    border = {"bbox": [20, 1580, 1180, 1608], "text": "יי יא אוו", "conf": 10, "height": 28}
    assert R._ornament(gray, border)
    words = {"bbox": [150, 150, 1000, 190], "text": TEXT[0], "conf": 90, "height": 40}
    assert not R._ornament(gray, words)


def test_typed_page_number_wins(tmp_path):
    """A page number the person typed for a page without a readable number
    is used as read (not assumed)."""
    import json
    (tmp_path / "layout").mkdir()
    for i, n in enumerate([10, 11, None, 13, 14], 1):
        lines = [{"bbox": [100, 200 + 40 * k, 900, 230 + 40 * k], "text": f"word{k} other text here", "conf": 90,
                  "height": 30} for k in range(6)]
        if n:
            lines.append({"bbox": [480, 1650, 540, 1690], "text": str(n), "conf": 90, "height": 40})
        lay = {"size": [1000, 1700], "image": f"p{i:03d}.png", "segments": [
            {"id": "s1", "kind": "text", "bbox": [100, 200, 900, 1690], "lines": lines,
             "text": " ".join(l["text"] for l in lines)}]}
        (tmp_path / "layout" / f"p{i:03d}.json").write_text(json.dumps(lay))
    rep = R.check(tmp_path, write=False)
    third = rep["page_numbers"][2]
    # between p. 11 and p. 13 it can only be p. 12: counted, nothing to check
    assert third["printed"] == "p. 12" and third["counted"] and not third["assumed"]
    assert not any(e["action"] == "assumed" for e in rep["rescan"])
    (tmp_path / "page_numbers.json").write_text(json.dumps({"p003": 12}))
    rep = R.check(tmp_path, write=False)
    third = rep["page_numbers"][2]
    assert third["printed"] == "p. 12" and not third["assumed"] and third["typed"]


def test_read_digits_bold_face(monkeypatch):
    """A bold page number the figures-only reader gives up on (511 read as
    "Sit" by the general reader) or reads with confidence 0 is still read."""
    def fake(answers):
        return lambda img, psm, digits: answers.get((psm, digits), [])
    img = np.zeros((10, 10), np.uint8)
    monkeypatch.setattr(R, "_tess_words", fake({("7", False): [("Sit", 41.0)]}))
    assert R._read_digits(img) == ("511", 41.0)
    monkeypatch.setattr(R, "_tess_words", fake({("7", True): [("106", 0.0)], ("8", True): [("106", 45.0)],
                                                 ("7", False): [("1O6", 30.0)]}))
    assert R._read_digits(img) == ("106", 80.0)      # three readers agree
    monkeypatch.setattr(R, "_tess_words", fake({("7", True): [("314", 95.0)]}))
    assert R._read_digits(img) == ("314", 95.0)
    monkeypatch.setattr(R, "_tess_words", fake({("7", False): [("שלום", 90.0)]}))
    assert R._read_digits(img) is None


def test_sure_unknown_words_are_not_unclear():
    """Yiddish or names read with high confidence are words the list lacks,
    not a spot to retype; the same words read unsurely are still flagged."""
    lex = {w: 50 for w in "הוא אמר את זה".split()}
    text = "עס רוקט זיך קיין מאל נישט אוועק"

    def seg(conf):
        return {"id": "s1", "kind": "text", "bbox": [0, 0, 900, 40], "text": text,
                "lines": [{"bbox": [0, 0, 900, 40], "text": text, "conf": conf, "height": 40}]}
    assert R.unclear_segments([seg(94)], True, lex) == []
    assert len(R.unclear_segments([seg(75)], True, lex)) == 1


def test_page_number_past_the_last_reading_is_assumed(tmp_path):
    """A number counted on past the last page that was read is only a guess
    (an index, a blank page may lie between): the person is asked to check it.
    One counted between two readings is not."""
    import json
    (tmp_path / "layout").mkdir()
    for i, n in enumerate([10, None, 12, 13, None], 1):
        lines = [{"bbox": [100, 200 + 40 * k, 900, 230 + 40 * k], "text": f"word{k} other text here", "conf": 90,
                  "height": 30} for k in range(6)]
        if n:
            lines.append({"bbox": [480, 1650, 540, 1690], "text": str(n), "conf": 90, "height": 40})
        lay = {"size": [1000, 1700], "image": f"p{i:03d}.png", "segments": [
            {"id": "s1", "kind": "text", "bbox": [100, 200, 900, 1690], "lines": lines,
             "text": " ".join(l["text"] for l in lines)}]}
        (tmp_path / "layout" / f"p{i:03d}.json").write_text(json.dumps(lay))
    rep = R.check(tmp_path, write=False)
    pn = rep["page_numbers"]
    assert pn[1]["printed"] == "p. 11" and pn[1]["counted"] and not pn[1]["assumed"]
    assert pn[4]["printed"] == "p. 14" and pn[4]["assumed"] and not pn[4]["counted"]
    asked = [e for e in rep["rescan"] if e["action"] == "assumed"]
    assert len(asked) == 1 and [r["key"] for r in asked[0]["pages"]] == ["p005"]


def test_fitted_page_numbers_are_written_into_the_layouts(tmp_path, monkeypatch):
    """The number fitted over the book goes into each layout: read where it
    was read, counted where a page shows none or a misread one; what OCR read
    in the page-number box is left as it is."""
    import json
    (tmp_path / "layout").mkdir()
    for i, n in enumerate([10, 11, None, "1B", 14], 1):
        lines = [{"bbox": [100, 200 + 40 * k, 900, 230 + 40 * k], "text": f"word{k} other text here", "conf": 90,
                  "height": 30} for k in range(6)]
        segs = [{"id": "s1", "kind": "text", "bbox": [100, 200, 900, 430], "lines": lines,
                 "text": " ".join(l["text"] for l in lines)}]
        if n:
            ln = {"bbox": [480, 1650, 540, 1690], "text": str(n), "conf": 90, "height": 40}
            segs.append({"id": "s2", "kind": "text", "role": "pageno", "bbox": ln["bbox"], "lines": [ln], "text": str(n)})
        lay = {"size": [1000, 1700], "image": f"p{i:03d}.png", "segments": segs}
        (tmp_path / "layout" / f"p{i:03d}.json").write_text(json.dumps(lay))
    before = [(tmp_path / "layout" / f"p{i:03d}.json").stat().st_mtime_ns for i in range(1, 6)]
    rep = R.check(tmp_path)
    lays = [json.loads((tmp_path / "layout" / f"p{i:03d}.json").read_text()) for i in range(1, 6)]
    got = [(l["page_numbers"][0]["number"], l["page_numbers"][0]["how"]) for l in lays]
    assert got == [(10, "read"), (11, "read"), (12, "counted"), (13, "counted"), (14, "read")]
    assert lays[2]["page_numbers"][0]["label"] == "p. 12" == rep["page_numbers"][2]["printed"]
    assert [l["segments"][-1].get("page_number") for l in lays] == [10, 11, None, 13, 14]
    assert lays[3]["segments"][-1]["text"] == "1B"              # OCR's reading is not overwritten
    # the files keep their time, and a second check has nothing to write
    assert [(tmp_path / "layout" / f"p{i:03d}.json").stat().st_mtime_ns for i in range(1, 6)] == before
    wrote = []
    real = R.fileio.write_json
    monkeypatch.setattr(R.fileio, "write_json", lambda p, d, **k: wrote.append(p.name) or real(p, d, **k))
    R.check(tmp_path)
    assert wrote == ["rescan.json"]
    # write=False leaves the layouts alone
    (tmp_path / "page_numbers.json").write_text(json.dumps({"p003": 12}))
    R.check(tmp_path, write=False)
    assert json.loads((tmp_path / "layout" / "p003.json").read_text())["page_numbers"][0]["how"] == "counted"
    R.check(tmp_path)
    assert json.loads((tmp_path / "layout" / "p003.json").read_text())["page_numbers"][0]["how"] == "typed"


def test_fixed_boxes_are_carried_to_a_second_reading(tmp_path):
    """The page is read again with the reader tuned to the book: text typed
    for a box of the first reading goes to the box in the same place."""
    import json
    from sefer_ocr import rescan
    old = {"segments": [{"id": "s1", "bbox": [100, 100, 900, 140], "text": "typed text", "ocr_text": "tvped texl",
                         "fixed_by": "typed"},
                        {"id": "s2", "bbox": [100, 200, 900, 240], "text": "as read"},
                        {"id": "s3", "bbox": [100, 900, 900, 940], "text": "gone", "fixed_by": "typed"}]}
    new = {"adapted": True, "segments": [{"id": "s1", "bbox": [100, 200, 900, 240], "text": "as read better"},
                                         {"id": "s2", "bbox": [104, 98, 906, 141], "text": "typed tex1"}]}
    lp = tmp_path / "p001.json"
    lp.write_text(json.dumps(new), encoding="utf-8")
    assert rescan.carry_fixes(old, lp) == 1          # s3's place holds no box now
    a, b = json.loads(lp.read_text(encoding="utf-8"))["segments"]
    assert a == new["segments"][0]
    assert (b["text"], b["fixed_by"], b["ocr_text"], b["id"]) == ("typed text", "typed", "typed tex1", "s2")
    assert rescan.carry_fixes({"segments": old["segments"][1:2]}, lp) == 0
