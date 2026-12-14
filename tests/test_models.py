"""Extra models (models.py) and DictaRashi's choice of lines (rashi.apply),
without downloads or tesseract."""
from PIL import Image

from sefer_ocr import models, rashi


def test_combined_folder_links_every_model_first_folder_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("SEFER_OCR_CACHE", str(tmp_path / "cache"))
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "heb.traineddata").write_bytes(b"mine")
    (b / "heb.traineddata").write_bytes(b"system")
    (b / "eng.traineddata").write_bytes(b"eng")
    out = models.combined([a, None, b])
    assert sorted(p.name for p in out.glob("*.traineddata")) == ["eng.traineddata", "heb.traineddata"]
    assert (out / "heb.traineddata").read_bytes() == b"mine"
    assert models.combined([a, b]) == out  # the same folder next time


def test_stock_choice_needs_nothing():
    assert models.hebrew_setup("stock", "/x") == ("/x", "heb")


def _seg(stream, texts):
    lines = [{"bbox": [0, 40 * i, 500, 40 * i + 30], "body": 20.0, "text": t, "conf": 70.0}
             for i, t in enumerate(texts)]
    return {"kind": "text", "stream": stream, "lines": lines, "text": " ".join(texts)}


def _run(monkeypatch, segs, streams, readings):
    monkeypatch.setattr(rashi, "ensure_model", lambda tessdata=None: tessdata)
    monkeypatch.setattr(rashi, "read_lines", lambda im, lines, d, **kw: [readings(l) for l in lines])
    monkeypatch.setattr(rashi, "SKIP_UNUSED", False)   # these check the vote itself, on every line
    return rashi.apply(Image.new("L", (10, 10)), segs, streams, "auto")


def test_main_text_in_rashi_script_goes_to_dictarashi(monkeypatch):
    """A main stream that the model reads clearly better, line after line, is
    Rashi script: all its lines take the model's reading."""
    seg = _seg("0:0", ["6ס 5ל 1כ", "ס6 ל5 כ1", "6ל5 1ס", "5כ 6ל"])
    n = _run(monkeypatch, [seg], [{"id": "0:0", "level": 0}], lambda l: ("אם לא עכשיו", 90.0))
    assert n == 4 and seg["text"].startswith("אם לא עכשיו")


def test_pointed_main_text_stays_with_heb(monkeypatch):
    """Pointed square type (a Chumash) is never voted Rashi script, even when
    the model's unpointed reading scores higher."""
    seg = _seg("0:0", ["בְּרֵאשִׁית בָּרָא אֱלֹהִים"] * 4)
    n = _run(monkeypatch, [seg], [{"id": "0:0", "level": 0}], lambda l: ("בראשית ברא אלהים", 95.0))
    assert n == 0 and "בְּרֵאשִׁית" in seg["text"]


def test_square_main_text_stays_when_few_lines_vote(monkeypatch):
    seg = _seg("0:0", ["אם לא עכשיו", "אימתי", "ואם לא", "מי לי"])
    read = {0: ("אם לא עכשיו", 95.0)}
    n = _run(monkeypatch, [seg], [{"id": "0:0", "level": 0}],
             lambda l: read.get(l["bbox"][1] // 40, ("אם לא", 20.0)))
    assert n == 0


def test_rashi_crop_keeps_a_thin_margin():
    """The line crop takes a thin margin only: a wider one reaches into the
    tightly set lines above and below."""
    im = Image.new("L", (400, 200), 255)
    c = rashi._crop(im, [10, 100, 390, 140], body=30.0)
    assert c.height <= 40 + 2 * 4 + 1


def test_yiddish_choice_uses_the_yid_model(tmp_path):
    (tmp_path / "yid.traineddata").write_bytes(b"x")
    assert models.hebrew_setup("yiddish", str(tmp_path)) == (str(tmp_path), "yid")
