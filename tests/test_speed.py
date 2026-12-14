"""The time savers must not change what is read: fast PNG saves, note
markers read in one tesseract call, and the Rashi pass that stops reading
once its vote is settled."""
import copy
import random

import numpy as np
from PIL import Image, ImageDraw

from sefer_ocr import extract, fileio, rashi

from .conftest import _font, needs_tesseract


def test_save_png_keeps_the_pixels(tmp_path):
    rng = np.random.default_rng(1)
    im = Image.fromarray(rng.integers(0, 255, (60, 80, 3), dtype=np.uint8))
    im.save(tmp_path / "a.png")
    fileio.save_png(im, tmp_path / "b.png")
    fileio.save_png(im, tmp_path / "c.png", temp=True)
    a = np.array(Image.open(tmp_path / "a.png"))
    assert np.array_equal(a, np.array(Image.open(tmp_path / "b.png")))
    assert np.array_equal(a, np.array(Image.open(tmp_path / "c.png")))


@needs_tesseract
def test_read_small_reads_all_boxes_in_one_call_like_one_by_one():
    im = Image.new("RGB", (900, 300), "white")
    d = ImageDraw.Draw(im)
    boxes = []
    for i, t in enumerate(["12", "7", "345", "86"]):
        x = 60 + 200 * i
        d.text((x, 100), t, font=_font(30), fill="black")
        boxes.append(list(d.textbbox((x, 100), t, font=_font(30))))
    boxes.append([700, 220, 760, 260])   # an empty box still gets an answer
    together = extract.read_small(im, boxes, "eng", height=40)
    assert together == [extract.read_small(im, [b], "eng", height=40)[0] for b in boxes]
    assert together[:4] == ["12", "7", "345", "86"]
    assert extract.read_small(im, [], "eng") == []


SQUARE = "אמר רבי יוחנן משום רבי שמעון"      # a clean square-type reading
JUNK = "6ל5 ש5ג5 a6b 55"                      # Rashi script read by the square model


def _page(rng, n_streams, side=False):
    segs, streams = [], []
    for s in range(n_streams):
        streams.append({"id": f"st{s}", "level": 1 if side and s else 0})
        kind = rng.choice(["square", "rashi", "mixed"])
        for g in range(rng.randint(1, 4)):
            lines = []
            for _ in range(rng.randint(1, 9)):
                r = kind == "rashi" or (kind == "mixed" and rng.random() < 0.6)
                t = JUNK if r else SQUARE
                if rng.random() < 0.15:
                    t = "בְּרֵאשִׁית בָּרָא אֱלֹהִים"   # a pointed verse
                lines.append({"text": t, "conf": float(rng.randint(60, 96)), "bbox": [0, 0, 10, 10], "_r": r})
            segs.append({"id": f"s{s}_{g}", "kind": "text", "stream": f"st{s}", "lines": lines, "text": ""})
    return segs, streams


def _fake_reader(calls):
    def read(im, lines, model_dir, workers=None, model=rashi.MODEL):
        calls.append(len(lines))
        out = []
        for ln in lines:
            # the model reads Rashi type well and square type a little worse
            conf = 92.0 if ln["_r"] else ln["conf"] - 12
            out.append([(conf, [(c, [(c, 100.0)]) for c in w]) for w in "אלא שאני התם".split()])
        return out
    return read


def test_rashi_pass_gives_the_same_result_when_it_stops_reading_early(monkeypatch):
    monkeypatch.setattr(rashi, "ensure_model", lambda t=None: None)
    rng = random.Random(7)
    saved = full = 0
    for trial in range(150):
        segs, streams = _page(rng, rng.randint(1, 3), side=trial % 5 == 0)
        a, b = copy.deepcopy(segs), copy.deepcopy(segs)
        ca, cb = [], []
        monkeypatch.setattr(rashi, "SKIP_UNUSED", False)
        monkeypatch.setattr(rashi, "_read_raw", _fake_reader(ca))
        na = rashi.apply(None, a, streams, "auto", None, square=None)
        monkeypatch.setattr(rashi, "SKIP_UNUSED", True)
        monkeypatch.setattr(rashi, "_read_raw", _fake_reader(cb))
        nb = rashi.apply(None, b, streams, "auto", None, square=None)
        assert (na, a) == (nb, b), trial
        assert sum(cb) <= sum(ca)
        saved += sum(ca) - sum(cb)
        full += sum(ca)
    assert saved > 0   # the square pages among them were not read in full


def test_vote_sample_reads_nothing_on_a_pointed_page_and_all_with_commentary():
    pointed = {"text": "בְּרֵאשִׁית בָּרָא אֱלֹהִים אֵת הַשָּׁמַיִם", "conf": 90.0}
    todo = [{"stream": "a", "lines": [dict(pointed) for _ in range(12)]}]
    assert rashi._vote_sample(todo, {"a": 0}) == []
    assert rashi._vote_settled(todo, {})
    assert rashi._vote_sample(todo + [{"stream": "b", "lines": [dict(pointed)]}], {"a": 0, "b": 1}) is None
    plain = [{"stream": "a", "lines": [{"text": SQUARE, "conf": 93.0} for _ in range(20)]}]
    sample = rashi._vote_sample(plain, {"a": 0})
    assert 8 < len(sample) < 14 and len({id(x) for x in sample}) == len(sample)
    assert not rashi._vote_settled(plain, {})
    assert rashi._vote_settled(plain, {id(ln): ("אלא שאגי", 60.0) for ln in sample})
    # a stream that reads better as Rashi script is never settled early
    assert not rashi._vote_settled(plain, {id(ln): (SQUARE, 99.0) for ln in sample})
