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


@needs_tesseract
def test_pages_read_in_a_pool_give_the_same_files_as_one_by_one(tmp_path):
    from .conftest import make_page
    imgs = []
    for i in (1, 2, 3):
        p = tmp_path / f"page_{i:03d}.png"
        make_page(p, i)
        imgs.append(p)
    outs = {}
    for w in (1, 2):
        work = tmp_path / f"w{w}"
        got = extract.extract(imgs, work, rashi_mode="off", workers=w)
        assert [p.stem for p in got] == ["page_001", "page_002", "page_003"]
        outs[w] = [p.read_bytes() for p in got] + [(work / "flow.json").read_bytes()]
    assert outs[1] == outs[2]


def test_default_workers_can_be_set_and_is_modest(monkeypatch):
    monkeypatch.delenv(extract.WORKERS_ENV, raising=False)
    assert 1 <= extract.default_workers() <= 4
    monkeypatch.setenv(extract.WORKERS_ENV, "1")
    assert extract.default_workers() == 1
    monkeypatch.setenv(extract.WORKERS_ENV, "6")
    assert extract.default_workers() == 6
    monkeypatch.setenv(extract.WORKERS_ENV, "many")
    monkeypatch.setattr(extract.sys, "frozen", True, raising=False)
    assert extract.default_workers() == 1


def test_read_pages_goes_on_one_by_one_when_the_pool_breaks(tmp_path, monkeypatch):
    import concurrent.futures as cf
    from concurrent.futures.process import BrokenProcessPool

    class Broken:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def submit(self, *a): raise BrokenProcessPool("no workers")

    seen = []
    monkeypatch.setattr(cf, "ProcessPoolExecutor", Broken)
    monkeypatch.setattr(extract, "_read_page", lambda img, *a: seen.append(img) or img)
    jobs = [(tmp_path / f"p{i}.png", "src", tmp_path) for i in range(3)]
    assert extract._read_pages(jobs, 3) == [j[0] for j in jobs] and len(seen) == 3


def test_progress_counts_only_pages_read_now_and_can_stop(tmp_path, monkeypatch):
    def fake(img, src, layout_dir, *a):
        lp = layout_dir / (img.stem + ".json")
        lp.write_text("{}", encoding="utf-8")
        return lp
    monkeypatch.setattr(extract, "_read_page", fake)
    jobs = [(tmp_path / f"p{i}.png", "src", tmp_path) for i in range(4)]
    (tmp_path / "p1.json").write_text("{}", encoding="utf-8")      # read on an earlier run
    seen = []
    out = extract._read_pages(jobs, 1, lambda done, total, name: seen.append((done, total, name)))
    assert out == [tmp_path / f"p{i}.json" for i in range(4)]
    assert seen == [(1, 3, "p0.png"), (2, 3, "p2.png"), (3, 3, "p3.png")]

    # a caller stops the reading by raising from progress(): what was read stays
    for i in (2, 3):
        (tmp_path / f"p{i}.json").unlink()

    class Stop(Exception):
        pass

    def stop(done, total, name):
        raise Stop
    import pytest
    with pytest.raises(Stop):
        extract._read_pages(jobs, 1, stop)
    assert (tmp_path / "p2.json").exists() and not (tmp_path / "p3.json").exists()
