"""library.py: a scanned book lined up with its typed text."""
import json
import random

import pytest

from sefer_ocr import adapt, extract, lexicon, library as L

LETTERS = "אבגדהזחטכלמנסעפצקרשת"


@pytest.fixture
def lib(tmp_path, monkeypatch):
    """Three made-up books of 3000 words, one of them kept twice."""
    monkeypatch.setenv("SEFER_OCR_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("SEFER_OCR_LIBRARY", raising=False)
    rnd = random.Random(1)
    vocab = ["".join(rnd.choice(LETTERS) for _ in range(rnd.randint(3, 6))) for _ in range(900)]
    d = tmp_path / "lib"
    (d / "links").mkdir(parents=True)
    books = {}
    for name in ("אחד", "שנים", "שלשה"):
        ws = [rnd.choice(vocab) for _ in range(3000)]
        books[name] = ws
        (d / f"{name}.txt").write_text("<h1>שם</h1>\n" + " ".join(ws), encoding="utf-8")
    (d / "עותק.txt").write_text(" ".join(books["אחד"]), encoding="utf-8")
    (d / "links" / "not_a_book.txt").write_text(" ".join(books["אחד"]), encoding="utf-8")
    monkeypatch.setattr(L, "SAMPLE", 2)
    monkeypatch.setattr(lexicon, "load", lambda *a: {w: 500 for w in vocab})
    return d, books, vocab


def page(tmp_path, name, lines, **more):
    p = tmp_path / f"{name}.json"
    segs = [{"id": i, "text": t, "lines": [{"text": t, "bbox": [0, 10 * i, 100, 10 * i + 9]}]} for i, t in enumerate(lines)]
    p.write_text(json.dumps({"extractor": 3, "segments": segs, **more}, ensure_ascii=False), encoding="utf-8")
    return p


def rows(ws, start, n=30, size=9):
    return [" ".join(ws[start + k * size:start + (k + 1) * size]) for k in range(n)]


def texts(p):
    return [s["lines"][0]["text"] for s in json.loads(p.read_text(encoding="utf-8"))["segments"]]


def test_nearest_and_ops():
    assert L._nearest("אבגד", "תתאבזדתת") == (1, 6)
    ops = L._ops("אבגד", "תתאבזד")
    assert [k for k, _, _ in ops] == ["=", "=", "s", "="]
    assert ops[2] == ("s", 2, 4)
    assert [k for k, _, _ in L._ops("אבד", "אבגד")] == ["=", "=", "+", "="]
    assert L._nearest("אבגד" * 30, "שש" + "אבגד" * 30) == (0, 122)     # longer than a machine word


def test_identify_finds_the_books_once(lib):
    d, books, _ = lib
    got = L.identify(books["אחד"][100:500] + books["שלשה"][900:1200], d)
    assert len(got) == 2                       # the second copy adds nothing
    assert got[1][0] == "שלשה.txt"
    files, h, _ = L.index(d)
    assert not any("links" in f for f in files) and len(h)


def test_each_line_goes_to_its_text(lib, tmp_path):
    d, books, _ = lib
    a, b = rows(books["אחד"], 300, 10), rows(books["שנים"], 1200, 10)
    p = page(tmp_path, "p1", [x for ab in zip(a, b) for x in ab])
    m = L.match_book([p], d)
    names = [m.texts[m.lines[p][i, 0][0]].name for i in range(20)]
    assert all("שנים" in n for n in names[1::2]) and not any("שנים" in n for n in names[::2])


def test_repairs_the_face_not_the_edition(lib, tmp_path):
    d, books, vocab = lib
    good = rows(books["אחד"], 0, 40)
    read = [t.replace("ב", "כ", 1) if i % 2 else t for i, t in enumerate(good)]
    ws = read[4].split()
    ws[4] = next(v for v in vocab if v != ws[4] and len(v) == len(ws[4]) and L._nearest(v, ws[4])[0] > 2)
    read[4] = " ".join(ws)                     # another word: this edition's
    p = page(tmp_path, "p1", read)
    assert L.fix_layouts([p], d)
    out = texts(p)
    assert out[4] == read[4]
    assert sum(a == b for a, b in zip(out, good)) == 39
    lay = json.loads(p.read_text(encoding="utf-8"))
    assert ["כ", "ב"] in [x[:2] for x in lay["library"]["pairs"]]
    assert lay["segments"][5]["text"] == out[5]
    assert L.fix_layouts([p], d) == 0          # nothing more the second time


def test_no_library_or_another_book(lib, tmp_path):
    d, _, vocab = lib
    rnd = random.Random(5)
    p = page(tmp_path, "p1", rows([rnd.choice(vocab) for _ in range(400)], 0))
    before = p.read_bytes()
    assert L.fix_layouts([p], None) == 0
    assert L.fix_layouts([p], tmp_path / "nowhere") == 0
    assert L.fix_layouts([p], d) == 0
    assert p.read_bytes() == before


def test_typed_and_fixed_words_stay(lib, tmp_path):
    d, books, _ = lib
    read = [t.replace("ב", "כ", 1) for t in rows(books["אחד"], 0, 40)]
    p = page(tmp_path, "p1", read)
    lay = json.loads(p.read_text(encoding="utf-8"))
    lay["segments"][3]["fixed_by"] = "person"
    lay["segments"][7]["lines"][0]["word_fixes"] = [1]
    p.write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
    L.fix_layouts([p], d)
    out = texts(p)
    assert out[3] == read[3] and out[7] == read[7]


def test_labels_say_what_is_printed(lib, tmp_path):
    d, books, vocab = lib
    good = rows(books["אחד"], 0, 40)
    read = [t.replace("ב", "כ", 1) for t in good]
    read[6] = read[6].split(" ", 1)[1] and " ".join(read[6].split()[:4] + ["תתתתתת"] + read[6].split()[4:])
    p = page(tmp_path, "p1", read)
    m = L.match_book([p], d)
    lab = L.labels(m, lexicon.load())
    assert lab["p1", (0, 10, 100, 19)] == good[1]
    assert lab["p1", (0, 60, 100, 69)] is None   # a word the typed text lacks


def test_finish_passes_the_library(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(extract._library, "fix_layouts", lambda lays, lib: seen.append(lib))
    p = page(tmp_path, "x", ["שלום עולם"], page={"width": 100, "height": 100})
    (tmp_path / "layout").mkdir()
    for f in ("fix_square", "fix_strong", "fix_split_chet", "fix_display"):
        monkeypatch.setattr(adapt, f, lambda *a: 0)
    monkeypatch.setattr(extract.marks, "drop_stray_layouts", lambda *a: 0)
    monkeypatch.setattr(extract, "write_links", lambda *a: [])
    monkeypatch.setattr(extract.language, "tag_layouts", lambda *a: {})
    extract.finish(tmp_path, [p], known_text="off", library="/a/b")
    assert seen == ["/a/b"]


@pytest.mark.parametrize("w,name", [("אלדים", True), ("האלדים", True), ("אלקיך", True), ("ואלהינו", True), ("ה", True),
                                    ("אליעזר", False), ("הדבר", False), ("אלמנה", False), ("שהיה", False)])
def test_names_are_left_as_printed(w, name):
    assert bool(L._NAME.fullmatch(w)) is name
