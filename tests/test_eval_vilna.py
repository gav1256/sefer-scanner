"""tools/eval_vilna.py: how a Talmud page's lines are filed and in which
order they are read, against the reference text of the daf (round 12:
the reading order; round 11's filing had no test)."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("rapidfuzz")
TOOLS = Path(__file__).resolve().parents[1] / "tools"
spec = importlib.util.spec_from_file_location("eval_vilna", TOOLS / "eval_vilna.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

WORDS = ("אמר רבא הלכה כרבי יהודה בשבת שחל להיות בערב פסח מבערין את הכל מלפני השבת דברי רבי מאיר וחכמים אומרים "
         "בזמנן רבי אלעזר בר צדוק אומר תרומה מלפני השבת וחולין בזמנן תנו רבנן ארבעה עשר שחל להיות בשבת משיירין מזון "
         "שתי סעודות כדי לאכול עד ארבע שעות ומבער את השאר קודם זמן איסורו ואינו רשאי לטלטלו אחר כך שנאמר תשביתו").split()
RASHI = ("מבערין את הכל חולין ותרומה חוץ מכדי אכילתו בזמנן בארבעה עשר שחרית שהרי יכול לבער חמצו לכלב ולבהמה "
         "תרומה אינה נאכלת לזרים ולא לבהמה ולשהותה אי אפשר לפיכך מבערה מלפני השבת משיירין מזון שתי סעודות").split()


def _lines(words, n=5):
    return [" ".join(words[i:i + n]) for i in range(0, len(words) - n + 1, n)]


def _lay(gemara, rashi, margin=(), kinds=("talmud",)):
    """A layout: one paragraph (and segment) a line, the streams reading their paragraphs in the order given."""
    segs, streams = [], []
    for sid, level, lines in (("0:0", 0, gemara), ("0:1r", 1, rashi), ("0:2r", 2, margin)):
        ps = []
        for t in lines:
            ps.append(f"p{len(segs)}")
            segs.append({"stream": sid, "para": ps[-1], "lines": [{"text": t}]})
        streams.append({"id": sid, "level": level, "paragraphs": ps})
    return {"segments": segs, "streams": streams, "page_kinds": list(kinds)}


GT = {"gemara": ev.norm(" ".join(WORDS)), "rashi": ev.norm(" ".join(RASHI)), "tosafot": ""}


def test_longest_rising():
    assert ev._longest_rising([]) == 0
    assert ev._longest_rising([1, 2, 3]) == 3
    assert ev._longest_rising([5, 6, 1, 2, 3, 7]) == 4
    assert ev._longest_rising([3, 3, 3]) == 1


def test_lines_read_in_the_references_order_score_full():
    g, r = _lines(WORDS), _lines(RASHI)
    o = ev.stream_order(_lay(g, r), GT)
    assert o["pairs"] == len(g) - 1 + len(r) - 1 and o["follow"] == o["pairs"]
    assert o["placed"] == len(g) + len(r) and o["in_sequence"] == o["placed"]


def test_a_block_read_out_of_place_breaks_a_pair_and_loses_its_lines_from_the_sequence():
    g, r = _lines(WORDS), _lines(RASHI)
    moved = g[3:] + g[:3]             # the first three lines read last
    o = ev.stream_order(_lay(moved, r), GT)
    assert o["pairs"] - o["follow"] == 1
    assert o["placed"] - o["in_sequence"] == 3


def test_the_order_is_that_of_the_streams_paragraphs_not_of_the_segments():
    g, r = _lines(WORDS), _lines(RASHI)
    lay = _lay(g, r)
    lay["streams"][0]["paragraphs"].reverse()
    o = ev.stream_order(lay, GT)
    assert o["follow"] == len(r) - 1          # every pair of the Gemara is the wrong way round, Rashi's are right


def test_short_lines_margin_streams_and_lines_of_another_text_are_not_placed():
    g, r = _lines(WORDS), _lines(RASHI)
    notes = ["עין משפט נר מצוה סימן תמד סעיף", g[0]]
    lay = _lay(g[:4] + ["אמר רבא"] + [r[2]] + g[4:], r, notes)     # a short line and a Rashi line among the Gemara's
    o = ev.stream_order(lay, GT)
    assert o["placed"] == len(g) + len(r) and o["in_sequence"] == o["placed"]
    f = ev.stream_filing(lay, GT)
    assert f["talmud"] == 1 and f["text"] == len(g) + 1 + len(r) and f["majority"] == len(g) + len(r)
    assert f["margin"] == 1 and f["notes"] == 0
    # the same numbers from matches made once (as evaluate() does)
    ms = ev._line_matches(lay, GT)
    assert ev.stream_filing(lay, GT, ms) == f and ev.stream_order(lay, GT, ms) == o


def test_a_note_filed_with_a_text_and_a_page_not_found_show_in_the_filing():
    g, r = _lines(WORDS), _lines(RASHI)
    f = ev.stream_filing(_lay(g + ["עין משפט נר מצוה סימן תמד סעיף"], r, kinds=("plain",)), GT)
    assert f["talmud"] == 0 and f["notes"] == 1 and f["text"] == f["majority"] == len(g) + len(r)


def test_not_cached_lists_what_a_run_would_download(tmp_path, monkeypatch):
    monkeypatch.setenv("SEFER_OCR_CACHE", str(tmp_path / "sefer-ocr"))
    assert len(ev.not_cached("vilna")) == 30 and len(ev.not_cached("bomberg")) == 18
    d = ev.cache_dir().parent / "vilna-test"
    d.mkdir(parents=True)
    for n in ("hashes.json", "mapping.json", "Berakhot_5a.jpg"):
        (d / n).write_text("{}", encoding="utf-8")
    assert "Berakhot_5a" not in ev.not_cached("vilna") and len(ev.not_cached("vilna")) == 29
    assert ev.not_cached("vilna", 1) == []


def test_a_line_whose_words_come_twice_is_placed_at_the_occurrence_nearest_its_neighbours():
    # the reference repeats a passage (the Gemara quoting its Mishnah); the
    # second copy's line matches the first copy equally well, and is placed
    # there by best_match, but it is read in its place
    words = WORDS[:20] + RASHI[:15] + WORDS[:20]
    gt = {"gemara": ev.norm(" ".join(words)), "rashi": "", "tosafot": ""}
    g = _lines(words)
    o = ev.stream_order(_lay(g, []), gt)
    assert o["placed"] == len(g)
    assert o["follow"] == o["pairs"] == len(g) - 1 and o["in_sequence"] == o["placed"]
    # a line read out of place is still out of place
    moved = g[4:] + g[:4]
    o = ev.stream_order(_lay(moved, []), gt)
    assert o["pairs"] - o["follow"] >= 1


def test_occurrences_and_the_choice_of_places():
    g = ev.norm(" ".join(WORDS[:10] + RASHI[:10] + WORDS[:10]))
    h = ev.norm(" ".join(WORDS[2:7]))
    m = ev.best_match(h, {"x": g})
    occ = ev.occurrences(h, g, m)
    assert occ[0] == m[2] and len(occ) == 2 and occ[1] != occ[0]
    assert ev._nearest_places([(5,), (100, 20), (30,)]) == [5, 20, 30]
    assert ev._longest_rising_choice([(5,), (100, 20), (30,)]) == 3
    assert ev._longest_rising_choice([(5, 6), (7,)]) == 2           # one place a line, never two
    assert ev._longest_rising_choice([(9,), (5, 6)]) == 1
