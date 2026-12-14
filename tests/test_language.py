"""language.py: the book's language from all its text, and each paragraph's."""
import json

from sefer_ocr import extract, language as G

HEBREW = "והנה ידוע כי האדם נברא לעבוד את בוראו בשמחה ובטוב לבב ולא נברא אלא להתענג על השם"
ARAMAIC = "אמר ליה רבא מאי טעמא דהא תנן הכי ואי בעית אימא הכא במאי עסקינן"
YIDDISH = "דער רבי האט געזאגט אז מען דארף לערנען תורה מיט שמחה און מיט א גוט הארץ"
ENGLISH = "The priests entered from the east in the morning"


def test_paragraph_language():
    assert G.paragraph_language(HEBREW) == "Hebrew"
    assert G.paragraph_language(ARAMAIC) == "Aramaic"
    assert G.paragraph_language(YIDDISH) == "Yiddish"
    assert G.paragraph_language(ENGLISH) == "English"
    assert G.paragraph_language("ב ג") == "" and G.paragraph_language("12 . 34") == "" and G.paragraph_language("") == ""
    # one Aramaic phrase quoted in a long Hebrew paragraph does not turn it, nor does a word Hebrew shares
    assert G.paragraph_language(" ".join([HEBREW] * 4) + " מאי טעמא") == "Hebrew"
    assert G.paragraph_language(HEBREW + " ביום ההוא יהיה ההוא") == "Hebrew"
    # a pointed verse has pointed alefs; they are not Yiddish
    assert G.paragraph_language("וַיֹּאמֶר אֱלֹהִים אָמַר אַבְרָהָם אָנֹכִי אַתָּה הָאָרֶץ") == "Hebrew"
    assert G.paragraph_language("אין דער היים װאָס מען האָט געזאָגט") == "Yiddish"


def test_book_script_over_all_lines():
    assert G.book_script([(HEBREW, "")] * 20)["script"] == "hebrew"
    assert G.book_script([(ARAMAIC, "")] * 20)["script"] == "aramaic"
    assert G.book_script([(YIDDISH, "")] * 20)["script"] == "yiddish"
    assert G.book_script([(HEBREW, "DictaRashi")] * 20)["script"] == "rashi"
    assert G.book_script([(ENGLISH, "")] * 20)["script"] == ""
    assert G.book_script([(HEBREW, "")])["script"] == ""         # too little to say


def _layout(paras):
    segs, ps = [], []
    for i, t in enumerate(paras, 1):
        segs.append({"id": f"s{i}", "kind": "text", "bbox": [0, 40 * i, 500, 40 * i + 30], "text": t,
                     "lines": [{"bbox": [0, 40 * i, 500, 40 * i + 30], "text": t, "conf": 90}]})
        ps.append({"id": f"p{i}", "stream": "0:0", "segs": [f"s{i}"]})
    return {"extractor": 3, "segments": segs, "paragraphs": ps, "streams": [{"id": "0:0", "page": 0, "level": 0}]}


def test_tag_layouts_writes_optional_fields_once(tmp_path):
    (tmp_path / "layout").mkdir()
    a, b, c = (tmp_path / "layout" / f"p00{i}.json" for i in (1, 2, 3))
    a.write_text(json.dumps(_layout([HEBREW] * 40 + [ARAMAIC, "ב ג"])), encoding="utf-8")
    b.write_text(json.dumps(_layout([YIDDISH] * 4)), encoding="utf-8")
    c.write_text(json.dumps({"extractor": 2, "segments": []}), encoding="utf-8")
    out = G.tag_layouts(tmp_path, [a, b, c])
    assert out["script"] == "hebrew" and out["pages"] == {"p001": "hebrew", "p002": "yiddish"}
    assert out["differ"] == ["p002"]
    assert out["words"]["Hebrew"] > out["words"]["Yiddish"] > out["words"]["Aramaic"] > 0
    assert json.loads((tmp_path / "language.json").read_text(encoding="utf-8")) == out
    lay = json.loads(a.read_text(encoding="utf-8"))
    assert [p.get("lang") for p in lay["paragraphs"]] == ["Hebrew"] * 40 + ["Aramaic", None]
    assert lay["language"]["script"] == "hebrew"
    assert all(s["text"] in (HEBREW, ARAMAIC, "ב ג") for s in lay["segments"])     # no text touched
    assert json.loads(c.read_text(encoding="utf-8")) == {"extractor": 2, "segments": []}
    # a second run changes nothing and rewrites nothing
    before = a.stat().st_mtime_ns
    assert G.tag_layouts(tmp_path, [a, b, c]) == out and a.stat().st_mtime_ns == before


def test_finish_tags_the_book(tmp_path, capsys):
    (tmp_path / "layout").mkdir()
    lp = tmp_path / "layout" / "p001.json"
    lp.write_text(json.dumps(_layout([HEBREW] * 12)), encoding="utf-8")
    extract.finish(tmp_path, [lp], source="English")
    assert json.loads(lp.read_text(encoding="utf-8"))["paragraphs"][0]["lang"] == "Hebrew"
    assert "language: hebrew" in capsys.readouterr().out
