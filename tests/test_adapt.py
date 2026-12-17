from collections import Counter

from sefer_ocr import adapt


LEX = {"משום": 500, "דאמר": 400, "נמי": 900, "כמי": 3, "ישראל": 800, "של": 2000, "סל": 4, "הוא": 900}


def test_learn_pairs_finds_a_typeface_confusion():
    # ס read for ש over and over: מסום, יסראל ... (and nothing else wrong)
    words = Counter({"מסום": 30, "יסראל": 20, "הוא": 200, "דאמר": 100, "של": 50})
    pairs = adapt.learn_pairs(words, LEX)
    assert [b for b, _ in pairs.get("ס", [])] == ["ש"]
    assert "ר" not in pairs


def test_no_pairs_from_a_clean_reading():
    words = Counter({"משום": 30, "ישראל": 20, "הוא": 200, "דאמר": 100})
    assert adapt.learn_pairs(words, LEX) == {}


def test_fix_word():
    pairs = {"ס": [("ש", 0.02)], "כ": [("נ", 0.01)]}
    assert adapt.fix_word("מסום", pairs, LEX) == "משום"        # not in the list
    assert adapt.fix_word("כמי", pairs, LEX) == "נמי"          # in it, but far rarer
    assert adapt.fix_word("דאמר", pairs, LEX) == "דאמר"        # nothing to do
    assert adapt.fix_word("סל", pairs, LEX) == "של"
    assert adapt.fix_word("קקק", pairs, LEX) == "קקק"          # no fix makes a word


def test_final_letter_on_swap():
    assert adapt._swap("שלו", 2, "מ") == "שלם"


def test_fix_square_undoes_look_alike_letters_in_unknown_words(tmp_path, monkeypatch):
    """ט read for מ through a book's square type: unknown words are fixed,
    known words, pointed words and Rashi-pass lines are left alone."""
    import json
    lex = {"ואומר": 300, "המנהג": 200, "שמו": 400, "מן": 900, "טוב": 500, "שים": 50, "שום": 5000}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    lines = [{"text": "ואוטר המנהג טן שים", "bbox": [0, 0, 10, 10]},
             {"text": "והטנהג שטו טן טוב", "bbox": [0, 0, 10, 10]},
             {"text": "שטו טן ואוטר", "bbox": [0, 0, 10, 10]},
             {"text": "טָן", "bbox": [0, 0, 10, 10]},
             {"text": "טן שטו", "bbox": [0, 0, 10, 10], "ocr": "DictaRashi"}]
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "segments": [{"lines": lines, "text": ""}]}, ensure_ascii=False))
    assert adapt.fix_square([lp]) == 3
    out = json.loads(lp.read_text(encoding="utf-8"))["segments"][0]["lines"]
    assert out[0]["text"] == "ואומר המנהג מן שים"
    assert out[2]["text"] == "שמו מן ואומר"
    assert out[3]["text"] == "טָן"
    assert out[4]["text"] == "טן שטו"


def test_fix_square_ignores_pairs_that_are_not_look_alikes(tmp_path, monkeypatch):
    import json
    lex = {"שמו": 400, "מן": 900, "ואומר": 300}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    lines = [{"text": "שעו ען ואועד", "bbox": [0, 0, 10, 10]}] * 3
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "segments": [{"lines": lines, "text": ""}]}, ensure_ascii=False))
    assert adapt.fix_square([lp]) == 0


def test_fix_square_leaves_abbreviations_and_two_way_pairs(tmp_path, monkeypatch):
    """Pairs learned both ways (ר->ד and ד->ר) are dropped, and words with
    an abbreviation mark are never changed (הרבש"ע stayed הדבש"ע-safe)."""
    import json
    lex = {"דבר": 400, "אמר": 500, "מן": 900, "ואומר": 300}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    lines = [{"text": "רבר אמד טן ואוטר הרבש\"ע", "bbox": [0, 0, 10, 10]}] * 4
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "segments": [{"lines": lines, "text": ""}]}, ensure_ascii=False),
                  encoding="utf-8")
    adapt.fix_square([lp])
    out = json.loads(lp.read_text(encoding="utf-8"))["segments"][0]["lines"][0]["text"].split()
    assert out == ["רבר", "אמד", "מן", "ואומר", "הרבש\"ע"]


def test_fix_square_learns_dictarashi_lines_on_their_own(tmp_path, monkeypatch):
    """Bold square type read by DictaRashi fills the gap of its ה (חבשר):
    those lines get their own pairs; a page re-read by a tuned reader is left
    alone, and the square reader's lines learn nothing from them."""
    import json
    lex = {"הבשר": 400, "הדבר": 500, "שלמה": 300, "הוא": 900, "וחלב": 50}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    dr = [{"text": "חבשר חדבר שלמח חוא", "bbox": [0, 0, 10, 10], "ocr": "DictaRashi"}] * 3
    sq = [{"text": "חבשר", "bbox": [0, 0, 10, 10]}]
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "segments": [{"lines": dr + sq, "text": ""}]}, ensure_ascii=False),
                  encoding="utf-8")
    tuned = tmp_path / "q.json"
    tuned.write_text(json.dumps({"extractor": 3, "adapted": True, "segments": [{"lines": dr[:1], "text": ""}]},
                                ensure_ascii=False), encoding="utf-8")
    assert adapt.fix_square([lp, tuned]) == 3
    out = json.loads(lp.read_text(encoding="utf-8"))["segments"][0]["lines"]
    assert out[0]["text"] == "הבשר הדבר שלמה הוא"
    assert out[3]["text"] == "חבשר"
    assert json.loads(tuned.read_text(encoding="utf-8"))["segments"][0]["lines"][0]["text"] == "חבשר חדבר שלמח חוא"


def test_fix_split_chet_reads_two_zayins_as_chet(tmp_path, monkeypatch):
    import json
    from sefer_ocr import adapt, lexicon
    lex = {w: 1000 for w in ("חכמה", "חילא", "רוחא", "רוח", "משח", "מוחין", "פתח", "ברחמי", "דא", "תא")}
    monkeypatch.setattr(lexicon, "load", lambda: lex)
    lines = ["זזכמה דא זזילא", "רוזזא תא רוזז", "משזז מוֹזוִין פתזו", "ברוזמי דא"]
    lay = {"extractor": 3, "segments": [{"text": "", "lines": [{"text": t} for t in lines]}]}
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
    assert adapt.fix_split_chet([lp]) == 4
    got = [ln["text"] for ln in json.loads(lp.read_text(encoding="utf-8"))["segments"][0]["lines"]]
    assert got == ["חכמה דא חילא", "רוחא תא רוח", "משח מוֹחִין פתח", "ברחמי דא"]
    # a book without the two-zayin face (Yiddish אזוי, a name) is left alone
    lay["segments"][0]["lines"] = [{"text": t} for t in ("אזוי פוז", "זומ מוז")]
    lp.write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
    assert adapt.fix_split_chet([lp]) == 0


def test_fix_square_rare_listed_word_is_a_misread(tmp_path, monkeypatch):
    """A word the list holds only once or twice (its own typo: נאמד) is
    swapped for one far more common (נאמר); ו/י swaps of a listed word are
    spelling, not misreads, and are left (איתו)."""
    import json
    lex = {"אמר": 500, "דבר": 400, "ואמר": 300, "נאמר": 6657, "נאמד": 2, "איתו": 3, "אותו": 15000,
           "נכד": 4, "נכר": 300}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    lines = [{"text": "אמד דבד ואמד נאמד איתו נכד", "bbox": [0, 0, 10, 10]}] * 4
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "segments": [{"lines": lines, "text": ""}]}, ensure_ascii=False),
                  encoding="utf-8")
    adapt.fix_square([lp])
    out = json.loads(lp.read_text(encoding="utf-8"))["segments"][0]["lines"][0]["text"].split()
    # נכד (grandson) stays: נכר is not SQUARE_RARE_RATIO times more common
    assert out == ["אמר", "דבר", "ואמר", "נאמר", "איתו", "נכד"]


def test_display_word_uses_the_book_and_the_list():
    lex = {"ברכות": 900, "מבואר": 400, "המוכן": 47, "השמחה": 161, "השחתה": 85}
    book = {"שמחה": 300, "השמחה": 80}
    assert adapt.display_word("כרכות", lex, book) == "ברכות"      # כ for ב
    assert adapt.display_word("מכואר", lex, book) == "מבואר"
    assert adapt.display_word("שמהה", lex, book) == "שמחה"        # ה for ח: the book's own word
    assert adapt.display_word("השמתה", lex, book) == "השמחה"      # the book decides between two
    assert adapt.display_word("השמתה", lex, {}) == "השמתה"        # without it, no clear winner
    assert adapt.display_word("המוכן", lex, book) == "המוכן"      # a listed word stays
    assert adapt.display_word("לבס", lex, book) == "לבס"          # too short to judge
    assert adapt.display_word("קקקק", lex, book) == "קקקק"


def test_strip_flourish():
    assert adapt._strip_flourish("ה התוכן אש") == "התוכן"
    assert adapt._strip_flourish("6 ההכנה לשמחת הנישואין 4") == "ההכנה לשמחת הנישואין"
    assert adapt._strip_flourish("פרק א") == "פרק א"
    assert adapt._strip_flourish("א. עניני שמחה") == "א. עניני שמחה"
    assert adapt._strip_flourish('ב שער ה"ב') == 'ב שער ה"ב'


def test_fix_display_only_in_display_lines(tmp_path, monkeypatch):
    """Headings, titles, contents entries and tall lines are fixed; body
    text, abbreviations and text someone typed are not."""
    import json
    lex = {"ברכות": 900, "הבדלה": 300, "שמחה": 50}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    body = [{"text": "שמחה שמחה גדולה", "conf": 95, "body": 20, "bbox": [0, 0, 1, 1]}] * 3
    segs = [{"id": "s1", "role": "", "lines": body + [{"text": "כרכות", "conf": 60, "body": 20}], "text": ""},
            {"id": "s2", "role": "heading", "lines": [{"text": "ה כרכות הכדלה אש", "conf": 50, "body": 30}],
             "text": ""},
            {"id": "s3", "role": "", "lines": [{"text": "שמהה רבה", "conf": 50, "body": 34}], "text": ""},
            {"id": "s4", "role": "title", "lines": [{"text": 'כרכות הרכש"ע', "conf": 50, "body": 30}], "text": ""},
            {"id": "s5", "role": "heading", "fixed_by": "typed", "lines": [{"text": "כרכות", "body": 30}],
             "text": "כרכות"}]
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "body_size": 20, "segments": segs}, ensure_ascii=False))
    adapt.fix_display([lp])
    out = {s["id"]: s for s in json.loads(lp.read_text(encoding="utf-8"))["segments"]}
    assert out["s1"]["lines"][-1]["text"] == "כרכות"          # body type: left to the other fixers
    assert out["s2"]["text"] == "ברכות הבדלה"
    assert out["s3"]["text"] == "שמחה רבה"                   # a tall line is display type
    assert out["s4"]["text"] == 'ברכות הרכש"ע'               # the abbreviation is left alone
    assert out["s5"]["text"] == "כרכות"


def test_yiddish_lines_are_not_repaired_with_hebrew_pairs(tmp_path, monkeypatch):
    """ניט and גוט are Yiddish, not misread נים and גום."""
    import json
    lex = {"נים": 50, "גום": 50, "מים": 900, "טוב": 500}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    lines = [{"text": "ער האט ניט געזאגט פון גוט מיט ניט", "bbox": [0, 0, 10, 10]}] * 4
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "segments": [{"lines": lines, "text": ""}]}, ensure_ascii=False),
                  encoding="utf-8")
    assert adapt.fix_square([lp]) == 0
    assert adapt.yiddish_line("דער רבי האט געזאגט") and not adapt.yiddish_line("ויאמר משה אל העם")


def test_book_passes_leave_a_box_the_person_fixed(tmp_path, monkeypatch):
    """fix_square and fix_split_chet rebuild a box's text from its lines; a
    box with fixed_by (rescan.set_text) holds text a person typed, and its
    lines are still as OCR read them: it is left alone."""
    import json
    lex = {"ואומר": 300, "המנהג": 200, "שמו": 400, "מן": 900, "טוב": 500, **{w: 1000 for w in ("חכמה", "חילא", "רוחא", "רוח", "משח", "מוחין", "פתח", "ברחמי", "דא", "תא")}}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    lines = [{"text": t, "bbox": [0, 0, 10, 10]} for t in ("ואוטר המנהג טן", "והטנהג שטו טן טוב", "שטו טן ואוטר")]
    typed = {"lines": [{"text": "שטו טן זזכמה", "bbox": [0, 0, 10, 10]}], "text": "שמו מן חכמתא",
             "ocr_text": "שטו טן זזכמה", "fixed_by": "typed"}
    chet = {"lines": [{"text": t} for t in ("זזכמה דא זזילא", "רוזזא תא רוזז", "משזז מוֹזוִין פתזו", "ברוזמי דא")],
            "text": ""}
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "segments": [{"lines": lines, "text": ""}, typed, chet]},
                             ensure_ascii=False), encoding="utf-8")
    assert adapt.fix_square([lp]) == 3 and adapt.fix_split_chet([lp]) == 4
    got = json.loads(lp.read_text(encoding="utf-8"))["segments"][1]
    assert got == typed


def test_strong_pairs_need_a_face_that_is_misread_all_through():
    lex = {"שנה": 5000, "סנה": 60, "שלו": 4000, "לו": 60000, "לז": 1500, "ומה": 8000, "זמה": 200,
           "הוא": 9000, "של": 20000, "סם": 40, "שם": 9000}
    clean = Counter({"שנה": 40, "שלו": 20, "לו": 60, "ומה": 10, "הוא": 80, "של": 90, "שם": 20})
    assert adapt.strong_pairs(clean, lex) == {}
    poor = Counter({"סנה": 30, "סלו": 15, "לז": 40, "זמה": 10, "הוא": 80, "סל": 70, "סם": 20})
    pairs = adapt.strong_pairs(poor, lex)
    assert [b for b, _ in pairs["ס"]] == ["ש"] and [b for b, _ in pairs["ז"]] == ["ו"]


def test_strong_word_swaps_known_words_only_for_far_commoner_ones():
    lex = {"שנה": 5000, "סנה": 60, "לו": 60000, "לז": 1500, "מזל": 300, "מיל": 20, "סוס": 400, "שוש": 90}
    pairs = {"ס": [("ש", 0.3)], "ז": [("ו", 0.12)]}
    assert adapt.strong_word("סנה", pairs, lex) == "שנה"
    assert adapt.strong_word("לז", pairs, lex) == "לו"
    assert adapt.strong_word("מזל", pairs, lex) == "מזל"       # no likelier word
    assert adapt.strong_word("סוס", pairs, lex) == "סוס"       # שוש too rare to win
    assert adapt.strong_word("סלז", pairs, {**lex, "שלו": 4000}) == "שלו"   # two swaps for an unknown word


def test_fix_strong_leaves_a_book_read_well(tmp_path, monkeypatch):
    import json
    lex = {"שנה": 5000, "סנה": 60, "לו": 60000, "הוא": 9000}
    monkeypatch.setattr(adapt.lexicon, "load", lambda: lex)
    lines = [{"text": "שנה לו הוא סנה", "bbox": [0, 0, 10, 10]}] * 5
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps({"extractor": 3, "segments": [{"lines": lines, "text": ""}]}, ensure_ascii=False),
                  encoding="utf-8")
    assert adapt.fix_strong([lp]) == 0
