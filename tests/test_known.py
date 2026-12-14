import json

import pytest

from sefer_ocr import known

pytestmark = pytest.mark.skipif(not known.DATA.exists(), reason="no known-texts data")


def test_misread_verse_line_is_corrected_with_its_points():
    got = known.match_line("וכי תאמרו מֵה־גאכֵל בַּשָּׁנָה")
    assert got and got[0] == "וְכִי תֹאמְרוּ מַה־נֹּאכַל בַּשָּׁנָה" and got[1] == "Leviticus 25:20"


def test_gods_name_and_verse_numbers_stay_as_printed():
    got = known.match_line("וַיְדַבֵּר יְיָ אֶל מֹשֶׁה בְּהַר סִינַי לֵאמֹר.")
    assert got and got[0].split()[1] == "יְיָ" and got[0].endswith(".")
    got = known.match_line("תְבוּאֹת הוא מכר לָךְ: יז וְלֵאתוֹנוּ")
    assert got and " יז " in got[0]


def test_a_quote_in_other_words_is_left_alone():
    # the Gemara quotes a verse and goes on in its own words
    assert known.match_line("צדיק מצרה נחלץ זה רבא:") is None
    # a chronicle tells the verse with its own names
    assert known.match_line("ויברך ה' את בית פוטיפר בגלל יוסף") is None
    # too short to place
    assert known.match_line("ויאמר משה") is None


def test_plain_quotes_keep_their_own_spelling(tmp_path):
    lines = [{"text": "תאכלו כל נבילה לגר אשר בשעריך"}, {"text": "ועוד אמר רבי יוחנן משום רבי שמעון"}]
    lay = {"extractor": 3, "segments": [{"text": "", "lines": lines}]}
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
    known.fix_layouts([lp])
    got = [ln["text"] for ln in json.loads(lp.read_text(encoding="utf-8"))["segments"][0]["lines"]]
    assert got[0] == "תאכלו כל נבילה לגר אשר בשעריך"


def test_a_pointed_page_line_between_found_lines_is_placed_by_them(tmp_path):
    lines = [{"text": "וְכִי תֹאמְרוּ מַה־נֹּאכַל בַּשָּׁנָה"},
             {"text": "הַשְׁנִיעֶת הֵן לֹא ְזְרָע וְלָא נֶאֱסֹף אֶת־תְּבוּאָתֵנוּ"},
             {"text": "כא תִוְיָתִיאֶת־בֹרְנָתִי לָכֶם בַשנָה"}]
    lay = {"extractor": 3, "segments": [{"text": "", "lines": lines}]}
    lp = tmp_path / "p.json"
    lp.write_text(json.dumps(lay, ensure_ascii=False), encoding="utf-8")
    assert known.fix_layouts([lp]) >= 2
    out = json.loads(lp.read_text(encoding="utf-8"))["segments"][0]["lines"]
    assert out[1]["text"].startswith("הַשְּׁבִיעִת הֵן לֹא נִזְרָע")
    assert out[2]["known"] == "Leviticus 25:21"
