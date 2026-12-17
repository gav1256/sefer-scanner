"""Books in more than one language (mixed.py): which models are read
together, which lines and pages are read as another language, without
downloads."""
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from sefer_ocr import alphabets, mixed, models

from .conftest import _font, make_page, needs_tesseract


@pytest.fixture
def no_models(monkeypatch):
    """Every model "found" in a folder of its own, nothing downloaded."""
    monkeypatch.setattr(models, "hebrew_setup",
                        lambda choice, tessdata: (f"/m/{choice}", {"rivok": "heb_rivok", "yiddish": "yid"}
                                                  .get(choice, "heb")))
    monkeypatch.setattr(alphabets, "setup", lambda name, tessdata: (f"/m/{name}", alphabets.find(name).model))
    monkeypatch.setattr(models, "combined", lambda dirs: Path("/m/all"))
    monkeypatch.setattr(models, "system_tessdata", lambda: None)


def test_other_languages_are_cleaned_up():
    assert mixed.normalize("Hebrew", ["Yiddish", "", "hebrew", "yiddish", "English", "French"]) == \
        ["Yiddish", "English"]
    assert mixed.normalize("Hebrew", " Yiddish , English ") == ["Yiddish", "English"]
    assert mixed.normalize("Hebrew", None) == []
    for name in ("Hebrew", "Aramaic", "Yiddish", "Biblical Hebrew", "Rashi script", "Aramaic and Hebrew"):
        assert mixed.hebrew_letters(name)
    for name in ("English", "French", "Russian", "Arabic", ""):
        assert not mixed.hebrew_letters(name)


def test_nothing_changes_for_a_book_in_one_language(no_models):
    p = mixed.plan("Hebrew", [], "eng+heb", "heb_rivok", "/t")
    assert (p["langs"], p["heb"], p["tessdata"], p["keep"], p["pages"]) == ("eng+heb", "heb_rivok", "/t", "", [])


def test_yiddish_in_a_hebrew_book_is_read_with_both_models(no_models):
    p = mixed.plan("Hebrew", ["Yiddish"], "eng+heb", "heb_rivok", "/t")
    assert p["heb"] == "heb_rivok+yid" and p["langs"] == "eng+heb" and p["tessdata"] == "/m/all"
    assert p["pages"] == []            # same letters: no page is read as another language
    # and Hebrew in a Yiddish book
    p = mixed.plan("Yiddish", ["Hebrew"], "eng+heb", "yid", "/t")
    assert p["heb"] == "yid+heb_rivok"
    # Aramaic is read with the Hebrew model the book already has
    p = mixed.plan("Hebrew", ["Aramaic"], "eng+heb", "heb_rivok", "/t")
    assert p["heb"] == "heb_rivok"


def test_hebrew_in_an_english_or_french_book(no_models):
    p = mixed.plan("English", ["Hebrew"], "eng+heb", "heb_rivok", "/t")
    assert p["langs"] == "eng+heb_rivok"          # the better Hebrew model in place of tesseract's own
    assert p["pages"] == [{"script": "Hebrew", "language": "Hebrew", "langs": "eng+heb", "heb": "heb_rivok"}]
    p = mixed.plan("French", ["Hebrew", "English"], "fra", "heb_rivok", "/t")
    assert p["langs"] == "fra+heb_rivok+eng"


def test_latin_letters_in_a_hebrew_book(no_models):
    p = mixed.plan("Hebrew", ["French", "English"], "eng+heb", "heb_rivok", "/t")
    assert p["keep"] == "fra+eng" and p["heb"] == "heb_rivok" and p["langs"] == "eng+heb"
    assert [x["language"] for x in p["pages"]] == ["French", "English"]
    # Russian: only whole pages (a Hebrew line read again is read in Latin letters)
    p = mixed.plan("Hebrew", ["Russian"], "eng+heb", "heb_rivok", "/t")
    assert p["keep"] == "" and p["pages"] == [{"script": "Cyrillic", "language": "Russian", "langs": "rus"}]


def test_a_model_that_cannot_be_had_is_left_out(no_models, monkeypatch):
    monkeypatch.setattr(alphabets, "setup", lambda name, tessdata: None)
    p = mixed.plan("Hebrew", ["French", "Klingon"], "eng+heb", "heb_rivok", "/t")
    assert p["keep"] == "" and p["pages"] == [] and len(p["notes"]) == 2
    monkeypatch.setattr(models, "hebrew_setup", lambda choice, tessdata: ("/t", "heb"))
    p = mixed.plan("Hebrew", ["Yiddish"], "eng+heb", "heb_rivok", "/t")
    assert p["heb"] == "heb_rivok" and "Yiddish" in p["notes"][0]


def test_a_page_in_another_of_the_books_alphabets(monkeypatch):
    mix = {"pages": [{"script": "Latin", "language": "English", "langs": "eng"}]}
    monkeypatch.setattr(alphabets, "osd_script", lambda img: ("Latin", 20.0))
    monkeypatch.setattr(alphabets, "_read_middle", lambda img, lang, d: "The approbation of the rabbi")
    assert mixed.page_reading(Path("x.png"), "Hebrew", mix, "/t") == ("English", "eng", "/t")
    # the book's own alphabet, an unsure OSD, an alphabet not among the book's: read as the book
    assert mixed.page_reading(Path("x.png"), "English", mix, "/t") is None
    monkeypatch.setattr(alphabets, "osd_script", lambda img: ("Latin", 6.0))
    assert mixed.page_reading(Path("x.png"), "Hebrew", mix, "/t") is None
    monkeypatch.setattr(alphabets, "osd_script", lambda img: ("Cyrillic", 20.0))
    assert mixed.page_reading(Path("x.png"), "Hebrew", mix, "/t") is None
    assert mixed.page_reading(Path("x.png"), "Hebrew", {"pages": []}, "/t") is None


HEB_FONT = Path(__file__).resolve().parents[2] / "Preserved-Translations" / "preserved_translations" / "fonts"
HEBREW = ["והנה כאשר נתבונן בדברי חכמינו זכרונם לברכה", "נראה כי כל הענין הזה תלוי בכוונת הלב",
          "ועל כן אמרו כי רחמנא לבא בעי ולא די במעשה", "אלא צריך שיהיה הלב שלם עם בוראו"] * 3


@needs_tesseract
def test_a_hebrew_page_in_an_english_book_is_read_as_hebrew(tmp_path, monkeypatch):
    """An English book with a page of Hebrew, read right to left as Hebrew
    with the Hebrew print model (heb_rivok, when it can be had)."""
    fonts = sorted(HEB_FONT.glob("*Hebrew*Regular*.ttf")) if HEB_FONT.is_dir() else []
    if not fonts or "heb" not in (models.system_tessdata() and
                                  [p.stem for p in models.system_tessdata().glob("*.traineddata")] or []):
        pytest.skip("no Hebrew font or tesseract heb model here")
    from PIL import ImageFont
    from sefer_ocr.extract import read_book
    monkeypatch.setenv("SEFER_OCR_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("SEFER_OCR_DOWNLOAD", "on")
    if models.hebrew_setup("rivok", None)[1] != "heb_rivok":
        pytest.skip("no heb_rivok model here")
    make_page(tmp_path / "p1.png", 1)
    im = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(str(fonts[0]), 40, layout_engine=ImageFont.Layout.RAQM) \
        if ImageFont.core.HAVE_RAQM else None
    if f is None:
        pytest.skip("no right-to-left text drawing here")
    for i, line in enumerate(HEBREW):
        d.text((1090, 150 + 62 * i), line, font=f, fill="black", anchor="ra", direction="rtl")
    im.save(tmp_path / "p2.png")
    out = read_book([tmp_path / "p1.png", tmp_path / "p2.png"], tmp_path / "w", source="English",
                    target="French", workers=1, hebrew_model="stock", rashi_mode="off", adapt="off",
                    known_text="off", single_pages=True, also=["Hebrew"])
    lays = [json.loads(p.read_text(encoding="utf-8")) for p in out]
    assert "alphabet" not in lays[0]
    assert lays[1]["alphabet"]["language"] == "Hebrew" and lays[1]["direction"] == "rtl"
    text = " ".join(ln["text"] for sg in lays[1]["segments"] for ln in sg["lines"])
    assert "חכמינו" in text and "בוראו" in text


def test_latin_in_a_hebrew_book_going_into_english_is_translated_not_kept():
    lay = {"segments": [{"id": "s1", "kind": "keep", "text": "Gallia est omnis divisa in partes tres, quarum unam"},
                        {"id": "s2", "kind": "keep", "text": "incolunt Belgae, aliam Aquitani, et non sunt"},
                        {"id": "s3", "kind": "keep", "text": "The approbation of the rabbi of the city"},
                        {"id": "s4", "kind": "text", "text": "והנה כאשר נתבונן"}],
           "paragraphs": [{"id": "p1", "segs": ["s1", "s2"]}, {"id": "p2", "segs": ["s3"]},
                          {"id": "p3", "segs": ["s4"]}]}
    assert mixed.translate_kept(lay, {"keep_languages": ["Latin"]}, "English") == 2
    kinds = [(sg["kind"], sg.get("lang")) for sg in lay["segments"]]
    assert kinds == [("text", "Latin"), ("text", "Latin"), ("keep", None), ("text", None)]
    # the paragraph's language for the translator comes from the reading
    from sefer_ocr import language
    language.tag_layout(lay)
    assert lay["paragraphs"][0]["lang"] == "Latin" and lay["language"]["words"]["Latin"] > 0
    # a book going into Latin keeps its Latin; no other languages: nothing changes
    lay2 = {"segments": [{"id": "s1", "kind": "keep", "text": "Gallia est omnis divisa in partes tres"}],
            "paragraphs": [{"id": "p1", "segs": ["s1"]}]}
    assert mixed.translate_kept(lay2, {"keep_languages": ["Latin"]}, "Latin") == 0
    assert mixed.translate_kept(lay2, None, "English") == 0 and lay2["segments"][0]["kind"] == "keep"


@needs_tesseract
def test_a_book_set_to_one_language_reads_it_alone(tmp_path, monkeypatch):
    """also=[] (the person picked the book's language and no other): a book
    in another alphabet is not looked at for Hebrew it may print too."""
    if not alphabets.ensure("fra"):
        pytest.skip("no French model here")
    from sefer_ocr import extract
    monkeypatch.setattr(extract, "_hebrew_too", lambda *a: pytest.fail("looked for Hebrew"))
    make_page(tmp_path / "p1.png", 1)
    extract.read_book([tmp_path / "p1.png"], tmp_path / "w", source="French", target="English", workers=1,
                      hebrew_model="stock", rashi_mode="off", adapt="off", known_text="off", single_pages=True,
                      also=[])
    assert (tmp_path / "w" / "layout" / "p1.json").exists()
