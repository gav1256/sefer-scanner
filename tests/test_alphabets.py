"""Books in other alphabets (alphabets.py) and their eval (tools/eval_alphabets.py).
The language table, the choice of model, the alphabet and language a text is
in, and the reading of a page in another alphabet, without downloads; one
page read through the engine when tesseract is here."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from sefer_ocr import alphabets, flow

from .conftest import _font, needs_tesseract

TOOLS = Path(__file__).resolve().parents[1] / "tools"
spec = importlib.util.spec_from_file_location("eval_alphabets", TOOLS / "eval_alphabets.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def test_languages_are_found_by_name_other_name_model_and_alphabet():
    assert alphabets.find("French").model == "fra"
    assert alphabets.find(" français ").name == "French"
    assert alphabets.find("rus").name == "Russian"
    assert alphabets.find("Cyrillic").name == "Russian"
    assert alphabets.find("ancient greek").model == "grc"
    assert alphabets.find("Russian (pre-1918)").model == "orus"
    assert alphabets.find("Hebrew") is None and alphabets.find("") is None and alphabets.find(None) is None


def test_hebrew_and_english_books_keep_their_own_readers():
    for name in ("Hebrew", "Aramaic", "Yiddish", "English", "", "Klingon"):
        assert not alphabets.handles(name)
    for name in ("French", "German", "Latin", "Russian", "Greek", "Arabic"):
        assert alphabets.handles(name)


def test_the_alphabet_decides_letters_and_direction():
    assert flow.script_of("Russian") is flow.SCRIPTS["cyrillic"]
    assert flow.script_of("Ukrainian") is flow.SCRIPTS["cyrillic"]
    assert flow.script_of("Ancient Greek") is flow.SCRIPTS["greek"]
    assert flow.script_of("French") is flow.SCRIPTS["latin"]
    assert flow.script_of("Arabic") is flow.SCRIPTS["arabic"]
    assert flow.script_of("Hebrew") is flow.SCRIPTS["rtl_hebrew"]
    assert flow.script_of("English") is flow.SCRIPTS["latin"]
    assert flow.direction_of("Arabic") == "rtl" and flow.direction_of("Russian") == "ltr"


def test_models_are_pinned_and_checked(monkeypatch):
    monkeypatch.delenv("SEFER_OCR_ALPHABET_MODELS", raising=False)
    sp = alphabets._spec("fra")
    assert sp["name"] == "fra" and "tessdata_best/e12c65a9" in sp["url"] and len(sp["sha256"]) == 64
    # German read better with the small model on the eval pages
    sp = alphabets._spec("deu")
    assert sp["name"] == "deu_fast" and "tessdata_fast/87416418" in sp["url"]
    monkeypatch.setenv("SEFER_OCR_ALPHABET_MODELS", "fast")
    assert alphabets._spec("fra")["name"] == "fra_fast"
    monkeypatch.setenv("SEFER_OCR_ALPHABET_MODELS", "best")
    assert alphabets._spec("deu")["name"] == "deu"
    assert "iskra_ocr/02f34dc4" in alphabets._spec("orus")["url"]
    assert alphabets._spec("xyz") is None
    for lang in alphabets.LANGUAGES:
        assert lang.model == "eng" or alphabets._spec(lang.model), lang.name


def test_no_download_when_downloads_are_off(tmp_path, monkeypatch):
    monkeypatch.setenv("SEFER_OCR_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("SEFER_OCR_DOWNLOAD", "off")
    monkeypatch.setattr("sefer_ocr.models.system_tessdata", lambda: None)
    assert alphabets.ensure("fra") is None
    assert alphabets.setup("French", None) is None
    # a model the person put in their own folder is used as it is
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "fra.traineddata").write_bytes(b"x")
    assert alphabets.ensure("fra", mine) == (mine, "fra")


def test_a_cached_model_is_used_under_its_cached_name(tmp_path, monkeypatch):
    monkeypatch.setenv("SEFER_OCR_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("SEFER_OCR_DOWNLOAD", "off")
    monkeypatch.setattr("sefer_ocr.models.system_tessdata", lambda: None)
    monkeypatch.setattr("sefer_ocr.rashi._sha", lambda p: alphabets._spec("deu")["sha256"])
    from sefer_ocr.rashi import cache_dir
    cache_dir().mkdir(parents=True)
    (cache_dir() / "deu_fast.traineddata").write_bytes(b"x")
    d, langs = alphabets.setup("German", None)
    assert langs == "deu_fast" and (Path(d) / "deu_fast.traineddata").exists()


def test_letters_tell_the_alphabet():
    assert alphabets.text_script("Добрый день, как дела") == "Cyrillic"
    assert alphabets.text_script("Καλημέρα σας") == "Greek"
    assert alphabets.text_script("مرحبا بكم في الكتاب") == "Arabic"
    assert alphabets.text_script("שלום עליכם") == "Hebrew"
    assert alphabets.text_script("Bonjour à tous") == "Latin"
    assert alphabets.text_script("1234 --") == ""


@pytest.mark.parametrize("text,script,want", [
    ("le chat est dans la maison et il ne sort pas de la cour", "Latin", "French"),
    ("der Hund ist nicht in dem Haus und die Katze auch nicht", "Latin", "German"),
    ("el perro está en la casa y los gatos que viven con él", "Latin", "Spanish"),
    ("il cane non è nella casa e la gatta che dorme per la strada", "Latin", "Italian"),
    ("et in principio erat verbum quod non est sed ut esse", "Latin", "Latin"),
    ("the dog was in the garden and it is there with his friend", "Latin", "English"),
    ("кошка и собака что живут как друзья это было", "Cyrillic", "Russian"),
    ("кішка та собака що живуть як друзі це було їх", "Cyrillic", "Ukrainian"),
    ("кошка и собака живутъ въ домѣ, гдѣ всѣ люди добрые и мирные", "Cyrillic", "Russian (pre-1918)"),
    ("ὁ δὲ ἄνθρωπος ἦλθεν εἰς τὴν πόλιν", "Greek", "Ancient Greek"),
    ("ο άνθρωπος ήρθε στην πόλη σήμερα", "Greek", "Greek"),
    ("ذهب الرجل إلى المدينة", "Arabic", "Arabic"),
])
def test_language_of_a_text(text, script, want):
    assert alphabets.language_of(text, script) == want


def test_osd_output_is_remembered():
    img = Path("/nowhere/p1.png")
    alphabets.remember_osd(img, "Orientation confidence: 9.1\nScript: Cyrillic\nScript confidence: 14.08\n")
    assert alphabets.osd_script(img) == ("Cyrillic", 14.08)


def test_page_script_trusts_a_sure_osd_and_checks_an_unsure_one(monkeypatch):
    monkeypatch.setattr(alphabets, "_detect_models", lambda tessdata: (None, "eng"))
    monkeypatch.setattr(alphabets, "osd_script", lambda img: ("Arabic", 40.0))
    assert alphabets.page_script(Path("x.png")) == ("Arabic", 40.0)
    # OSD names a script not read here (a French page taken for Thai): the letters decide
    monkeypatch.setattr(alphabets, "osd_script", lambda img: ("Thai", 5.9))
    monkeypatch.setattr(alphabets, "_read_middle", lambda img, lang, d: "Добрый день, как дела у вас")
    assert alphabets.page_script(Path("x.png"))[0] == "Cyrillic"
    monkeypatch.setattr(alphabets, "osd_script", lambda img: ("Fraktur", 7.0))
    assert alphabets.page_script(Path("x.png")) == ("Latin", 7.0)


def test_a_page_in_another_alphabet_is_read_with_that_alphabets_model(monkeypatch):
    monkeypatch.setattr(alphabets, "_detect_models", lambda tessdata: (None, "eng"))
    monkeypatch.setattr(alphabets, "setup", lambda name, tessdata: ("/models", alphabets.find(name).model))
    monkeypatch.setattr(alphabets, "osd_script", lambda img: ("Cyrillic", 20.0))
    monkeypatch.setattr(alphabets, "_read_middle", lambda img, lang, d: "Добрый день, как дела у вас")
    assert alphabets.page_reading(Path("x.png"), "French", None) == ("Russian", "rus", "/models")
    # the book's own alphabet, an unsure OSD, or letters that do not agree: read as the book
    assert alphabets.page_reading(Path("x.png"), "Russian", None) is None
    monkeypatch.setattr(alphabets, "osd_script", lambda img: ("Cyrillic", 6.0))
    assert alphabets.page_reading(Path("x.png"), "French", None) is None
    monkeypatch.setattr(alphabets, "osd_script", lambda img: ("Cyrillic", 20.0))
    monkeypatch.setattr(alphabets, "_read_middle", lambda img, lang, d: "Bonjour, comment allez-vous")
    assert alphabets.page_reading(Path("x.png"), "French", None) is None


# ---------------------------------------------------------------- the eval tool

ALTO = """<?xml version="1.0" encoding="UTF-8"?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#"><Layout><Page WIDTH="100" HEIGHT="100"><PrintSpace>
<TextBlock><TextLine HPOS="10" VPOS="10" WIDTH="80" HEIGHT="10"><String CONTENT="une ligne qui se ter¬"/></TextLine>
<TextLine HPOS="10" VPOS="25" WIDTH="80" HEIGHT="10"><String CONTENT="mine ici"/></TextLine></TextBlock>
</PrintSpace></Page></Layout></alto>"""


def test_eval_reads_alto_lines(tmp_path):
    p = tmp_path / "a.xml"
    p.write_text(ALTO, encoding="utf-8")
    assert ev.alto_lines(p) == [{"bbox": [10, 10, 80, 10], "text": "une ligne qui se ter¬"},
                                {"bbox": [10, 25, 80, 10], "text": "mine ici"}]


def test_eval_scores_groups_of_lines_whatever_their_order():
    gt = [{"bbox": [10, 10, 80, 10], "text": "une ligne qui se ter¬"}, {"bbox": [10, 25, 80, 10], "text": "mine ici"}]
    pieces = [{"bbox": [10, 25, 90, 35], "text": "mine ici"}, {"bbox": [10, 10, 90, 20], "text": "une ligne qui se ter-"}]
    r = ev.score_boxes(gt, pieces, rtl=False)
    assert r["err"] == 0 and r["n"] == len("une ligne qui se ter-") + len("mine ici")
    # a line nothing was read on counts in full
    r = ev.score_boxes(gt, pieces[1:], rtl=False)
    assert r["err"] == len("mine ici")
    # lines one group covers are joined, a hyphen at a line's end joining the word
    r = ev.score_boxes(gt, [{"bbox": [5, 5, 95, 40], "text": "une ligne qui se termine ici"}], rtl=False)
    assert r["err"] == 0 and r["n"] == len("une ligne qui se termine ici")
    # accents count in the CER, not in the letters CER
    r = ev.score_text("élève", ["eleve"])
    assert r["err"] == 2 and r["lerr"] == 0


def test_eval_manifest_names_only_places_and_checksums():
    m = json.loads((TOOLS / "alphabets_manifest.json").read_text(encoding="utf-8"))
    langs = {s["language"] for s in m["sets"]}
    assert {"French", "German", "Spanish", "Italian", "Latin", "Ancient Greek", "Arabic",
            "Russian (pre-1918)"} <= langs
    for s in m["sets"]:
        assert len(s["commit"]) == 40
        assert alphabets.find(s["language"]) is not None
        shas = [s.get("image_sha256"), s.get("gt_sha256"), s.get("zip_sha256")] + \
               [ln[k] for g in s.get("pages", []) for ln in g["lines"] for k in ("image_sha256", "gt_sha256")]
        assert all(len(x) == 64 for x in shas if x)


# ---------------------------------------------------------------- through the engine

def _page(path: Path, lines: list[str]):
    im = Image.new("RGB", (1240, 1000), "white")
    d = ImageDraw.Draw(im)
    f = _font(34)
    y = 150
    for ln in lines:
        d.text((150, y), ln, font=f, fill="black")
        y += 56
    im.save(path)


FRENCH = ["Le château était au bord de la rivière,", "et les élèves y allaient chaque été pour",
          "écouter les histoires de la vieille dame", "qui gardait les clés de la grande tour."] * 2


@needs_tesseract
def test_auto_finds_the_language_of_a_book(tmp_path, monkeypatch):
    """--source auto on a page of English: its alphabet by tesseract's OSD,
    its language by its words, kept in WORK/alphabet.json."""
    from sefer_ocr.extract import read_book
    monkeypatch.setenv("SEFER_OCR_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("SEFER_OCR_DOWNLOAD", "off")
    from .conftest import make_page
    make_page(tmp_path / "p1.png", 1)
    read_book([tmp_path / "p1.png"], tmp_path / "w", source="auto", target="Hebrew", workers=1,
              hebrew_model="stock", rashi_mode="off", adapt="off", known_text="off", single_pages=True)
    found = json.loads((tmp_path / "w" / "alphabet.json").read_text(encoding="utf-8"))
    assert found["language"] == "English" and found["script"] == "Latin"


@needs_tesseract
def test_a_french_book_is_read_with_the_french_model(tmp_path):
    """Only where the French model is to hand (tests never download it)."""
    if not alphabets.ensure("fra"):
        pytest.skip("no French model here (tests do not download)")
    from sefer_ocr.extract import read_book
    _page(tmp_path / "p1.png", FRENCH)
    out = read_book([tmp_path / "p1.png"], tmp_path / "w", source="French", target="English", workers=1,
                    hebrew_model="stock", rashi_mode="off", adapt="off", known_text="off", single_pages=True)
    lay = json.loads(out[0].read_text(encoding="utf-8"))
    text = " ".join(ln["text"] for sg in lay["segments"] for ln in sg["lines"])
    assert lay["alphabet"]["language"] == "French"
    assert "château" in text and "élèves" in text and "clés" in text
    shutil.rmtree(tmp_path / "w")


LATIN = ["Gallia est omnis divisa in partes tres, quarum unam incolunt",
         "Belgae, aliam Aquitani, tertiam qui ipsorum lingua Celtae,"]
HEBREW = ["בראשית ברא אלהים את השמים ואת הארץ והארץ היתה",
          "תהו ובהו וחשך על פני תהום ורוח אלהים מרחפת על"]


def _mixed_page(path: Path):
    """Latin lines and Hebrew lines on one page (Hebrew drawn right to left)."""
    from PIL import ImageFont, features
    bidi = features.check("raqm")         # lays Hebrew out right to left itself
    im = Image.new("RGB", (1400, 1000), "white")
    d = ImageDraw.Draw(im)
    lat = _font(34)
    heb = ImageFont.truetype("/usr/share/fonts/truetype/freefont/FreeSerif.ttf", 38)
    y = 120
    for _ in range(2):
        for ln in LATIN:
            d.text((100, y), ln, font=lat, fill="black")
            y += 60
        y += 30
        for ln in HEBREW:
            vis = ln if bidi else ln[::-1]
            w = d.textlength(vis, font=heb)
            d.text((1300 - w, y), vis, font=heb, fill="black")
            y += 60
        y += 30
    im.save(path)


@needs_tesseract
def test_a_latin_book_that_prints_hebrew_reads_both(tmp_path, monkeypatch):
    """A Latin book with Hebrew passages: the Hebrew is found on the sample
    pages and read with the Hebrew model too, not as Latin junk."""
    if not alphabets.ensure("lat") or not Path("/usr/share/fonts/truetype/freefont/FreeSerif.ttf").exists():
        pytest.skip("no Latin model or Hebrew font here")
    from sefer_ocr.extract import read_book
    # the cache the Latin model was found in above (a fresh one would not have it)
    monkeypatch.setenv("SEFER_OCR_DOWNLOAD", "off")
    _mixed_page(tmp_path / "p1.png")
    out = read_book([tmp_path / "p1.png"], tmp_path / "w", source="Latin", target="English", workers=1,
                    hebrew_model="stock", rashi_mode="off", adapt="off", known_text="off", single_pages=True)
    found = json.loads((tmp_path / "w" / "hebrew_too.json").read_text(encoding="utf-8"))
    assert found["hebrew"] is True
    lay = json.loads(out[0].read_text(encoding="utf-8"))
    assert lay["alphabet"]["model"].endswith("+heb")
    text = " ".join(ln["text"] for sg in lay["segments"] for ln in sg["lines"])
    assert "בראשית" in text and "הארץ" in text and "תהום" in text   # the Hebrew in Hebrew letters
    assert "Gallia" in text and "divisa" in text           # the Latin as before
    assert all(sg["kind"] != "keep" for sg in lay["segments"])   # both are translated


def test_hebrew_too_needs_real_hebrew_on_a_page(monkeypatch, tmp_path):
    reads = {"a.png": "Gallia est omnis divisa " * 20 + "ש", "b.png": "Gallia est " * 20}
    monkeypatch.setattr(alphabets, "_read_middle", lambda img, lang, d: reads[img.name])
    assert alphabets.hebrew_too([Path("a.png"), Path("b.png")], "lat", "heb", None)["hebrew"] is False
    reads["b.png"] += " בראשית ברא אלהים את השמים ואת הארץ"
    assert alphabets.hebrew_too([Path("a.png"), Path("b.png")], "lat", "heb", None)["hebrew"] is True
