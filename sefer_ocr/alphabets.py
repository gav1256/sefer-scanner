"""Books in other alphabets: Latin-letter languages besides English, Cyrillic,
Greek and Arabic, read with tesseract's own free models.

The engine was made for books in Hebrew letters (and English). A book in
French, Russian, Greek or Arabic was read with `eng+heb`, which has no
accents, no Cyrillic, no Greek and no Arabic letters. Here each language
the book can be in names a tesseract model from Google's tessdata_best set
(Apache-2.0, trained by Google on its own text): the model is downloaded
once from GitHub at a pinned commit, checked against its SHA-256, and kept
in the cache folder with the Hebrew models (models.py). Nothing is sent
anywhere and nothing is paid for.

* find(name): the Language for a book's language as the app or the command
  line names it ("French", "russian", "fra", "Ancient Greek"), or None.
* handles(source): the book is read with one of these models (not English,
  not a language in Hebrew letters: those keep their own readers).
* setup(source, tessdata): (model folder, tesseract languages) for the book.
* page_script(img): the alphabet a page is printed in, by tesseract's own
  script detection (OSD, the `osd` model every tesseract has) and, where
  that is unsure, by the letters a reading of the middle of the page gives.
* detect_book(images): the book's language from a few pages, for
  `--source auto`: the alphabet first, then within it the language by its
  most common words (le/la/et, der/die/und, el/que, il/che, et/est/quod,
  и/что, і/та/що, polytonic accents for Ancient Greek).
* page_reading(img, language): a page of the book printed in another
  alphabet (a Russian title page in a French book) is read with that
  alphabet's model.

Each language takes tessdata_best or tessdata_fast, whichever read
tools/eval_alphabets.py's real pages better (fast: German, Spanish, Ancient
Greek, Arabic; it is a third to a ninth of the size and quicker).
SEFER_OCR_ALPHABET_MODELS=best or fast takes one kind for every language.
SEFER_OCR_DOWNLOAD=off stops downloads; a book whose model cannot be had is
read as before (`eng+heb`), with a note.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from . import fileio

BEST = ("https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/"
        "e12c65a915945e4c28e237a9b52bc4a8f39a0cec/")
FAST = ("https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/"
        "87416418657359cb625c412a48b6e1d6d41c29bd/")

# tesseract model -> (sha256 best, MB, sha256 fast, MB)
_SUMS = {
    "fra": ("907743d98915c91a3906dfbf6e48b97598346698fe53aaa797e1a064ffcac913", 4.0,
            "ced037562e8c80c13122dece28dd477d399af80911a28791a66a63ac1e3445ca", 1.1),
    "deu": ("8407331d6aa0229dc927685c01a7938fc5a641d1a9524f74838cdac599f0d06e", 8.6,
            "19d219bbb6672c869d20a9636c6816a81eb9a71796cb93ebe0cb1530e2cdb22d", 1.5),
    "spa": ("e2c1ffdad8b30f26c45d4017a9183d3a7f9aa69e59918be4f88b126fac99ab2c", 13.6,
            "6f2e04d02774a18f01bed44b1111f2cd7f3ba7ac9dc4373cd3f898a40ea6b464", 2.3),
    "ita": ("8df9c89176fb93f56bf4b2d4ede04c01c1f31d4b7697fbd76cc336df700f3f38", 8.9,
            "b8f89e1e785118dac4d51ae042c029a64edb5c3ee42ef73027a6d412748d8827", 2.7),
    "por": ("711de9dbb8052067bd42f16b9119967f30bada80d57e2ef24f65d09f531adb04", 8.2,
            "c4932b937207a9514b7514d518b931a99938c02a28a5a5a553f8599ed58b7deb", 2.0),
    "lat": ("60054dd32ac03ebd9b4f87d0665bd491a7ffe0d3ee99ceb91aefaf348b65e94f", 9.7,
            "3859d8ba60404f4b79830622625bbc76fb4ee2808eac1ad360ffa77f0a533328", 3.2),
    "rus": ("b617eb6830ffabaaa795dd87ea7fd251adfe9cf0efe05eb9a2e8128b7728d6b6", 15.3,
            "e16e5e036cce1d9ec2b00063cf8b54472625b9e14d893a169e2b0dedeb4df225", 3.9),
    "ukr": ("1277f6e3b6f707063a92d40e7678e7f57154e8414e328e340be9ee9275eea9c8", 10.9,
            "d59e53e2bded32f4445f124b4b00240fcac7e8044c003ab822ccb94f0b3db59b", 3.8),
    "ell": ("288b4ea00bab450cf39893d22f04a2835a8469b673b5b20dcb39b159d1bbc9b8", 8.9,
            "4fba8a0b461038d51f1c20d043d4f2ac38c4e778f1b90830847f7bd8fa3ba726", 1.4),
    "grc": ("dfc9bda286cd9d8755b1832e5731a5425d1cf0803393a5fa6dee078466178cf1", 5.2,
            "57b735557eeb67503803cf9f99786dd0b62417931352601952a0b1a23b6c4759", 2.2),
    "ara": ("ab9d157d8e38ca00e7e39c7d5363a5239e053f5b0dbdb3167dde9d8124335896", 12.6,
            "e3206d3dc87fd50c24a0fb9f01838615911d25168f4e64415244b67d2bb3e729", 1.4),
}

# models that are not Google's: pre-1918 Russian spelling (ѣ, і, ъ at word ends),
# tessdata_best's rus fine-tuned on the Iskra newspaper (1900-1905) by
# AButon-8 and locusclassicus, Apache-2.0
_OTHER = {
    "orus": ("https://raw.githubusercontent.com/AButon-8/iskra_ocr/"
             "02f34dc42af9f78d022848e83e103b182c9af134/orus.traineddata",
             "cac59e7e4b8e29de87a1ab8c831c8abff5bfc4492f137adc3bd31ec9e8bf2a13", 11.8,
             "Russian model for pre-1918 spelling (Iskra, Apache-2.0)"),
}


@dataclass(frozen=True)
class Language:
    name: str            # as the app and --source say it
    model: str           # tesseract model
    script: str          # tesseract's script name: Latin, Cyrillic, Greek, Arabic
    names: tuple = ()    # other ways it is said
    extra: str = ""      # a second model read with it ("eng": English words in the text)
    kind: str = "best"   # tessdata_best or tessdata_fast, whichever read the eval pages better


LANGUAGES: list[Language] = [
    Language("English", "eng", "Latin", ("en",)),
    Language("French", "fra", "Latin", ("fr", "français", "francais")),
    Language("German", "deu", "Latin", ("de", "deutsch"), kind="fast"),
    Language("Spanish", "spa", "Latin", ("es", "español", "espanol", "castilian"), kind="fast"),
    Language("Italian", "ita", "Latin", ("it", "italiano")),
    Language("Portuguese", "por", "Latin", ("pt", "português", "portugues")),
    Language("Latin", "lat", "Latin", ("la", "latina")),
    Language("Russian", "rus", "Cyrillic", ("ru", "русский")),
    Language("Russian (pre-1918)", "orus", "Cyrillic", ("old russian", "pre-reform russian", "russian pre-1918")),
    Language("Ukrainian", "ukr", "Cyrillic", ("uk", "українська")),
    Language("Greek", "ell", "Greek", ("el", "modern greek", "ελληνικά"), extra="eng"),
    Language("Ancient Greek", "grc", "Greek", ("classical greek", "koine", "polytonic greek"), extra="eng",
             kind="fast"),
    Language("Arabic", "ara", "Arabic", ("ar", "العربية"), kind="fast"),
]
# a page found in an alphabet, with no language said: the model it is read with
SCRIPT_LANGUAGE = {"Latin": "English", "Cyrillic": "Russian", "Greek": "Greek", "Arabic": "Arabic"}
# tesseract's OSD script confidence from which its word alone is taken
OSD_SURE = 5.0


def find(name: str | None) -> Language | None:
    """The language a book is said to be in (its name, another name, its
    tesseract model, or an alphabet: "Cyrillic" is Russian)."""
    if not name:
        return None
    key = name.strip().lower()
    for lang in LANGUAGES:
        if key in (lang.name.lower(), lang.model, *lang.names):
            return lang
    for script, lname in SCRIPT_LANGUAGE.items():
        if key == script.lower():
            return find(lname)
    return None


def handles(source: str | None) -> bool:
    """Is the book read with a model of this module (any language here but English)?"""
    lang = find(source)
    return lang is not None and lang.name != "English"


def kind(model: str) -> str:
    """tessdata_best or _fast for a model: SEFER_OCR_ALPHABET_MODELS (best or
    fast) for every model, else the language's own choice."""
    env = os.environ.get("SEFER_OCR_ALPHABET_MODELS", "").lower()
    if env in ("best", "fast"):
        return env
    return next((lang.kind for lang in LANGUAGES if lang.model == model), "best")


def _spec(model: str) -> dict | None:
    """models.ensure's spec for a model (its cached name is the model's, or
    model_fast for the tessdata_fast one)."""
    if model in _OTHER:
        url, sha, mb, about = _OTHER[model]
        return {"name": model, "url": url, "sha256": sha, "about": f"{about}, {mb} MB"}
    if model not in _SUMS:
        return None
    sb, mb, sf, mf = _SUMS[model]
    if kind(model) == "fast":
        return {"name": f"{model}_fast", "url": FAST + f"{model}.traineddata", "sha256": sf,
                "about": f"tesseract model '{model}' (tessdata_fast, {mf} MB, Apache-2.0)"}
    return {"name": model, "url": BEST + f"{model}.traineddata", "sha256": sb,
            "about": f"tesseract model '{model}' (tessdata_best, {mb} MB, Apache-2.0)"}


def _downloads_off() -> bool:
    return os.environ.get("SEFER_OCR_DOWNLOAD", "").lower() in ("off", "0", "no")


def ensure(model: str, tessdata: str | Path | None = None) -> tuple[Path, str] | None:
    """(folder holding the model, the name to give tesseract), or None when it
    cannot be had. The pinned model (downloaded once into the cache) comes
    first, as its quality was measured; a model of that name in `tessdata` or
    tesseract's own folder (a language pack the person installed) is used
    when it cannot be downloaded."""
    from . import models
    spec = _spec(model)
    if spec is not None:
        from .rashi import cache_dir, _sha
        f = cache_dir() / f"{spec['name']}.traineddata"
        if f.exists() and _sha(f) == spec["sha256"]:
            return cache_dir(), spec["name"]
        if not _downloads_off():
            d = models.ensure(spec["name"], None, spec=spec, fallback="looking for an installed one")
            if d:
                return d, spec["name"]
    for d in (Path(tessdata) if tessdata else None, models.system_tessdata()):
        if d and (d / f"{model}.traineddata").exists():
            return d, model
    return None


def setup(source: str, tessdata: str | None) -> tuple[str | None, str] | None:
    """(model folder to pass tesseract, tesseract languages) for a book in
    `source`, or None when its model cannot be had."""
    lang = find(source)
    if lang is None:
        return None
    names, folders = [], []
    for m in [lang.model] + ([lang.extra] if lang.extra else []):
        got = ensure(m, tessdata)
        if got is None:
            if m == lang.model:
                return None
            continue
        folders.append(got[0])
        names.append(got[1])
    from . import models
    dirs = [Path(tessdata) if tessdata else None, models.system_tessdata(), *folders]
    if all(f == folders[0] for f in folders) and tessdata and Path(tessdata) == folders[0]:
        return tessdata, "+".join(names)
    return str(models.combined(dirs)), "+".join(names)


# ---------------------------------------------------------------- reading

def drop_mark_rows(words: list[dict]) -> list[dict]:
    """Tesseract's words less the rows it made of accents alone. On large,
    widely spaced polytonic Greek it reads the row of breathings and accents
    over a line as a line of its own ("Ν 5 la ’ὔ Μ ς"), which the engine
    then hangs on the line below. Such a row is low (its marks are a fraction
    of the letters' height) and holds no word of three letters read surely."""
    rows: dict[tuple, list[dict]] = {}
    for w in words:
        rows.setdefault((w.get("block_num"), w.get("par_num"), w.get("line_num")), []).append(w)

    def letters(w):
        return sum(1 for c in (w.get("text") or "") if c.isalpha())
    hs = sorted(int(w["height"]) for w in words if letters(w) >= 3 and float(w.get("conf", 0)) >= 60)
    if len(hs) < 10:
        return words
    med = hs[len(hs) // 2]
    out = []
    for ws in rows.values():
        h = sorted(int(w["height"]) for w in ws)[len(ws) // 2]
        sure = any(letters(w) >= 3 and float(w.get("conf", 0)) >= 60 for w in ws)
        if h < 0.6 * med and not sure:
            continue
        out += ws
    return out


# ---------------------------------------------------------------- which alphabet

_RANGES = {
    "Latin": re.compile(r"[A-Za-zÀ-ÖØ-öø-ɏ]"),
    "Cyrillic": re.compile(r"[Ѐ-ӿԀ-ԯ]"),
    "Greek": re.compile(r"[Ͱ-Ͽἀ-῾]"),
    "Arabic": re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]"),
    "Hebrew": re.compile(r"[֐-׿יִ-ﭏ]"),
}


def letters_by_script(text: str) -> dict[str, int]:
    return {s: len(rx.findall(text)) for s, rx in _RANGES.items()}


def text_script(text: str) -> str:
    """The alphabet most of the letters of a text are in ("" for no letters)."""
    n = letters_by_script(text)
    best = max(n, key=n.get)
    return best if n[best] else ""


_OSD_CACHE: dict[str, tuple[str, float]] = {}


def remember_osd(img: Path, out: str) -> None:
    """Keep the script tesseract's OSD gave for an image (extract._osd runs it
    anyway to turn the page upright)."""
    m = re.search(r"Script: (\w+)", out)
    c = re.search(r"Script confidence: ([\d.]+)", out)
    if m:
        _OSD_CACHE[str(img)] = (m.group(1), float(c.group(1)) if c else 0.0)


def osd_script(img: Path) -> tuple[str, float]:
    """(script, confidence) from tesseract's OSD ("", 0 when it gives none)."""
    if str(img) in _OSD_CACHE:
        return _OSD_CACHE[str(img)]
    try:
        out = fileio.run(["tesseract", str(img), "-", "--psm", "0"], capture_output=True, text=True,
                         timeout=120, encoding="utf-8", errors="replace")
        remember_osd(img, out.stdout + out.stderr)
    except (OSError, subprocess.SubprocessError):
        pass
    return _OSD_CACHE.get(str(img), ("", 0.0))


def _read_middle(img: Path, lang: str, tessdata: str | None) -> str:
    """Text of the middle of the page (a band half its height), as `lang` reads it."""
    from PIL import Image
    with Image.open(img) as im:
        im = im.convert("L")
        W, H = im.size
        crop = im.crop((int(0.08 * W), int(0.25 * H), int(0.92 * W), int(0.75 * H)))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.png"
        crop.save(p)
        cmd = ["tesseract", str(p), "-", "-l", lang, "--psm", "3"]
        if tessdata:
            cmd[3:3] = ["--tessdata-dir", str(tessdata)]
        try:
            return fileio.run(cmd, capture_output=True, text=True, timeout=300, encoding="utf-8",
                              errors="replace").stdout
        except (OSError, subprocess.SubprocessError):
            return ""


def _detect_models(tessdata: str | None) -> tuple[str | None, str]:
    """(folder, languages) to read a page of unknown alphabet with: English,
    Russian, Greek and Arabic together, so each word comes out in its own letters."""
    names, folders = ["eng"], []
    for lname in ("Russian", "Ancient Greek", "Arabic"):
        got = ensure(find(lname).model, tessdata)
        if got:
            folders.append(got[0])
            names.append(got[1])
    if not folders:
        return tessdata, "eng"
    from . import models
    return str(models.combined([Path(tessdata) if tessdata else None, models.system_tessdata(), *folders])), \
        "+".join(names)


def page_script(img: Path, tessdata: str | None = None) -> tuple[str, float]:
    """(alphabet, confidence) of a page: tesseract's OSD when it is sure; else
    the alphabet of most letters read from the middle of the page with the
    models of all four alphabets at once (confidence: their share, 0-100).
    "Hebrew" for a page in Hebrew letters; "" when nothing can be read."""
    script, conf = osd_script(img)
    script = {"Fraktur": "Latin"}.get(script, script)     # a typeface of Latin letters
    # OSD names scripts not read here (a French page taken for Thai at 5.9): only these count
    if script in _RANGES and conf >= OSD_SURE:
        return script, conf
    d, langs = _detect_models(tessdata)
    n = letters_by_script(_read_middle(img, langs + "+heb" if "heb" not in langs else langs, d))
    total = sum(n.values())
    if not total:
        return script, conf
    best = max(n, key=n.get)
    return best, round(100.0 * n[best] / total, 1)


# ---------------------------------------------------------------- which language

_STOP = {
    "English": "the of and to in that is was he for it with as his on be at by which this from had not are",
    "French": "le la les de des et est une dans que qui pour pas sur au du ce il ne se par sont aux avec cette",
    "German": "der die und das ist nicht ein eine den dem zu mit sich auf des von im für wird bei aus nach "
              "auch als oder wie über vom zum zur",
    "Spanish": "el la los las de y que en del se por con una para es al como su lo sus más",
    "Italian": "il di che la le gli del della per non una con sono nel alla è dei si delle nella più",
    "Portuguese": "o a os as de e que do da em um uma para com não no na dos das pelo",
    "Latin": "et in est non ad quod cum ut sed qui quae enim esse autem sunt etiam per ab vel atque quam",
}
# a word counts for a language only when no other list has it ("de", "la", "in" tell nothing),
# and words of one letter not at all (Italian "a", "e" and "o" are Portuguese words too)
_STOP_SETS = {k: frozenset(w for w in v.split() if len(w) > 1 and sum(w in o.split() for o in _STOP.values()) == 1)
              for k, v in _STOP.items()}
_UKR_LETTERS = re.compile(r"[їєґЇЄҐ]")
_UKR_WORDS = frozenset("та що як це від його але для які було їх ці".split())
_RUS_WORDS = frozenset("и что как это от его но для которые было их эти".split())
_OLD_RUS = re.compile(r"[ѣѢѳѲѵ]|[бвгджзклмнпрстфхцчшщ]ъ\b", re.IGNORECASE)
_POLYTONIC = re.compile(r"[ἀ-῾]|[̓̔͂]")


def language_of(text: str, script: str) -> str:
    """The language of a text read from a page in `script` (a name in LANGUAGES)."""
    words = re.findall(r"\w+", text.lower())
    if script == "Latin":
        votes = {k: sum(1 for w in words if w in s) for k, s in _STOP_SETS.items()}
        best = max(votes, key=votes.get)
        return best if votes[best] else "English"
    if script == "Cyrillic":
        if len(_OLD_RUS.findall(text)) >= max(3, 0.01 * len(words)):
            return "Russian (pre-1918)"
        ukr = len(_UKR_LETTERS.findall(text)) + sum(1 for w in words if w in _UKR_WORDS)
        rus = sum(1 for w in words if w in _RUS_WORDS) + text.count("ы") + text.count("э")
        return "Ukrainian" if ukr > rus else "Russian"
    if script == "Greek":
        nf = unicodedata.normalize("NFD", text)
        greek = len(_RANGES["Greek"].findall(text))
        return "Ancient Greek" if greek and len(_POLYTONIC.findall(nf)) + len(re.findall("[ἀ-῾]", text)) \
            > 0.05 * greek else "Greek"
    if script == "Arabic":
        return "Arabic"
    if script == "Hebrew":
        return "Hebrew"
    return ""


HEBREW_PAGE_LETTERS = 20      # a sample page "has Hebrew" with at least this many Hebrew letters
HEBREW_PAGE_SHARE = 0.05      # ... making up at least this share of its letters


def hebrew_too(images: list[Path], langs: str, heb: str, tessdata: str | None) -> dict:
    """{"hebrew": bool, "why"} for a book in another alphabet (Latin, French,
    Greek ...) that may also print Hebrew: the middles of a few pages are read
    with the book's model and the Hebrew one together; Hebrew on any of them
    means the book is read with both, so its Hebrew is not read as Latin junk."""
    seen, found = [], False
    for img in images:
        n = letters_by_script(_read_middle(img, f"{langs}+{heb}", tessdata))
        total, h = sum(n.values()), n.get("Hebrew", 0)
        yes = h >= HEBREW_PAGE_LETTERS and h >= HEBREW_PAGE_SHARE * max(1, total)
        found = found or yes
        seen.append(f"{img.name}: {h} of {total} letters Hebrew")
    return {"hebrew": found, "why": ", ".join(seen)}


def detect_book(images: list[Path], tessdata: str | None = None) -> dict:
    """{"language", "script", "why"} for a book from a few of its pages:
    the alphabet most pages are in, then the language by the words read."""
    votes: dict[str, int] = {}
    seen = []
    for img in images:
        s, c = page_script(img, tessdata)
        seen.append(f"{img.name}: {s or '?'} ({c:g})")
        if s:
            votes[s] = votes.get(s, 0) + 1
    if not votes:
        return {"language": "", "script": "", "why": "no letters read; " + ", ".join(seen)}
    script = max(votes, key=votes.get)
    if script == "Hebrew":
        return {"language": "Hebrew", "script": script, "why": ", ".join(seen)}
    if script not in SCRIPT_LANGUAGE:
        return {"language": "", "script": script, "why": f"{script} is not read here; " + ", ".join(seen)}
    # read the samples with the alphabet's model (Greek: the Ancient Greek one,
    # which reads the accents a modern text lacks as well); Latin letters with English
    d, lang = tessdata, "eng"
    if script != "Latin":
        got = setup("Ancient Greek" if script == "Greek" else SCRIPT_LANGUAGE[script], tessdata)
        if got:
            d, lang = got
    text = " ".join(_read_middle(img, lang, d) for img in images)
    name = language_of(text, script) or SCRIPT_LANGUAGE[script]
    return {"language": name, "script": script, "why": ", ".join(seen)}


def page_reading(img: Path, language: str, tessdata: str | None) -> tuple[str, str, str | None] | None:
    """A page of a book in `language` printed in another alphabet (tesseract's
    OSD is sure of it): (language, tesseract languages, model folder) to read
    it with, else None (the page is read as the book)."""
    book = find(language)
    if book is None:
        return None
    script, conf = osd_script(img)
    script = {"Fraktur": "Latin"}.get(script, script)
    if not script or script == book.script or conf < 2 * OSD_SURE or script not in SCRIPT_LANGUAGE:
        return None
    # OSD looks at letter shapes only: the letters read must say so too
    d, langs = _detect_models(tessdata)
    if text_script(_read_middle(img, langs, d)) != script:
        return None
    other = SCRIPT_LANGUAGE[script]
    got = setup(other, tessdata)
    if got is None:
        return None
    return other, got[1], got[0]
