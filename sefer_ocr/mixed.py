"""Books in more than one language: the book's own language and up to two
others ("also").

A sefer in Hebrew with Yiddish stories, an English book with Hebrew
quotations, a French book with Hebrew verses, a Hebrew book with a Russian
title page. The book is still read as its own language (its direction, its
layout rules, its readers); the others add what it takes to read them where
they come:

* another language in Hebrew letters in a Hebrew-letter book (Yiddish in a
  Hebrew book, Hebrew in a Yiddish one): its model is read together with
  the book's (tesseract's "heb_rivok+yid"), each word by whichever model
  reads it better;
* Hebrew letters in a book in another alphabet (Hebrew verses in a French
  or English book): the Hebrew model is read together with the book's own;
* another alphabet in a book not in Hebrew letters (Greek quotations in a
  Latin book): both models together;
* Latin-letter text in a Hebrew-letter book (a French letter, an English
  approbation): the lines the engine reads again in English are read with
  that language's model and English;
* a whole page printed in another of the book's alphabets (an English
  title page in a Hebrew book, a Hebrew page in an English one): read as
  that language, as alphabets.page_reading does for pages in an alphabet
  the book is not in.

Languages are named as the app and --source name them ("Yiddish",
"French", "English", "Hebrew", "Aramaic", "Biblical Hebrew"). A language
whose model cannot be had is left out, with a note; the book is read as
before.
"""
from __future__ import annotations

from pathlib import Path

from . import alphabets

MAX_ALSO = 2


def hebrew_letters(name: str) -> bool:
    """A language written in Hebrew letters (Hebrew in all its kinds, Aramaic,
    Yiddish, Rashi script, Ladino, Judeo-Arabic)."""
    n = (name or "").strip().lower()
    return any(k in n for k in ("hebrew", "aramaic", "yiddish", "rashi", "ladino", "judeo")) or n == "he"


def _yiddish(name: str) -> bool:
    return "yiddish" in (name or "").lower()


def normalize(source: str, also) -> list[str]:
    """The other languages, as given (a list, or one string "Yiddish,
    English"), without blanks, repeats and the book's own language; at
    most MAX_ALSO."""
    if isinstance(also, str):
        also = also.split(",")
    out: list[str] = []
    for a in also or ():
        a = " ".join(str(a).split())
        if a and a.lower() != (source or "").strip().lower() and a.lower() not in (x.lower() for x in out):
            out.append(a)
    return out[:MAX_ALSO]


def book_script(source: str) -> str:
    """The alphabet a book in `source` is printed in, as tesseract's OSD names it."""
    if hebrew_letters(source):
        return "Hebrew"
    lang = alphabets.find(source)
    return lang.script if lang else "Latin"


def plan(source: str, also, langs: str, heb: str, tessdata: str | None) -> dict:
    """How a book in `source` with the languages `also` is read.

    langs: tesseract languages the book is read with (for a Hebrew-letter
    book "eng+heb", which the engine reads with `heb` alone); heb: the
    Hebrew-letter model(s); tessdata: the model folder so far. Returns
    {"also", "langs", "heb", "tessdata", "keep": tesseract languages for
    the Latin-letter lines of a Hebrew-letter book ("" for English alone,
    as before), "pages": [{"script", "language", "langs"}] for whole pages
    in another alphabet, "notes": what could not be had}."""
    from . import models
    also = normalize(source, also)
    out = {"also": also, "langs": langs, "heb": heb, "tessdata": tessdata, "keep": "", "pages": [], "notes": []}
    if not also:
        return out
    folders: list[Path] = []
    src_heb = hebrew_letters(source)
    mine = book_script(source)
    keep: list[str] = []

    def add(names: str, name: str) -> str:
        parts = names.split("+") if names else []
        return names if name in parts else "+".join(parts + [name])

    for name in also:
        if hebrew_letters(name):
            want = "yiddish" if _yiddish(name) else "rivok"
            d, model = models.hebrew_setup(want, tessdata)
            if want == "yiddish" and model != "yid":
                out["notes"].append(f"no Yiddish model could be had; {name} is read with the book's models")
                continue
            if d:
                folders.append(Path(d))
            if src_heb:
                # a Yiddish book with Hebrew in it, a Hebrew book with Yiddish
                out["heb"] = add(out["heb"], model)
            else:
                # Hebrew letters in an English, French ... book: the Hebrew
                # model beside the book's own, and Hebrew pages read as Hebrew
                cur = out["langs"].split("+")
                if "heb" in cur and model != "heb":
                    cur = [model if c == "heb" else c for c in cur]  # the better Hebrew model in its place
                out["langs"] = add("+".join(cur), model)
                out["pages"].append({"script": "Hebrew", "language": "Hebrew" if not _yiddish(name) else "Yiddish",
                                     "langs": "eng+heb", "heb": model})
            continue
        lang = alphabets.find(name)
        if lang is None:
            out["notes"].append(f"{name} is not a language the engine has a model for")
            continue
        if lang.model == "eng":
            got = (tessdata, "eng")
        else:
            got = alphabets.setup(lang.name, tessdata)
        if got is None:
            out["notes"].append(f"no model for {lang.name} could be had; it is read with the book's models")
            continue
        if got[0]:
            folders.append(Path(got[0]))
        if src_heb:
            if lang.script == "Latin":
                for m in got[1].split("+"):
                    if m not in keep:
                        keep.append(m)
        else:
            for m in got[1].split("+"):
                out["langs"] = add(out["langs"], m)
        if lang.script != mine:
            out["pages"].append({"script": lang.script, "language": lang.name, "langs": got[1]})
    if keep:
        out["keep"] = "+".join(keep + (["eng"] if "eng" not in keep else []))
    if folders:
        dirs = [Path(tessdata) if tessdata else None, models.system_tessdata(), *folders]
        out["tessdata"] = str(models.combined(dirs))
    return out


def page_reading(img: Path, source: str, mix: dict, tessdata: str | None) -> tuple[str, str, str | None] | None:
    """A page of the book printed in the alphabet of one of its other
    languages (tesseract's OSD is sure of it, and the letters read from the
    middle of the page agree): (language, tesseract languages, model
    folder) to read it with, else None (the page is read as the book)."""
    if not mix or not mix.get("pages"):
        return None
    script, conf = alphabets.osd_script(img)
    script = {"Fraktur": "Latin"}.get(script, script)
    if not script or script == book_script(source) or conf < 2 * alphabets.OSD_SURE:
        return None
    page = next((p for p in mix["pages"] if p["script"] == script), None)
    if page is None:
        return None
    # the letters read with the models the book has anyway (nothing more is downloaded)
    names: list[str] = []
    for m in ["eng", "heb", *page["langs"].split("+")]:
        if m not in names:
            names.append(m)
    if alphabets.text_script(alphabets._read_middle(img, "+".join(names), tessdata)) != script:
        return None
    return page["language"], page["langs"], tessdata
