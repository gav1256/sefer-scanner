"""What language a book, a page and a paragraph are in, from the text read.

A book is given one language before it is read (from a few sample pages, or
by the person). That is a guess about the whole from a part: the middle
pages can be a Yiddish section, an index, or a stretch of Aramaic quotation.
Once every page is read the text itself is there to ask, at no cost:

* book_script(): the book's kind over all its lines, the same classes and
  thresholds a caller's sample detection uses ("hebrew", "rashi", "aramaic",
  "biblical", "modern", "yiddish", or "" for a book not in Hebrew letters);
* paragraph_language(): "Hebrew", "Aramaic", "Yiddish" or "English" for one
  paragraph, "" when it cannot be told (too short, numbers, another script);
* tag_layouts(): run by extract.finish after the book's other passes. Each
  paragraph of each layout gets an optional "lang", each layout a
  "language" block (its own vote and word counts), and WORK/language.json
  holds the book's answer and the pages that differ from it.

Nothing is read again and no text is changed. The fields are advice for
whoever translates or re-reads: a translator told "Hebrew" for the book can
be told "Aramaic" for this paragraph; a Yiddish introduction can be read
again with the Yiddish model.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import fileio

_HEB = re.compile(r"[א-ת]")
_LAT = re.compile(r"[A-Za-z]")
_POINT = re.compile(r"[ְ-ׇּׁׂ]")       # vowel points
_TAAM = re.compile(r"[֑-֯]")           # cantillation
_MARKS = re.compile(r"[֑-ׇ]")
_YID_LETTERS = re.compile(r"[װ-ײ]|אַ|אָ|פֿ")
_YID_DOUBLE = re.compile(r"[װ-ײ]|פֿ")
_WORD = re.compile(r"[א-תװ-ײ]+(?:[\"'׳״][א-ת]+)?")
_LAT_WORD = re.compile(r"[A-Za-z]{2,}")

YIDDISH = frozenset("""און איז דער דאס די פון זיך נישט ניט מיט האט אויף וואס ער זיי מען געווען
געזאגט זאגט זאל וועט קען אויך ווי ווען גאר אזוי דארף זייער אונז מיר איך דו""".split())
# words Yiddish has and Hebrew or Aramaic text does not (די, ער, מיר, דו, ווי are words there too)
YIDDISH_ONLY = YIDDISH - frozenset("די ער מיר דו ווי גאר".split()) | frozenset(
    "זיינען ווערט נאך ביי ווייל דעם עס האבן גאט פאר זענען וועלכע אדער אבער".split())
ARAMAIC = frozenset("""ליה להו לן קא הכי נמי היכי מאי תנן תניא איתמר אמאי הכא התם איכא ליכא בעי בעית
אית לית דילמא מיהו אלמא תא שמע דהא אמר מתקיף אמרי לימא תיובתא מנא הני מילי קתני אימא אימת
סיפא רישא מתניתין קמיה דידיה בהדי עלמא קודשא בריך איהו אינון הוה הוו מהו טעמא אמינא""".split())
# ... and those that plain Hebrew prose does not use (אמר, שמע, מהו, טעמא, רישא, סיפא are at home in it)
ARAMAIC_ONLY = ARAMAIC - frozenset("אמר שמע מהו טעמא רישא סיפא מילי עלמא תא מנא".split()) | frozenset(
    "האי הנך מינה ביה קמ\"ל אתא אזל חזי אמרינן קאמר מידי".split())
MODERN = frozenset("""מאוד יותר כדי אני אנחנו אתם כך גם אבל זאת היום שלנו שלו שלה כבר עכשיו רק
באמצעות למשל לגבי בנוסף ביותר""".split())
RABBINIC = frozenset("""וכו עיין עיי ע"ש ז"ל זצ"ל הקב"ה ית' ב"ה שנאמר דכתיב כמ"ש פירוש פי' רש"י
תוס' הרמב"ם וז"ל משא"כ כנ"ל וכיון דהנה והנה הנ"ל""".split())
_PREFIX = "ודהבלמשכ"
LANGUAGES = ("Hebrew", "Aramaic", "Yiddish", "English")


def _share(words: list[str], vocab) -> float:
    """Share of the words in vocab, a word counting with its one-letter
    prefix (ו and, ד of, ה the ...) taken off, too."""
    return sum(1 for w in words if w in vocab or (w[:1] in _PREFIX and w[1:] in vocab)) / max(1, len(words))


def book_script(lines: list[tuple[str, str]]) -> dict:
    """lines: (text, reader) of OCR lines, reader being the model that gave
    the text ("DictaRashi" for Rashi script). {"script": id or "", "why"}."""
    text = " ".join(t for t, _ in lines)
    heb, lat = len(_HEB.findall(text)), len(_LAT.findall(text))
    if heb < 200 or heb < 2 * lat:
        return {"script": "", "why": "not mostly Hebrew letters"}
    words = _WORD.findall(text)
    n = max(1, len(words))
    pointed = len(_POINT.findall(text)) / heb
    taam = len(_TAAM.findall(text)) / heb
    rashi = sum(1 for _, r in lines if r == "DictaRashi") / max(1, len(lines))
    yid = _share(words, YIDDISH) + 0.5 * len(_YID_LETTERS.findall(text)) / n
    ara, mod, rab = _share(words, ARAMAIC), _share(words, MODERN), _share(words, RABBINIC) + text.count('"') / n
    why = (f"vowels {pointed:.0%}, te'amim {taam:.1%}, Rashi-script lines {rashi:.0%}, Yiddish words {yid:.0%}, "
           f"Aramaic words {ara:.0%}, modern words {mod:.0%}")
    if yid > 0.08:
        sid = "yiddish"
    elif pointed > 0.35 or taam > 0.03:
        sid = "biblical"
    elif rashi > 0.6:
        sid = "rashi"
    elif ara > 0.05:
        sid = "aramaic"
    elif mod > 0.08 and mod > rab:
        sid = "modern"
    else:
        sid = "hebrew"
    return {"script": sid, "why": why}


def paragraph_language(text: str) -> str:
    """"Hebrew", "Aramaic", "Yiddish", "English", or "" when the text is
    too little to tell (under three words) or in neither script. Hebrew is
    the answer for Hebrew letters unless the paragraph shows its Yiddish or
    its Aramaic: a few sure words, by share, so one quoted phrase in a long
    Hebrew paragraph does not turn it."""
    plain = _MARKS.sub("", text or "")
    heb_words = _WORD.findall(plain)
    lat_words = _LAT_WORD.findall(plain)
    if len(heb_words) + len(lat_words) < 3:
        return ""
    if len(lat_words) > len(heb_words):
        return "English"
    n = len(heb_words)
    yid = [w for w in heb_words if w in YIDDISH_ONLY]
    # Yiddish letters: the double letters and rafe pe always; a pointed alef
    # only in text not pointed throughout (a verse has them too)
    pointed = len(_POINT.findall(text or "")) > 0.15 * max(1, len(_HEB.findall(plain)))
    yid_letters = len((_YID_DOUBLE if pointed else _YID_LETTERS).findall(text or ""))
    if (len(yid) >= 2 and len(yid) >= 0.06 * n) or (yid_letters >= 2 and yid_letters + len(yid) >= 0.08 * n) \
            or (yid and n <= 4):
        return "Yiddish"
    ara = [w if w in ARAMAIC_ONLY else w[1:] for w in heb_words
           if w in ARAMAIC_ONLY or (w[:1] in "וד" and w[1:] in ARAMAIC_ONLY)]
    if len(set(ara)) >= 2 and len(ara) >= 0.05 * n:
        return "Aramaic"
    return "Hebrew"


def tag_layout(lay: dict) -> bool:
    """"lang" on each paragraph and a "language" block on the layout:
    {"script": the page's own vote ("" for too little text), "words": words
    per language}. True when something changed."""
    byid = {s.get("id"): s for s in lay.get("segments", [])}
    changed = False
    words = {k: 0 for k in LANGUAGES}
    for para in lay.get("paragraphs", []):
        segs = [byid[i] for i in para.get("segs", []) if i in byid]
        text = " ".join(s.get("text") or "" for s in segs)
        # a language the reading already named (mixed.translate_kept: Latin, French ...)
        own = {s.get("lang") for s in segs if (s.get("text") or "").strip()}
        lang = own.pop() if len(own) == 1 and None not in own else paragraph_language(text)
        if lang:
            words[lang] = words.get(lang, 0) + len(text.split())
        if para.get("lang", "") != lang:
            changed = True
            if lang:
                para["lang"] = lang
            else:
                para.pop("lang", None)
    block = {"script": book_script(_lines(lay))["script"], "words": {k: v for k, v in words.items() if v}}
    if lay.get("language") != block:
        lay["language"] = block
        changed = True
    return changed


def _lines(lay: dict) -> list[tuple[str, str]]:
    return [(ln.get("text") or "", ln.get("ocr") or "") for s in lay.get("segments", [])
            if s.get("role") not in ("head", "foot", "pageno") and s.get("kind") != "keep" and not s.get("lang")
            for ln in s.get("lines", []) if (ln.get("text") or "").strip()]


def book_summary(layouts: list[tuple[str, dict]]) -> dict:
    """What WORK/language.json holds, from the tagged layouts of a book,
    each (page key, layout with its "language" block)."""
    lines: list[tuple[str, str]] = []
    pages: dict[str, str] = {}
    words = {k: 0 for k in LANGUAGES}
    for key, lay in layouts:
        lines += _lines(lay)
        pages[key] = lay["language"]["script"]
        for k, v in lay["language"]["words"].items():
            words[k] = words.get(k, 0) + v
    book = book_script(lines)
    return {"script": book["script"], "why": book["why"], "words": {k: v for k, v in words.items() if v},
            "pages": pages, "differ": sorted(k for k, v in pages.items() if v and v != book["script"])}


def tag_layouts(work: Path, layouts: list[Path]) -> dict:
    """The language pass over a read book: tags every layout (rewritten only
    when a tag changed) and writes WORK/language.json:
    {"script", "why": the book over all its lines, "words": words per
    language, "pages": {page key: its own vote}, "differ": page keys whose
    vote is not the book's}. Returns that summary."""
    lays = []
    for lp in layouts:
        try:
            lay = json.loads(Path(lp).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if lay.get("extractor") != 3 or lay.get("error"):
            continue
        if tag_layout(lay):
            fileio.write_json(Path(lp), lay)
        lays.append((Path(lp).stem, lay))
    out = book_summary(lays)
    if lays:
        fileio.write_json(Path(work) / "language.json", out)
    return out
