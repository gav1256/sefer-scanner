"""Bring a work folder read by an older engine up to date WITHOUT reading
any page again: everything here needs the stored layouts only.

    from sefer_ocr.refresh import refresh
    report = refresh(Path("work/"))            # or: sefer-ocr refresh work/

What is done, in this order (each step can be left out with steps=):

"doubt"   each stored word ("words": text, x0, x1, confidence) gets its
          doubt from the confidence stored with it (doubt.annotate). A
          layout made before words were kept has nothing to score.
"notes"   markers and notes of a page joined by their numbers (marks.link)
          and notes the layout filed in the main text moved to the
          footnotes (elements.note_roles); stream ends marked again.
"stray"   words read as raised note markers go back into the text
          (marks.drop_stray, over the whole book). A marker that notes how
          to undo it ("was") is undone; one from an older layout is only
          no longer a marker and its token stays in the text as it is
          ("unmarked" on the line): nothing is guessed.
"quotes"  gershayim the reader took for a maqaf (וברש־י, כמ־ש), from the
          text alone (quotes.maqaf_marks). This is the one step that changes
          the words of a box: the pages are listed in the report
          ("by_page": {"quotes": n}) for whoever keeps translations of them.
"language" "lang" on each paragraph, WORK/language.json.
"links"   WORK/flow.json built again (flow.link_pages with its guard: two
          paragraphs never share one continuation).

Boxes a person typed ("fixed_by") and lines with a word a person fixed
("word_fixes") keep their text. Every file is written whole or not at all
(fileio.write_json), and only when its content changed, so running it
twice changes nothing the second time. Nothing is written with write=False.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from . import doubt, elements, fileio, flow, language, marks, quotes

STEPS = ("doubt", "notes", "stray", "quotes", "language", "links")


def _dump(data) -> str:
    return json.dumps(data, ensure_ascii=False, indent=1)


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _hebrew(lay: dict, source: str | None = None) -> bool:
    """Was the page read as a book in Hebrew letters? SOURCE: the book's
    language when the caller knows it; else from the layout (it does not
    keep the language it was read with: a right-to-left page whose letters
    are Hebrew ones)."""
    if source:
        return flow.script_of(source) is flow.SCRIPTS["rtl_hebrew"]
    if lay.get("direction") != "rtl":
        return False
    text = " ".join(sg.get("text") or "" for sg in lay["segments"] if sg.get("kind") != "keep")
    heb = sum("\u05d0" <= ch <= "\u05ea" for ch in text)
    return heb >= 0.5 * max(1, sum(ch.isalpha() for ch in text))


def _doubt(lay: dict, source: str | None = None) -> int:
    """Words whose doubt was missing or is different now."""
    before = [None if len(w) < 5 else w[4] for sg in lay["segments"] if sg.get("kind") != "keep"
              for ln in sg.get("lines", []) for w in ln.get("words") or []]
    if not before:
        return 0
    doubt.annotate(lay["segments"], _hebrew(lay, source))
    after = [w[4] for sg in lay["segments"] if sg.get("kind") != "keep"
             for ln in sg.get("lines", []) for w in ln.get("words") or []]
    return sum(a != b for a, b in zip(before, after))


def _notes(lay: dict) -> tuple[int, int]:
    """(markers newly joined to their notes, boxes moved to the footnotes)."""
    joined = lambda: sum(1 for sg in lay["segments"] for ln in sg.get("lines", [])
                         for m in ln.get("marks", []) if m.get("note"))
    had = joined()
    moved = 0
    for _ in range(3):      # notes moved to the footnotes can let more markers join
        marks.link(lay["segments"])
        n = elements.note_roles(lay, lay.get("direction") or "rtl")
        if not n:
            break
        moved += n
    if moved:
        flow.mark_stream_ends(lay["paragraphs"], lay["streams"])
    return joined() - had, moved


def refresh(work: Path, steps: tuple = STEPS, write: bool = True, source: str | None = None) -> dict:
    """Bring WORK's layouts, flow.json and language.json up to date from
    the stored layouts alone (module text). source: the book's language
    (as given to read_book), for the doubt scores; found from the pages
    when left out. Returns

    {"pages": pages looked at, "changed": [page keys rewritten],
     "doubt": words scored anew, "joined": markers joined to notes,
     "moved": boxes moved to the footnotes, "stray": markers put back,
     "unmarked": of those, tokens only unmarked (older layouts),
     "quotes": words whose maqaf became gershayim,
     "language": pages whose language tags changed,
     "links": [before, after] or None when flow.json was not rebuilt,
     "links_added": [...], "links_removed": [...],
     "files": files written, "by_page": {page key: {what: how many}},
     "skipped": [page keys that could not be read or are not extractor 3]}

    Safe to run again (the second run reports nothing changed) and on a
    folder another run was cut off in."""
    work = Path(work)
    unknown = set(steps) - set(STEPS)
    if unknown:
        raise ValueError(f"unknown steps: {sorted(unknown)}")
    rep = {"pages": 0, "changed": [], "doubt": 0, "joined": 0, "moved": 0, "stray": 0, "unmarked": 0,
           "quotes": 0, "language": 0, "links": None, "links_added": [], "links_removed": [], "files": 0,
           "by_page": {}, "skipped": []}
    lays: list[tuple[Path, dict, str]] = []     # (file, layout, as it was on disk)
    for lp in sorted((work / "layout").glob("*.json")):
        lay = _read(lp)
        if not isinstance(lay, dict) or lay.get("extractor") != 3 or lay.get("error") \
                or not isinstance(lay.get("segments"), list):
            rep["skipped"].append(lp.stem)
            continue
        lays.append((lp, lay, _dump(lay)))
    rep["pages"] = len(lays)

    def note(lp: Path, what: str, n: int) -> None:
        if n:
            rep[what] += n
            rep["by_page"].setdefault(lp.stem, {})[what] = n

    for lp, lay, _ in lays:
        if "doubt" in steps:
            note(lp, "doubt", _doubt(lay, source))
        if "notes" in steps:
            j, m = _notes(lay)
            note(lp, "joined", j)
            note(lp, "moved", m)
    if "stray" in steps and lays:
        un = lambda lay: sum(len(ln.get("unmarked", [])) for sg in lay["segments"] for ln in sg.get("lines", []))
        had = [un(lay) for _, lay, _ in lays]
        for (lp, lay, _), n, h in zip(lays, marks.drop_stray([lay["segments"] for _, lay, _ in lays], old=True), had):
            if n:
                lay["marks"] = sum(len(ln.get("marks", [])) for sg in lay["segments"] for ln in sg.get("lines", []))
                note(lp, "stray", n)
                note(lp, "unmarked", un(lay) - h)
    if "quotes" in steps:
        for lp, lay, _ in lays:
            if _hebrew(lay, source):
                note(lp, "quotes", quotes.maqaf_marks(lay["segments"]))
    if "language" in steps:
        for lp, lay, _ in lays:
            note(lp, "language", int(language.tag_layout(lay)))
    for lp, lay, was in lays:
        if _dump(lay) != was:
            rep["changed"].append(lp.stem)
            if write:
                fileio.write_json(lp, lay)
                rep["files"] += 1
    if "language" in steps and lays:
        out = language.book_summary([(lp.stem, lay) for lp, lay, _ in lays])
        if _read(work / "language.json") != out:
            rep["by_page"].setdefault("", {})["language.json"] = 1
            if write:
                fileio.write_json(work / "language.json", out)
                rep["files"] += 1
    if "links" in steps and lays:
        from .extract import book_links
        out = book_links([(lp.stem, lay) for lp, lay, _ in lays])
        out = json.loads(json.dumps(out))       # tuples as lists, as on disk
        old = _read(work / "flow.json")
        was = {tuple(x) for x in (old or {}).get("links", [])} if isinstance(old, dict) else set()
        now = {tuple(x) for x in out["links"]}
        rep["links"] = [len(was), len(now)]
        rep["links_added"] = sorted(list(x) for x in now - was)
        rep["links_removed"] = sorted(list(x) for x in was - now)
        if old != out and write:
            fileio.write_text(work / "flow.json", json.dumps(out, indent=1))
            rep["files"] += 1
    return rep


def summary(rep: dict) -> str:
    """The report in a few plain lines."""
    out = [f"{rep['pages']} pages looked at, {len(rep['changed'])} changed"
           + (f", {len(rep['skipped'])} skipped" if rep["skipped"] else "")]
    for key, text in (("doubt", "words given a doubt score"), ("joined", "markers joined to their notes"),
                      ("moved", "boxes moved to the footnotes"), ("stray", "stray note markers put back into the text"),
                      ("quotes", "words whose maqaf became gershayim"),
                      ("language", "pages with new language tags")):
        if rep[key]:
            out.append(f"{rep[key]} {text}" + (f" ({rep['unmarked']} only unmarked, text kept)"
                                                if key == "stray" and rep["unmarked"] else ""))
    if rep["links"] and (rep["links_added"] or rep["links_removed"]):
        out.append(f"paragraphs that run on to the next page: {rep['links'][0]} -> {rep['links'][1]} "
                   f"({len(rep['links_added'])} new, {len(rep['links_removed'])} gone)")
    if len(out) == 1 and not rep["changed"]:
        out.append("nothing to do: the folder is up to date")
    return "\n".join(out)
