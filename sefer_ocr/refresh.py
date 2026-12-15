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
          ("unmarked" on the line): nothing is guessed. Of the tokens that
          stay, those that are no words (a lone digit, רי, יז) are flagged
          on their line ("leftover") and counted; the text is not touched.
"quotes"  gershayim the reader took for a maqaf (וברש־י, כמ־ש), from the
          text alone (quotes.maqaf_marks). This is the one step that changes
          the words of a box: the pages are listed in the report
          ("by_page": {"quotes": n}) for whoever keeps translations of them.
"language" "lang" on each paragraph, WORK/language.json.
"links"   WORK/flow.json built again (flow.link_pages with its guard: two
          paragraphs never share one continuation).

One more step is not among the defaults, because it opens the page images
(steps=STEPS + ("pages",), or --with-pages): slow, a few seconds a page.

"pages"   for each page whose image is still in WORK/pages and that has
          not had this step: (a) lines without stored words are read one
          by one and their words, places and confidences kept ("words";
          the line's text stays as it is, a word the new reading has
          otherwise is kept as the text has it with a low confidence), so
          the doubt step has something to score; (b) quote marks the
          reader lost are put back from their ink (quotes.apply); (c) note
          markers the page's notes call for are looked for again
          (marks.second_look); (d) the page reader's lines that hold a
          doubted word are read once more on their own and their words
          marked "the line reading has it otherwise / the same"
          (reread.apply), which moves the words' doubt and so which words
          are shown as unclear. (b) and (c) change words of the page: the
          report lists them ("quotes", "marks" in "by_page"); (d) changes
          no text ("reread": lines read again). The page is NOT read
          again as a whole: boxes, order, streams and every word not
          named above stay. Each page is written as soon as it is done
          and stamped ("refreshed": {"pages": 2}), so the step can be
          stopped (stop=) and picked up again. Only pages in Hebrew
          letters. A page read by this version carries the stamp from its
          reading. A page with the older stamp 1 (read, or gone through,
          before the second reading existed) gets (d) alone, and its
          image is opened only when it has a line to read.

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


PAGES_STEP = 2          # the stamp of the "pages" step ("refreshed": {"pages": 2}); 1: all of it but the
                        # second reading of doubted lines (reread.py)
DIFFERS_CONF = 30       # the confidence kept for a word of the text that the line read anew has otherwise
                        # (worn synthetic pages: such a word is wrong about one time in two; DictaRashi
                        # and Vilna pages cannot say, their lines are a line reader's)


def _lines_without_words(lay: dict) -> list[dict]:
    return [ln for sg in lay["segments"] if sg.get("kind") == "text" and not sg.get("fixed_by")
            for ln in sg.get("lines", []) if not ln.get("words") and not ln.get("ocr")
            and (ln.get("text") or "").strip() and ln.get("bbox")]


def _keep_words(ln: dict, read: list[dict], body_scale: float, ox: int) -> bool:
    """The words of a line read anew (combine.words_of dicts) kept as the
    line's "words", paired with the text as it stands: a word both have is
    the reader's with its confidence; a word the reading has otherwise is
    kept as the TEXT has it, at the reader's place, with a confidence of
    DIFFERS_CONF at most (the text was not read so this time: it is to be
    doubted, not replaced). Words that do not pair one to one are left
    out. False when nothing could be kept."""
    from difflib import SequenceMatcher
    from .layout import _letters_of
    toks = ln["text"].split()
    read = [w for w in read if w.get("box") is not None]
    if not toks or not read:
        return False
    a = [_letters_of(w["s"]) for w in read]
    b = [_letters_of(t) for t in toks]
    place = lambda w: (int(round(ox + w["box"][0] / body_scale)), int(round(ox + w["box"][2] / body_scale)))
    rows = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
            for i, j in zip(range(i1, i2), range(j1, j2)):
                x0, x1 = place(read[i])
                c = int(round(read[i]["wc"]))
                rows.append([toks[j], x0, x1, c if op == "equal" else min(c, DIFFERS_CONF)])
    if len(rows) < 0.5 * len(toks):
        return False        # the line read anew is another line: nothing is known about this one
    ln["words"] = rows
    ln["words_by"] = "refresh"
    return True


def _snap_words(ln: dict, ink) -> None:
    """The line reader's word places are a few pixels loose. Each run of
    ink on the line (runs part where a gap as wide as a space between
    words is clear) goes to the word it lies under most, and a word's
    place becomes that of its runs: so a quote mark set against a word
    falls inside the word's place, as it does for the page reader."""
    import numpy as np
    x0, y0, x1, y1 = ln["bbox"]
    cols = (ink[max(0, y0):y1, max(0, x0 - 4):x1 + 4] > 0).any(axis=0)
    ox = max(0, x0 - 4)
    gap = max(3, int(round(0.11 * (y1 - y0))))
    xs = np.flatnonzero(cols)
    if not len(xs) or not ln.get("words"):
        return
    cuts = np.flatnonzero(np.diff(xs) > gap)
    runs = [(int(xs[a]) + ox, int(xs[b]) + ox + 1) for a, b in zip([0, *(cuts + 1)], [*cuts, len(xs) - 1])]
    own: dict[int, list] = {}
    for a, b in runs:
        best, most = None, 0
        for i, w in enumerate(ln["words"]):
            ov = min(b, w[2]) - max(a, w[1])
            if ov > most:
                best, most = i, ov
        if best is not None and most >= 0.5 * (b - a):
            own.setdefault(best, []).append((a, b))
    for i, rs in own.items():
        ln["words"][i][1], ln["words"][i][2] = min(a for a, _ in rs), max(b for _, b in rs)


def _reread(lay: dict, im, heb_model: str, tessdata, source: str | None = None) -> int:
    """Part (d) of the "pages" step: the doubted lines of the page reader
    read once more (reread.apply). Returns the lines read. The words must
    have their doubt first: it says which lines are worth reading."""
    from . import reread
    hebrew = _hebrew(lay, source)
    doubt.annotate(lay["segments"], hebrew)
    return reread.apply(im, lay["segments"], heb_model, tessdata, hebrew)


def _wants_reread(lay: dict, source: str | None = None) -> bool:
    """Has the page a line for part (d)? Asked of a page that had the rest
    of the step, before its image is opened."""
    from . import reread
    if not reread.ON:
        return False
    probe = copy.deepcopy(lay["segments"])
    doubt.annotate(probe, _hebrew(lay, source))
    return bool(reread.lines_to_read(probe))


def _with_page(lay: dict, im, heb_model: str, tessdata, notes_step: bool, source: str | None = None,
               reread_only: bool = False) -> dict:
    """The "pages" step for one page (module text): {"words": lines given
    their words, "quotes": words mended from ink, "marks": markers found,
    "reread": lines read a second time}. REREAD_ONLY: part (d) alone, for
    a page that had the others."""
    import numpy as np
    from . import extract as X
    from . import layout as L
    from . import rashi
    out = {"words": 0, "quotes": 0, "marks": 0, "reread": 0}
    segs = lay["segments"]
    if reread_only:
        out["reread"] = _reread(lay, im, heb_model, tessdata, source)
        return out
    direction = lay.get("direction") or "rtl"
    # what a person typed or fixed stays to the letter
    held = [(ln, copy.deepcopy(ln)) for sg in segs for ln in sg.get("lines", [])
            if sg.get("fixed_by") or ln.get("word_fixes")]
    need = _lines_without_words(lay)
    try:
        ink = L.binarize(np.array(X._normalized(im)))
        if need:
            got: list = []
            rashi.read_lines(im, need, tessdata, lexicon_fix=False, model=heb_model, words_out=got)
            for ln, ws in zip(need, got):
                x0, y0, x1, y1 = ln["bbox"]
                scale = min(4.0, max(1.0, 30.0 / max(ln.get("body") or max(1, y1 - y0) * 0.6, 1)))   # as rashi._crop
                if _keep_words(ln, ws, 1.0 if scale <= 1.05 else scale, max(0, x0 - 2)):
                    _snap_words(ln, ink)
                    out["words"] += 1
        out["quotes"] = quotes.apply(ink, segs)
        if notes_step:
            _notes(lay)
        notes = marks.note_numbers(segs)
        if notes:
            before = {id(ln): ln.get("text") for sg in segs for ln in sg.get("lines", [])}
            for sg in segs:
                for ln in sg.get("lines", []):
                    ws = L.line_words(ln)
                    if ws and all(w["x0"] is not None for w in ws):
                        ln["_wb"] = [[w["x0"], ln["bbox"][1], w["x1"], ln["bbox"][3]] for w in ws]
            saved, X.TESSDATA = X.TESSDATA, tessdata
            try:
                out["marks"] = marks.second_look(
                    ink, segs, lambda boxes: X.read_small(im, boxes, heb_model), direction, notes,
                    lambda boxes: X.read_small(im, boxes, "eng", height=0, digits=True))
            finally:
                X.TESSDATA = saved
            marks.link(segs, notes)
            for sg in segs:
                if any(before.get(id(ln)) != ln.get("text") for ln in sg.get("lines", [])):
                    sg["text"] = L.join_lines(ln["text"] for ln in sg["lines"] if ln["text"])
    finally:
        X._NORM[0] = X._NORM[1] = None
        for sg in segs:
            for ln in sg.get("lines", []):
                ln.pop("_wb", None)
    for ln, was in held:
        if ln.get("text") != was.get("text") or ln.get("marks") != was.get("marks"):
            words = ln.get("words"), ln.get("words_by")
            ln.clear()
            ln.update(was)
            if words[0] and not was.get("words"):
                ln["words"], ln["words_by"] = words
    for sg in segs:
        if sg.get("fixed_by"):
            continue
        if any(ln.get("word_fixes") for ln in sg.get("lines", [])):
            sg["text"] = L.join_lines(ln["text"] for ln in sg["lines"] if ln["text"])
    lay["marks"] = sum(len(ln.get("marks", [])) for sg in segs for ln in sg.get("lines", []))
    # last, on the words as they stand now (a person's fixes are not read again: reread.lines_to_read)
    out["reread"] = _reread(lay, im, heb_model, tessdata, source)
    return out


def _pages_step(work: Path, lays: list, rep: dict, note, write: bool, source: str | None, progress, stop,
                hebrew_model: str, tessdata: str | None, notes_step: bool, on_disk: dict) -> None:
    """The "pages" step over the book (module text). rep["pages_step"]:
    {"todo": pages it had to do, "done", "no_image": pages whose image is
    gone, "failed": [page keys], "stopped": bool}. With write=False only
    "todo" and "no_image" are counted: no image is opened."""
    st = rep["pages_step"] = {"todo": 0, "done": 0, "no_image": 0, "failed": [], "stopped": False}
    todo = []
    for lp, lay, _ in lays:
        stamp = (lay.get("refreshed") or {}).get("pages")
        if stamp == PAGES_STEP or not _hebrew(lay, source):
            continue
        if stamp == 1 and not _wants_reread(lay, source):
            # all but the second reading done, and no line to read a second time: nothing to open
            if write:
                lay["refreshed"]["pages"] = PAGES_STEP
            continue
        img = work / "pages" / str(lay.get("image") or "")
        if not lay.get("image") or not img.is_file():
            st["no_image"] += 1
            continue
        todo.append((lp, lay, img))
    st["todo"] = len(todo)
    if not write or not todo:
        return
    from PIL import Image
    from . import models
    td, heb = models.hebrew_setup(hebrew_model, tessdata)
    for k, (lp, lay, img) in enumerate(todo):
        if _stopped(stop):
            st["stopped"] = True
            break
        try:
            with Image.open(img) as f:
                im = f.convert("RGB")
            if lay.get("size") and list(im.size) != list(lay["size"]):
                raise ValueError("the page image is not the one the layout was made from")
            got = _with_page(lay, im, heb, td, notes_step, source,
                             reread_only=(lay.get("refreshed") or {}).get("pages") == 1)
        except Exception as e:      # a damaged image, tesseract or its model missing: the page stays as it is
            st["failed"].append(lp.stem)
            print(f"note: {lp.stem} left as it is ({type(e).__name__}: {e})", flush=True)
            continue
        lay.setdefault("refreshed", {})["pages"] = PAGES_STEP
        for what in ("words", "quotes", "marks", "reread"):
            note(lp, what, got[what])
        fileio.write_json(lp, lay)      # at once: a stop or a crash loses no finished page
        on_disk[lp] = _dump(lay)
        rep["files"] += 1
        st["done"] += 1
        if progress:
            progress(st["done"], len(todo), lp.stem)


def _stopped(stop) -> bool:
    if stop is None:
        return False
    return bool(stop.is_set()) if hasattr(stop, "is_set") else bool(stop())


def refresh(work: Path, steps: tuple = STEPS, write: bool = True, source: str | None = None,
            progress=None, stop=None, hebrew_model: str = "rivok", tessdata: str | None = None) -> dict:
    """Bring WORK's layouts, flow.json and language.json up to date from
    the stored layouts alone (module text). source: the book's language
    (as given to read_book), for the doubt scores; found from the pages
    when left out. Returns

    {"pages": pages looked at, "changed": [page keys rewritten],
     "doubt": words scored anew, "joined": markers joined to notes,
     "moved": boxes moved to the footnotes, "stray": markers put back,
     "unmarked": of those, tokens only unmarked (older layouts),
     "leftover": tokens in the book that were stray markers and are no
                 words (a lone 7, רי): flagged on their lines for a person
                 to look at, never taken out ("leftover": [[word, token]]),
     "quotes": words whose maqaf became gershayim,
     "language": pages whose language tags changed,
     "links": [before, after] or None when flow.json was not rebuilt,
     "links_added": [...], "links_removed": [...],
     "files": files written, "by_page": {page key: {what: how many}},
     "skipped": [page keys that could not be read or are not extractor 3]}

    With "pages" among the steps (module text): "words": lines given
    their words, "marks": note markers found, "reread": lines read a
    second time for their words' doubt, "pages_step": {"todo",
    "done", "no_image", "failed", "stopped"}; progress(done, todo, page
    key) is called after each page; stop: a function or an Event, asked
    before each page (the pages done stay done, the other steps still
    run); hebrew_model, tessdata: as read_book takes them.

    Safe to run again (the second run reports nothing changed) and on a
    folder another run was cut off in."""
    work = Path(work)
    unknown = set(steps) - set(STEPS) - {"pages"}
    if unknown:
        raise ValueError(f"unknown steps: {sorted(unknown)}")
    rep = {"pages": 0, "changed": [], "doubt": 0, "joined": 0, "moved": 0, "stray": 0, "unmarked": 0,
           "leftover": 0, "quotes": 0, "language": 0, "links": None, "links_added": [], "links_removed": [], "files": 0,
           "by_page": {}, "skipped": [], "words": 0, "marks": 0, "reread": 0, "pages_step": None}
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

    on_disk: dict = {}      # layouts the "pages" step has written already, as written
    if "pages" in steps:
        _pages_step(work, lays, rep, note, write, source, progress, stop, hebrew_model, tessdata,
                    "notes" in steps, on_disk)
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
        flags = lambda lay: [ln.get("leftover") for sg in lay["segments"] for ln in sg.get("lines", [])]
        left = [flags(lay) for _, lay, _ in lays]
        for (lp, lay, _), n, h in zip(lays, marks.drop_stray([lay["segments"] for _, lay, _ in lays], old=True), had):
            if n:
                lay["marks"] = sum(len(ln.get("marks", [])) for sg in lay["segments"] for ln in sg.get("lines", []))
                note(lp, "stray", n)
                note(lp, "unmarked", un(lay) - h)
        for (lp, lay, _), was in zip(lays, left):
            if any("unmarked" in ln or "restored" in ln for sg in lay["segments"] for ln in sg.get("lines", [])):
                marks.flag_leftovers(lay["segments"])
            now = flags(lay)
            rep["leftover"] += sum(len(x) for x in now if x)
            if now != was:
                rep["by_page"].setdefault(lp.stem, {})["leftover"] = sum(len(x) for x in now if x)
    if "quotes" in steps:
        for lp, lay, _ in lays:
            if _hebrew(lay, source):
                note(lp, "quotes", quotes.maqaf_marks(lay["segments"]))
    if "language" in steps:
        for lp, lay, _ in lays:
            note(lp, "language", int(language.tag_layout(lay)))
    for lp, lay, was in lays:
        now = _dump(lay)
        if now != was:
            rep["changed"].append(lp.stem)
            if write and now != on_disk.get(lp, was):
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
                      ("leftover", "tokens that were stray markers and are no words, flagged to be looked at"),
                      ("quotes", "words whose quote marks were put right (a maqaf for gershayim or beside them; with the page images, marks lost)"),
                      ("language", "pages with new language tags"),
                      ("words", "lines given their words and confidences from the page image"),
                      ("marks", "note markers found on the page image"),
                      ("reread", "lines with a doubted word read a second time (their words' doubt moved; no text changed)")):
        if rep[key] and (key != "leftover" or any("leftover" in v for v in rep["by_page"].values())):
            out.append(f"{rep[key]} {text}" + (f" ({rep['unmarked']} only unmarked, text kept)"
                                                if key == "stray" and rep["unmarked"] else ""))
    if rep["links"] and (rep["links_added"] or rep["links_removed"]):
        out.append(f"paragraphs that run on to the next page: {rep['links'][0]} -> {rep['links'][1]} "
                   f"({len(rep['links_added'])} new, {len(rep['links_removed'])} gone)")
    ps = rep.get("pages_step")
    if ps and (ps["todo"] or ps["no_image"]):
        out.append(f"page images: {ps['done']} of {ps['todo']} pages gone through"
                   + (f", {ps['no_image']} have no image left" if ps["no_image"] else "")
                   + (f", {len(ps['failed'])} could not be" if ps["failed"] else "")
                   + (" (stopped)" if ps["stopped"] else ""))
    if len(out) == 1 and not rep["changed"]:
        out.append("nothing to do: the folder is up to date")
    return "\n".join(out)
