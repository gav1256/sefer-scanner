"""The same page photographed twice.

A person who rescans a page, or whose scanner app saved a page twice, sends
two photos of one page. They must not become two pages of the book (the
page-number check would call one of them misplaced, and the translation
would hold the page twice). Instead:

* exact duplicates (the same picture, byte for byte or pixel for pixel
  once shrunk) are dropped: `same_picture()` (thumbnails), then
  `same_pixels()` (close up), for import;
* retakes (a different photo of the same page: the same words read on
  both) are found after reading (`find_retakes()`): the clearer photo is
  kept, and the other one is used as a second reading of each line the
  kept one read badly (`merge_reading()`: word by word, an unknown
  word gives way only to a known word of the same length, keeping its
  punctuation), then dropped.

    from sefer_ocr import retakes
    for keep, drops in retakes.find_retakes(work):
        for drop in drops:
            retakes.merge_reading(work, keep, drop)
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from difflib import SequenceMatcher

MIN_WORDS = 30          # a page needs this many words to be matched by its words
SAME_PAGE = 0.6         # share of words two readings of one page have in common


def picture_key(path: Path) -> tuple[str, np.ndarray]:
    """(hash of the file's bytes, a 32x32 grey thumbnail) of an image."""
    h = hashlib.sha1(Path(path).read_bytes()).hexdigest()
    with Image.open(path) as im:
        im = im.convert("L")
        im.thumbnail((1024, 1024))
        th = np.asarray(im.resize((32, 32), Image.Resampling.BOX), dtype=np.float32)
    return h, th


def same_picture(a: tuple[str, np.ndarray], b: tuple[str, np.ndarray], tol: float = 0.5) -> bool:
    """The same picture: identical files, or the same pixels saved again
    (another format, a re-export): their thumbnails differ by under `tol`
    grey levels on average. Two photos of one page differ far more (the
    hand moves, the light changes)."""
    if a[0] == b[0]:
        return True
    return a[1].shape == b[1].shape and float(np.abs(a[1] - b[1]).mean()) < tol


def same_pixels(a: Path, b: Path, width: int = 512, tol: float = 10.0) -> bool:
    """Checks two pictures whose thumbnails match (same_picture) closely:
    the same shape, and every 16x16 block at `width` pixels wide within
    `tol` grey levels. Two pages that differ only in their page number (blank
    pages) or one word are not the same picture."""
    with Image.open(a) as ia, Image.open(b) as ib:
        if abs(ia.width / ia.height - ib.width / ib.height) > 0.01:
            return False
        h = max(16, round(width * ia.height / ia.width / 16) * 16)
        x = np.asarray(ia.convert("L").resize((width, h), Image.Resampling.BOX), dtype=np.float32)
        y = np.asarray(ib.convert("L").resize((width, h), Image.Resampling.BOX), dtype=np.float32)
    d = np.abs(x - y).reshape(h // 16, 16, width // 16, 16).mean(axis=(1, 3))
    return float(d.max()) < tol


def _words(lay: dict) -> set[str]:
    return {t for sg in lay.get("segments", []) if sg.get("role") not in ("head", "foot")
            for t in re.findall(r"\w{3,}", (sg.get("text") or "").lower())}


def _quality(lay: dict) -> float:
    """How much of the page was read well: letters read, weighted by the
    confidence they were read with (a photo with glare or cut off reads
    fewer lines, though each with confidence)."""
    return sum(len(l["text"]) * float(l.get("conf", 0)) / 100 for sg in lay.get("segments", [])
               for l in sg.get("lines", []) if (l.get("text") or "").strip())


def find_retakes(work: Path, window: int = 3) -> list[tuple[str, list[str]]]:
    """Groups of layout keys that read as the same page (most words in
    common, at most `window` places apart in the book): [(keep, [drop...])].
    The photo read best is kept."""
    lays = {lp.stem: json.loads(lp.read_text(encoding="utf-8"))
            for lp in sorted((Path(work) / "layout").glob("*.json"))}
    keys = list(lays)
    words = {k: _words(v) for k, v in lays.items()}
    group = {k: k for k in keys}

    def root(k):
        while group[k] != k:
            k = group[k]
        return k
    for i, a in enumerate(keys):
        for b in keys[i + 1:i + 1 + window]:
            wa, wb = words[a], words[b]
            if len(wa) < MIN_WORDS or len(wb) < MIN_WORDS:
                continue
            if len(wa & wb) / min(len(wa), len(wb)) >= SAME_PAGE and \
                    len(wa & wb) / len(wa | wb) >= SAME_PAGE * 0.8:
                group[root(b)] = root(a)
    out: dict[str, list[str]] = {}
    for k in keys:
        out.setdefault(root(k), []).append(k)
    res = []
    for members in out.values():
        if len(members) > 1:
            keep = max(members, key=lambda k: _quality(lays[k]))
            res.append((keep, [k for k in members if k != keep]))
    return res


def _line_sim(a: str, b: str) -> float:
    """Letter-level likeness of two readings of a line (a misread word
    still shares most of its letters with the right one)."""
    a, b = " ".join(a.split()), " ".join(b.split())
    if not a or not b or min(len(a), len(b)) < 0.6 * max(len(a), len(b)):
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _joined(lines: list[dict]) -> str:
    return " ".join(l["text"] for l in lines if l.get("text")).replace("- ", "")


_STRIP = "()[],.;:\"'׳״!?-–—"
_NIQQUD = re.compile(r"[\u0591-\u05C7]")


def _core(tok: str) -> str:
    return _NIQQUD.sub("", tok).strip(_STRIP)


def book_words(work: Path) -> dict[str, int]:
    """How often each word was read across the whole book (a word read on
    several pages is a real word, in any language)."""
    n: dict[str, int] = {}
    for lp in sorted((Path(work) / "layout").glob("*.json")):
        lay = json.loads(lp.read_text(encoding="utf-8"))
        for sg in lay.get("segments", []):
            for l in sg.get("lines", []):
                for t in (l.get("text") or "").split():
                    c = _core(t).lower()
                    if len(c) >= 2:
                        n[c] = n.get(c, 0) + 1
    return n


def _known(word: str, lex: dict | None, seen: dict[str, int]) -> bool:
    c = _core(word)
    if len(c) < 2:
        return True
    return bool(lex and c in lex) or seen.get(c.lower(), 0) >= 3


def merge_reading(work: Path, keep: str, drop: str, lex: dict | None = None,
                  seen: dict[str, int] | None = None) -> int:
    """Use page `drop` (another photo of page `keep`) as a second reading:
    on each line of `keep`, a word that is not a known word gives way to the
    same word as read on the other photo, when that one is a known word.
    Known words are the Hebrew word list (`lex`, default the shipped one) and
    words read three times or more in the book (`seen`). Whole lines are
    never swapped by confidence (that changes right words into wrong ones).
    Text a person typed, or re-read on purpose (kept verses, Rashi script),
    is left as it is. Returns the words changed; records the other photo
    in the layout's 'second_reading'."""
    if lex is None:
        from . import lexicon
        lex = lexicon.load() or {}
    if seen is None:
        seen = book_words(work)
    lp = Path(work) / "layout" / f"{keep}.json"
    lay = json.loads(lp.read_text(encoding="utf-8"))
    other = json.loads((Path(work) / "layout" / f"{drop}.json").read_text(encoding="utf-8"))
    pool = [l for sg in other.get("segments", []) for l in sg.get("lines", []) if (l.get("text") or "").strip()]
    changed = 0
    for sg in lay.get("segments", []):
        if sg.get("fixed_by") or sg.get("kind") != "text" or not sg.get("lines"):
            continue
        if sg.get("text") != _joined(sg["lines"]):
            continue
        hit = False
        for l in sg["lines"]:
            t = (l.get("text") or "").strip()
            if len(t) < 4:
                continue
            best, score = None, 0.0
            for o in pool:
                sc = _line_sim(t, o["text"])
                if sc > score:
                    best, score = o, sc
            if best is None or score < 0.7:
                continue
            a, b = t.split(), best["text"].split()
            sm = SequenceMatcher(None, [_core(w) for w in a], [_core(w) for w in b], autojunk=False)
            new = list(a)
            n = 0
            for op, i1, i2, j1, j2 in sm.get_opcodes():
                if op != "replace" or i2 - i1 != j2 - j1:
                    continue
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    ca, cb = _core(a[i]), _core(b[j])
                    if ca and cb and len(ca) == len(cb) and not _known(a[i], lex, seen) and \
                            _known(b[j], lex, seen) and SequenceMatcher(None, ca, cb).ratio() >= 0.5:
                        new[i] = a[i].replace(ca, cb, 1) if ca in a[i] else b[j]   # its own punctuation kept
                        n += 1
            if n:
                l["ocr_text"] = l.get("ocr_text", t)
                l["text"] = " ".join(new)
                changed += n
                hit = True
        if hit:
            sg["text"] = _joined(sg["lines"])
    lay["second_reading"] = sorted(set(lay.get("second_reading", [])) | {other.get("image", drop + ".png")})
    lp.write_text(json.dumps(lay, ensure_ascii=False, indent=1), encoding="utf-8")
    return changed
