"""Rashi-script OCR with Dicta's DictaRashi model.

Stock tesseract (`heb`) misreads Rashi script, the semi-cursive type used
for Rashi, Tosafot and most commentaries round the Gemara and in seforim.
DictaRashi (Dicta, the Israel Center for Text Analysis, 2026) is a tesseract
LSTM model fine-tuned from `heb` on 1.34 million corrected lines from 118
books. On its 1,120-line test set it has 0.62% character error, against
2.99% for the best other public tesseract model and 2.70% for the best
frontier LLM (https://github.com/Dicta-Israel-Center-for-Text-Analysis/dicta_ocr,
https://arxiv.org/abs/2611.29760). It runs on the CPU with tesseract 5;
no GPU is needed.

The model is licensed CC BY-NC 4.0 (non-commercial; Dicta gives free
commercial licences to small businesses on request), so it is not shipped
in this repository: ensure_model() downloads it once, from a pinned commit,
checks its SHA-256 and keeps it in the user's cache folder.

Use: lines of commentary streams (and, with mode 'all', every Hebrew line)
are cropped from the page and read again one line at a time (--psm 13, as
Dicta evaluated it). All lines of a page go to ONE tesseract process through
a list file, so a full daf takes seconds. In 'auto' mode every Hebrew line
is read; commentary takes the new reading unless the old one scores clearly
better (score()), and the main text takes it only when its whole stream
votes Rashi script (a book printed in Rashi script, such as most responsa):
pointed or square type keeps the `heb` reading. On Dicta's 14 test pages
(books printed wholly in Rashi script) this took the pipeline's character
error from 42% to 6%.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from .layout import join_lines
from . import fileio

MODEL = "DictaRashi"
COMMIT = "fc3b92ca07a8703b2726a63600afc71d8ba2525d"
URL = (f"https://raw.githubusercontent.com/Dicta-Israel-Center-for-Text-Analysis/dicta_ocr/"
       f"{COMMIT}/models/{MODEL}.traineddata")
SHA256 = "2ae365e2e434fe91ec71180a13fa29cb2922abd01c651870afe704397eba5e7a"
MODES = ("auto", "all", "off")
MAIN_MARGIN = -5     # a main-text line votes Rashi when DictaRashi scores this much better
_POINTS = re.compile(r"[\u05b0-\u05bc\u05c1\u05c2\u05c7]")
MAIN_SHARE = 0.6    # share of a main stream's lines that must vote Rashi
MIXED_SHARE = 0.4   # ... and the share from which a long main stream may be a Talmud page filed as one stream
SQUARE_MIN_LINES = 40   # long lines a page needs before _square_share() judges it
SQUARE_SHARE = 0.06
TALMUD_MIN_LINES = 20   # commentary lines a page needs to count as a Talmud page
LEX_MIN_WORDS = 60      # words a main stream needs before the word list judges its type
LEX_MARGIN = 0.05       # ... and the share of known words DictaRashi's reading must gain
TALMUD_MARGIN = 5       # on such a page DictaRashi's reading wins unless the square one scores this much more


def cache_dir() -> Path:
    """Where downloaded models are kept: SEFER_OCR_CACHE (or the older
    PRESERVED_TRANSLATIONS_CACHE), else %LOCALAPPDATA% on Windows,
    ~/Library/Caches on macOS, $XDG_CACHE_HOME or ~/.cache elsewhere."""
    env = os.environ.get("SEFER_OCR_CACHE") or os.environ.get("PRESERVED_TRANSLATIONS_CACHE")
    if env:
        base = Path(env)
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "SeferOCR"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches" / "SeferOCR"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "sefer-ocr"
    return base / "tessdata"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(tessdata: str | Path | None = None) -> Path:
    """The folder holding DictaRashi.traineddata. A copy already in
    `tessdata` (e.g. --tessdata-dir) is used as it is; otherwise the model is
    downloaded once into cache_dir() and checked against its SHA-256."""
    if tessdata and (Path(tessdata) / f"{MODEL}.traineddata").exists():
        return Path(tessdata)
    d = cache_dir()
    f = d / f"{MODEL}.traineddata"
    if f.exists() and _sha(f) == SHA256:
        return d
    d.mkdir(parents=True, exist_ok=True)
    print(f"downloading the {MODEL} Rashi-script model (3 MB, CC BY-NC 4.0, Dicta) to {d}", flush=True)
    tmp = f.with_suffix(f".{os.getpid()}.part")
    with urllib.request.urlopen(URL, timeout=120) as r, open(tmp, "wb") as out:
        while chunk := r.read(1 << 20):
            out.write(chunk)
    got = _sha(tmp)
    if got != SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{MODEL} download is corrupt (sha256 {got}, expected {SHA256})")
    tmp.replace(f)
    return d


NETWORK_PROBLEM = ""   # why the model could not be downloaded in this process ("" = no problem)


def model_or_none(tessdata: str | Path | None = None) -> Path | None:
    """ensure_model(), or None when the download failed for want of a
    connection (noted in NETWORK_PROBLEM and not tried again in this
    process): the pages are then read with the local OCR alone. Any other
    failure is raised as before."""
    global NETWORK_PROBLEM
    if NETWORK_PROBLEM:
        if tessdata and (Path(tessdata) / f"{MODEL}.traineddata").exists():
            return Path(tessdata)
        f = cache_dir() / f"{MODEL}.traineddata"
        return cache_dir() if f.exists() and _sha(f) == SHA256 else None
    try:
        return ensure_model(tessdata)
    except Exception as e:  # noqa: BLE001 - only a network failure is passed over
        from . import net
        if not net.is_network_error(e):
            raise
        NETWORK_PROBLEM = f"the {MODEL} Rashi-script reader could not be downloaded ({net.describe(e)})"
        print(f"note: {NETWORK_PROBLEM}; reading with the local OCR only", file=sys.stderr, flush=True)
        return None


def _crop(im: Image.Image, bbox, body: float) -> Image.Image:
    """A line with a thin margin round it, scaled up so letter bodies are
    about 30 px high (photos of a whole daf give Rashi letters of 10-20 px,
    well under the 300 dpi scans the model was trained on)."""
    x0, y0, x1, y1 = bbox
    h = max(1, y1 - y0)
    # a thin margin: a wider one takes in the ascenders and descenders of
    # the lines above and below (Rashi script is set tight), which the model
    # then reads as letters (Dicta's 14 test pages: 0.25 of the line height
    # gave 1.4% character error on the text, 0.1 gives 0.8%, 2 px 0.68%
    # (Ideas round 8): the model was trained on tight crops)
    pad = 2
    c = im.crop((max(0, x0 - pad), max(0, y0 - pad), min(im.width, x1 + pad), min(im.height, y1 + pad))).convert("L")
    scale = min(4.0, max(1.0, 30.0 / max(body or h * 0.6, 1)))
    if scale > 1.05:
        c = c.resize((round(c.width * scale), round(c.height * scale)), Image.LANCZOS)
    return c


def _own_words(im: Image.Image, ln: dict, ws: list[dict]) -> None:
    """The line now carries the text of a line reader: its words (combine
    .words_of dicts: text, the reader's own word confidence, box in the
    line crop) replace the page reader's as the line's kept words
    (layout.keep_words), with the boxes back in page pixels."""
    if not ws or any(w.get("box") is None for w in ws):
        return
    x0, y0, x1, y1 = ln["bbox"]
    body = ln.get("body", 0)
    scale = min(4.0, max(1.0, 30.0 / max(body or max(1, y1 - y0) * 0.6, 1)))   # as _crop
    if scale <= 1.05:
        scale = 1.0
    ox = max(0, x0 - 2)
    ln["_w0"] = [[w["s"], int(round(ox + w["box"][0] / scale)), int(round(ox + w["box"][2] / scale)),
                  int(round(w["wc"]))] for w in ws]
    ln["_wr"] = True


# tesseract processes one call of read_lines() may start; None: up to 4.
# extract's page pool sets it to 1 in its workers, so pools do not multiply.
LINE_WORKERS: int | None = None


def _read_raw(im: Image.Image, lines: list[dict], model_dir: Path | str | None, workers: int | None = None,
              model: str = MODEL) -> list[list]:
    """Each line's words as the model read them (lexicon.parse_hocr: word
    confidence and every letter's alternatives), before any correction.
    Every line is a page of its own to tesseract, so a line reads the same
    whichever other lines are sent with it."""
    if not lines:
        return []
    from . import lexicon
    from .fileio import save_png
    workers = workers or LINE_WORKERS or max(1, min(4, (os.cpu_count() or 2)))
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, ln in enumerate(lines):
            p = Path(d) / f"l{i:05d}.png"
            save_png(_crop(im, ln["bbox"], ln.get("body", 0)), p, temp=True)
            paths.append(p)
        chunks = [list(range(k, len(paths), workers)) for k in range(workers)]
        chunks = [c for c in chunks if c]
        res: dict[int, list] = {}

        def run(ci: int, idx: list[int]):
            lst = Path(d) / f"list{ci}.txt"
            lst.write_text("\n".join(str(paths[i]) for i in idx) + "\n", encoding="utf-8")
            env = dict(os.environ, OMP_THREAD_LIMIT="1")
            # hOCR with each letter's alternatives (lstm_choice_mode=2):
            # the same text and confidences as plain output, in the same
            # time, plus the second choices lexicon.fix_word() needs
            tess = ["--tessdata-dir", str(model_dir)] if model_dir else []
            out = fileio.run(["tesseract", str(lst), "-", "--psm", "13", *tess,
                                  "-l", model, "-c", "lstm_choice_mode=2", "-c", "tessedit_create_hocr=1",
                                  "-c", "hocr_char_boxes=1", "-c", "tessedit_create_txt=0"],
                                 capture_output=True, text=True, env=env, timeout=1800, encoding="utf-8", errors="replace").stdout
            pages = lexicon.parse_hocr(out)
            for k, i in enumerate(idx):
                res[i] = pages[k] if k < len(pages) else []

        with ThreadPoolExecutor(len(chunks)) as ex:
            list(ex.map(lambda a: run(*a), enumerate(chunks)))
    return [res[i] for i in range(len(lines))]


def _finish(words: list[list], lexicon_fix: bool = True, words_out: list | None = None) -> list[tuple[str, float]]:
    """(text, mean word confidence) of each line read by _read_raw, with
    the page's note numbers read by their sequence and words corrected from
    the word list (lexicon.py) unless lexicon_fix is False."""
    from . import lexicon
    lex = lexicon.load() if lexicon_fix else None
    if lexicon_fix:
        lexicon.fix_markers(words)
    if words_out is not None:   # each line's words, for combine.merge()
        from . import combine
        words_out += [combine.words_of(w, lex, lexicon.fix_word) for w in words]
    return [lexicon.line_text(w, lex) for w in words]


def read_lines(im: Image.Image, lines: list[dict], model_dir: Path | str | None, workers: int | None = None,
               lexicon_fix: bool = True, model: str = MODEL,
               words_out: list | None = None) -> list[tuple[str, float]]:
    """(text, mean word confidence) for each line dict (bbox, body) of the
    page image, read with MODEL (DictaRashi) one line at a time; words not in the
    Hebrew word list are corrected from the model's second choices
    (lexicon.py) unless lexicon_fix is False."""
    if not lines:
        return []
    return _finish(_read_raw(im, lines, model_dir, workers, model), lexicon_fix, words_out)


_PLAIN = re.compile(r"[\u05d0-\u05ea'\"\u05f3\u05f4.,:;()\[\]\-]")


def _pointed(text: str) -> bool:
    """Vowel points: pointed square type (Chumash, siddur, a quoted verse).
    Rashi script is printed without them; a stray mark or two from noise
    is not enough."""
    n = len(_POINTS.findall(text))
    return n >= 3 and n >= 0.25 * len(re.findall("[\u05d0-\u05ea]", text))


def score(text: str, conf: float) -> float:
    """How much to trust a reading of a line of Hebrew: tesseract's
    confidence, cut down by the share of characters that cannot be in a
    line of Rashi (digits, Latin, '₪'...): `heb` reads Rashi-script
    aleph and shin as '6' and '5' and is often sure of it."""
    # vowel points and cantillation are not junk: they sit on letters
    ch = [c for c in text if not c.isspace() and not "\u0591" <= c <= "\u05c7"]
    if not ch:
        return 0.0
    junk = sum(1 for c in ch if not _PLAIN.match(c)) / len(ch)
    return conf * max(0.0, 1 - 3 * junk)


def fix_mirrored_brackets(text: str) -> str:
    """Tesseract sometimes returns the brackets of a right-to-left line
    mirrored, ')יומא דף ב(' for '(יומא דף ב)'. Mirror them only when the
    brackets then balance better (the same rule as the ShuirimTranslator
    extractor)."""
    def bad(t: str) -> int:
        v = depth = 0
        for ch in t:
            if ch in "([":
                depth += 1
            elif ch in ")]":
                if depth == 0:
                    v += 1
                else:
                    depth -= 1
        return v + depth
    swapped = text.translate(str.maketrans("()[]", ")(]["))
    return swapped if bad(swapped) < bad(text) else text


def _square_share(lines: list[dict], got: list) -> bool:
    """Is some of the page square type, whatever stream it was filed under?
    When the stream finder files Rashi and Tosafot under the main stream,
    the main stream votes Rashi script and the Gemara column with it. The
    share of long lines whose page-wide square reading scores clearly
    better than DictaRashi's: 6-26% on the 30 Vilna pages, 0-3% on Dicta's
    14 pages printed wholly in Rashi script (pages of 40+ long lines)."""
    long = [(ln, g) for ln, g in zip(lines, got) if len(ln.get("text", "")) >= 20]
    if len(long) < SQUARE_MIN_LINES:
        return False
    k = sum(score(ln.get("text", ""), ln.get("conf", 0)) >= score(*g) + 10 for ln, g in long)
    return k >= SQUARE_SHARE * len(long)


def _talmud_page(lines: list[dict], got: list, side: dict) -> bool:
    """A page of the classic layout: commentary streams, most of whose lines
    DictaRashi reads at least as well as the page's square-type reading
    (Rashi and Tosafot round a Gemara column)."""
    com = [(ln, g) for ln, g in zip(lines, got) if side[id(ln)] and g[0]]
    if len(com) < TALMUD_MIN_LINES:
        return False
    k = sum(score(t, c) + 10 >= score(ln.get("text", ""), ln.get("conf", 0)) for ln, (t, c) in com)
    return k >= 0.5 * len(com)


def apply(im: Image.Image, segments: list[dict], streams: list[dict], mode: str = "auto",
          tessdata: str | Path | None = None, square: str | None = None) -> int:
    """Re-read lines with DictaRashi and update the segments' line and
    segment texts in place. mode 'auto': lines of commentary streams (any
    stream below the main text: Rashi, Tosafot, margin notes), and of main
    streams most of whose lines the model reads clearly better (books
    printed wholly in Rashi script), taken unless the old reading scores clearly
    better (score()); 'all': every line of
    every source-text segment, always taken. Returns the lines changed."""
    if mode == "off":
        return 0
    level = {st["id"]: st["level"] for st in streams}
    todo = [sg for sg in segments if sg["kind"] == "text" and sg.get("lines")]
    lines = [ln for sg in todo for ln in sg["lines"]]
    side = {id(ln): level.get(sg.get("stream"), 0) >= 1 for sg in todo for ln in sg["lines"]}
    if not lines:
        return 0
    model = model_or_none(tessdata)
    if model is None and NETWORK_PROBLEM:   # could not be downloaded: the page keeps its `heb` reading
        return 0
    # A page that is square type throughout is read by the model only to
    # vote, and the reading is then thrown away: read just enough lines to
    # settle the vote (_vote_sample), the rest only if it is not settled.
    raw: dict = {}
    sample = _vote_sample(todo, level) if mode == "auto" and SKIP_UNUSED else None
    if sample is not None:
        from . import lexicon
        if sample:
            lex = lexicon.load()
            for ln, w in zip(sample, _read_raw(im, sample, model)):
                raw[id(ln)] = w
            reading = {i: lexicon.line_text(w, lex) for i, w in raw.items()}
        else:
            reading = {}
        if _vote_settled(todo, reading):
            for sg in todo:
                sg["text"] = join_lines(ln["text"] for ln in sg["lines"] if ln["text"])
            return 0
    dwords: list = []
    if raw:
        rest = [ln for ln in lines if id(ln) not in raw]
        for ln, w in zip(rest, _read_raw(im, rest, model)):
            raw[id(ln)] = w
        got = _finish([raw[id(ln)] for ln in lines], words_out=dwords)
    else:
        got = read_lines(im, lines, model, words_out=dwords)
    # The main text is set in Rashi script only in some books (responsa,
    # many acharonim): a main-text stream counts as Rashi script when the
    # model reads most of its lines clearly better than `heb` (square type
    # read by `heb` scores high; Rashi read by `heb` is junk). Line by line
    # the choice is noisy: pointed verses and short heads in square type
    # sometimes score higher read as Rashi, and come out worse.
    reading = {id(ln): r for ln, r in zip(lines, got)}
    votes: dict = {}
    for sg in todo:
        if level.get(sg.get("stream"), 0) >= 1:
            continue
        v = votes.setdefault(sg.get("stream"), [0, 0])
        for ln in sg["lines"]:
            text, conf = reading[id(ln)]
            # vowel points: pointed square type (Chumash, siddur); Rashi
            # script is printed without them
            pointed = _pointed(ln.get("text", ""))
            v[0] += not pointed and score(text, conf) >= score(ln.get("text", ""), ln.get("conf", 0)) + MAIN_MARGIN
            v[1] += 1
    rashi_main = {st for st, (k, n) in votes.items() if n >= 3 and k >= MAIN_SHARE * n}
    for sg in todo:
        if level.get(sg.get("stream"), 0) < 1 and sg.get("stream") in rashi_main:
            for ln in sg["lines"]:
                side[id(ln)] = True
    # (a book printed wholly in Rashi script, its main text included, keeps
    # the rule below: Dicta's 14 test pages lose with the Talmud rule)
    square_main = any(n >= 3 and st not in rashi_main for st, (k, n) in votes.items()) or _square_share(lines, got)
    if mode == "auto" and square and square_main and _talmud_page(lines, got, side):
        return _apply_talmud(im, todo, lines, got, dwords, square, tessdata)
    # A Talmud page whose streams were not found is one main stream of both
    # types, and its vote falls near MAIN_SHARE by chance (Berakhot 40a of
    # the Vilna set: 60.6% of its lines, 58% once its margin references are
    # lines of their own): then nothing was read as Rashi script. A long
    # main stream of which MIXED_SHARE votes Rashi goes the Talmud page's
    # way as well, line by line with both models, when its lines pass the
    # same test. Only on a page read in full (no sample: the square reading
    # has too many unknown words to be square type throughout).
    if mode == "auto" and square and sample is None:
        mixed = {st for st, (k, n) in votes.items() if st not in rashi_main and n >= SQUARE_MIN_LINES
                 and k >= MIXED_SHARE * n}
        if mixed:
            both = dict(side)
            for sg in todo:
                if level.get(sg.get("stream"), 0) < 1 and sg.get("stream") in mixed:
                    for ln in sg["lines"]:
                        both[id(ln)] = True
            if _talmud_page(lines, got, both):
                return _apply_talmud(im, todo, lines, got, dwords, square, tessdata)
    forced = _lexicon_vote(todo, level, rashi_main, reading, side) if mode == "auto" else set()
    changed = 0
    dwords += [None] * (len(lines) - len(dwords))
    for ln, (text, conf), dw in zip(lines, got, dwords):
        if not text:
            continue
        new, old = score(text, conf), score(ln.get("text", ""), ln.get("conf", 0))
        # in Rashi-script text the model's reading wins unless the old one
        # is clearly better; other main text keeps the `heb` reading, and so
        # does a pointed line (a verse quoted in square type)
        if mode == "all" or id(ln) in forced or (side[id(ln)] and new + 10 >= old and not _pointed(ln.get("text", ""))):
            ln["text"], ln["conf"], ln["ocr"] = fix_mirrored_brackets(text), round(conf, 1), MODEL
            _own_words(im, ln, dw)
            changed += 1
    for sg in todo:
        sg["text"] = join_lines(ln["text"] for ln in sg["lines"] if ln["text"])
    return changed


SKIP_UNUSED = os.environ.get("SEFER_OCR_RASHI_SAMPLE", "1") != "0"   # 0: read every line always


def _main_streams(todo: list[dict]) -> dict:
    """stream id -> its lines, for the segments given (all main text)."""
    out: dict = {}
    for sg in todo:
        out.setdefault(sg.get("stream"), []).extend(sg["lines"])
    return out


def _vote_sample(todo: list[dict], level: dict) -> list[dict] | None:
    """The lines DictaRashi must read to settle the main-text vote of
    apply(), for a page whose reading is then certainly not used; None when
    every line must be read as before. The result of apply() is the same
    either way, because on such a page:

    * there is no commentary stream, so no line starts on the Rashi side
      and the page cannot be a Talmud page (_talmud_page counts only lines
      on that side);
    * the word-list vote (_lexicon_vote) cannot pass for any stream: it has
      under LEX_MIN_WORDS words, or its square reading already has so many
      known words that no reading can have LEX_MARGIN more (a share is at
      most 1);
    * a main stream votes Rashi when MAIN_SHARE of ALL its lines vote so,
      and pointed lines never do. Once enough unpointed lines are read that
      the rest could not lift the count to that share, the stream is known
      to be square type (_vote_settled) and no line of it takes the model's
      reading. Each line's vote uses only the score of its own reading,
      which does not depend on the other lines read with it.

    The sample is a few lines more than the fewest that can settle it, so
    one or two stray votes do not force the full reading."""
    if any(level.get(sg.get("stream"), 0) >= 1 for sg in todo):
        return None
    from . import lexicon
    lex = lexicon.load()
    sample: list[dict] = []
    for st, lns in _main_streams(todo).items():
        plain = [ln for ln in lns if not _pointed(ln.get("text", ""))]
        if lex is not None:
            sq, n = _known_share([ln.get("text", "") for ln in plain], lex)
            if n >= LEX_MIN_WORDS and not sq + LEX_MARGIN > 1.0:
                return None
        n = len(lns)
        if n < 3:
            continue
        need = len(plain) - MAIN_SHARE * n     # more than this many must be read
        if need < 0:
            continue
        m = min(len(plain), int(need) + 1 + max(2, n // 20))
        # spread over the stream, so a part set in another type is seen
        sample += [plain[(2 * k + 1) * len(plain) // (2 * m)] for k in range(m)]
    return sample


def _vote_settled(todo: list[dict], reading: dict) -> bool:
    """With the lines in READING (line id -> (text, conf)) read, can no main
    stream reach the Rashi vote any more, whatever the other lines say?"""
    for st, lns in _main_streams(todo).items():
        n = len(lns)
        if n < 3:
            continue
        yes = unread = 0
        for ln in lns:
            if _pointed(ln.get("text", "")):
                continue
            if id(ln) not in reading:
                unread += 1
                continue
            text, conf = reading[id(ln)]
            yes += score(text, conf) >= score(ln.get("text", ""), ln.get("conf", 0)) + MAIN_MARGIN
        if yes + unread >= MAIN_SHARE * n:
            return False
    return True


def _known_share(texts, lex) -> tuple[float, int]:
    from . import lexicon
    ws = [w for t in texts for w in re.findall("[\u05d0-\u05ea]{2,}", t)]
    return sum(lex.get(w, 0) >= lexicon.MIN_COUNT for w in ws) / max(1, len(ws)), len(ws)


def _lexicon_vote(todo: list[dict], level: dict, rashi_main: set, reading: dict, side: dict) -> set:
    """A second vote for main streams that the score vote left in square
    type: a stream whose DictaRashi reading has clearly more words of the
    word list than its square reading is Rashi script (a page of the Levush,
    1818, whose Rashi type the square model reads into plausible-looking
    letters: 82% of the words known, against 90% read by DictaRashi).
    Pointed lines do not vote. Such a stream takes DictaRashi's reading of
    every unpointed line (line by line the square reading of Rashi type
    often scores higher). Returns those lines' ids. Not used on Talmud
    pages (_apply_talmud reads every line with both models)."""
    from . import lexicon
    lex = lexicon.load()
    forced: set = set()
    if lex is None:
        return forced
    streams: dict = {}
    for sg in todo:
        if level.get(sg.get("stream"), 0) < 1 and sg.get("stream") not in rashi_main:
            streams.setdefault(sg.get("stream"), []).extend(
                ln for ln in sg["lines"] if not _pointed(ln.get("text", "")))
    for st, lns in streams.items():
        sq, n = _known_share([ln.get("text", "") for ln in lns], lex)
        dr, _ = _known_share([reading[id(ln)][0] for ln in lns], lex)
        if n >= LEX_MIN_WORDS and dr >= sq + LEX_MARGIN:
            for ln in lns:
                side[id(ln)] = True
                forced.add(id(ln))
    return forced


def _apply_talmud(im: Image.Image, todo: list[dict], lines: list[dict], got: list, dwords: list,
                  square: str, tessdata: str | Path | None) -> int:
    """A Talmud page (_talmud_page): every line read twice, one line at a
    time, with DictaRashi and with the square-type model (SQUARE), and the
    two readings merged word by word (combine.py): DictaRashi's words,
    with the square model's put in where they are likely better. The
    stream a line was filed under does not decide: Tosafot running below
    the Gemara is often filed as main text, a Gemara line beside Rashi as
    commentary. A line read alone also does better than the page-wide
    square reading (Vilna Shas, 30 dapim: 3.6% -> 3.3% character error on
    the Gemara), and DictaRashi reads the Vilna Gemara's square type well
    too. When only one model reads anything, or the words cannot be
    merged, the better scoring line is kept (DictaRashi's unless the other
    scores TALMUD_MARGIN more). Pointed lines (a verse in square type) keep
    their reading."""
    from . import combine, lexicon
    lex = lexicon.load()
    vwords: list = []
    alt = read_lines(im, lines, tessdata, model=square, words_out=vwords)
    changed = 0
    for ln, (text, conf), (t2, c2), dw, vw in zip(lines, got, alt, dwords, vwords):
        if _pointed(ln.get("text", "")) or not (text or t2):
            continue
        diff = score(text, conf) - score(t2, c2)
        if text and t2 and dw and vw:
            mw: list = []
            merged, _ = combine.merge(dw, vw, diff, ln.get("text", ""), lex, fix_mirrored_brackets, mw)
            ln["text"], ln["conf"], ln["ocr"] = merged, round(conf, 1), MODEL
            _own_words(im, ln, mw)
        elif text and diff + TALMUD_MARGIN >= 0:
            ln["text"], ln["conf"], ln["ocr"] = fix_mirrored_brackets(text), round(conf, 1), MODEL
            _own_words(im, ln, dw)
        else:
            ln["text"], ln["conf"] = fix_mirrored_brackets(t2), round(c2, 1)
            ln.pop("ocr", None)
            _own_words(im, ln, vw)
        changed += 1
    for sg in todo:
        sg["text"] = join_lines(ln["text"] for ln in sg["lines"] if ln["text"])
    return changed
