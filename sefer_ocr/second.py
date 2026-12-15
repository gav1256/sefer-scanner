"""A second opinion on doubtful lines from a reader that is not Tesseract:
HeOCR's heocr-reader-print (a CNN + transformer + CTC line reader, 15.3M
parameters, an int8 ONNX file of 16.6 MB, Apache-2.0; square and Rashi
script, with and without niqqud), run on the CPU with onnxruntime.

Every reader the engine has otherwise (heb_rivok, DictaRashi, a book's tuned
reader) is a Tesseract LSTM, so their misreadings go together. This one was
trained apart from them and errs elsewhere: on synthetic pages worn to phone
quality it reads over half of the words the engine got wrong, in every kind
of type (audit/line-readers-results.md, December 2026).

Off by default (read_book(second="heocr"), --second-reader heocr). When on,
after a book's pages are read:

1. doubtful(): only lines the engine itself is unsure of are read again, a
   line read with low confidence, holding a word that is not in the word
   list (lexicon.py), or holding a word the engine doubts (doubt.py);
2. the line's crop is read by the second reader;
3. merge(): the two readings are cut into matching stretches of whole words
   (combine._regions, on the letters without their marks) and, where they
   differ in letters, the second reader's words are taken only when
   - it is sure of their letters and the word list knows more of them than
     of the engine's; or
   - the engine read the line badly and the second reader is very sure; or
   - both are words, the second reader is all but certain, and its word is
     at least as common.
   Everything else stays as the engine read it: stretches with digits or
   Latin letters, punctuation, and every word both agree on. A stretch
   taken comes with the second reader's own points. A last gate
   (keep_take) holds back takes of the kinds that were found to be wrong:
   words that drop text of the engine's, and the second reader's own
   letter slips (ב read כ, ת read ק) towards a rarer word.

A line changed keeps the engine's own text in "ocr_text" and gets
"second": the number of stretches taken (0: looked at, nothing taken), so a
later run does not read it again. Text a person typed (fixed_by) is never
touched.

The model is not in the package. ensure_model() takes, in order: the file
named by SEFER_OCR_SECOND_MODEL, the copy in the user cache, the copy an
installed `heocr` package carries, and otherwise downloads that one file
(about 15 MB of the heocr 0.4.15 wheel on PyPI, by HTTP range requests) into
the cache; each is checked against the model's SHA-256. onnxruntime is an
optional dependency (pip install sefer-ocr[second]).
"""
from __future__ import annotations

import io
import json
import os
import re
import urllib.request
import zipfile
from pathlib import Path

from . import fileio, lexicon
from .combine import _regions
from .layout import join_lines, line_words

NAME = "heocr_lines_print.onnx"       # heocr-reader-print v1.1 (int8), Apache-2.0, HeOCR
SHA256 = "5575f751902fc9095c83d5ea8aaff2692ae770585e180a789f901690e8b9796d"
WHEEL = ("https://files.pythonhosted.org/packages/b8/6e/14441e51c66a0f5372c7c5be5f149a322632672907fd8f2357218e19c228/"
         "heocr-0.4.15-py3-none-any.whl")
MEMBER = "heocr/models_data/" + NAME
MODES = ("off", "heocr")

LOW_CONF = 85.0      # an engine line read less surely than this is doubtful
BAD_CONF = 70.0      # ... and under this its words give way to sure words of the second reader
WORD_DOUBT = 5       # a word with this much doubt (doubt.py, 0-100: about 1 chance in 20 of being wrong)
                     # makes its line doubtful
WORD_CONF = 60       # ... or, in a layout whose words have no doubt yet, one read less surely than this
WORD_LEVEL = True    # use the engine's per-word confidences (layout "words") where a line has them
SURE = 0.90          # the second reader's least sure letter in the words it offers (0-1)
VERY_SURE = 0.97     # ... when the word list does not speak for them
TIE = 0.99           # ... and when both readings are words: then the commoner word, if it is this sure
MARGIN_X, MARGIN_Y = 0.15, 0.05   # of the line's height, round the engine's box (the model's own crops)
MAX_WIDTH = 2048

_HEB = re.compile("[א-ת]+")
_MARKS = re.compile("[֑-ׇ]")
_LTR = re.compile(r"[0-9A-Za-z](?:[0-9A-Za-z.,:/\-]*[0-9A-Za-z])?")
_MIRROR = str.maketrans("()[]{}<>", ")(][}{><")
_ABBREV = re.compile("[\"'׳״“”]")


def available() -> bool:
    """True when onnxruntime and numpy can be imported."""
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


# ------------------------------------------------------------------ the model
class _Ranged(io.RawIOBase):
    """A file on a web server read by HTTP range requests, so zipfile can
    take one member out of a large archive without fetching the rest."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=120) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            if r.status != 206:
                raise OSError("the server does not answer range requests")
            data = r.read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def _fetch(out: Path) -> None:
    """The model file out of the heocr wheel on PyPI, written to OUT."""
    try:
        src = io.BufferedReader(_Ranged(WHEEL), buffer_size=1 << 21)
        with zipfile.ZipFile(src) as z, z.open(MEMBER) as m, open(out, "wb") as f:
            while chunk := m.read(1 << 20):
                f.write(chunk)
        return
    except (OSError, KeyError, zipfile.BadZipFile, TypeError, ValueError):
        pass   # no range requests here: take the whole wheel (96 MB), keep the one file
    whole = out.with_suffix(".whl.part")
    try:
        with urllib.request.urlopen(WHEEL, timeout=600) as r, open(whole, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        with zipfile.ZipFile(whole) as z, z.open(MEMBER) as m, open(out, "wb") as f:
            while chunk := m.read(1 << 20):
                f.write(chunk)
    finally:
        whole.unlink(missing_ok=True)


def _cache() -> Path:
    from . import rashi
    return rashi.cache_dir().parent / "second"


def ensure_model() -> Path:
    """The model file, checked against its SHA-256: $SEFER_OCR_SECOND_MODEL,
    the user cache, an installed heocr package's copy, else downloaded once
    into the cache (see the module text)."""
    from .rashi import _sha
    env = os.environ.get("SEFER_OCR_SECOND_MODEL")
    if env:
        if _sha(Path(env)) != SHA256:
            raise RuntimeError(f"{env} is not heocr-reader-print v1.1 (its sha256 differs)")
        return Path(env)
    f = _cache() / NAME
    if f.exists() and _sha(f) == SHA256:
        return f
    try:
        import importlib.util
        spec = importlib.util.find_spec("heocr")
        own = Path(spec.origin).parent / "models_data" / NAME if spec and spec.origin else None
        if own and own.exists() and _sha(own) == SHA256:
            return own
    except (ImportError, ValueError):
        pass
    f.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading the second line reader heocr-reader-print (16 MB, Apache-2.0, HeOCR) to {f.parent}", flush=True)
    tmp = f.with_suffix(f".{os.getpid()}.part")
    try:
        _fetch(tmp)
        got = _sha(tmp)
        if got != SHA256:
            raise RuntimeError(f"{NAME} download is corrupt (sha256 {got}, expected {SHA256})")
        tmp.replace(f)
    finally:
        tmp.unlink(missing_ok=True)
    return f


# ----------------------------------------------------------------- the reader
def to_logical(chars: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """The model writes a line as it looks, left to right. Hebrew reading
    order: the whole line turned round, brackets mirrored, and each run of
    digits or Latin letters turned back."""
    out = [(c.translate(_MIRROR), p) for c, p in reversed(chars)]
    text = "".join(c for c, _ in out)
    for m in _LTR.finditer(text):
        out[m.start():m.end()] = [(c.translate(_MIRROR), p) for c, p in reversed(out[m.start():m.end()])]
    return out


class Reader:
    """heocr-reader-print on onnxruntime (CPU). read(crop) -> the line's
    words in reading order, [{"s": text, "p": its least sure letter 0-1}]
    (letters: the points and accents on them are not counted)."""

    def __init__(self, model: Path | str | None = None, threads: int | None = None):
        import numpy as np
        import onnxruntime as ort
        self.np = np
        opts = ort.SessionOptions()
        # one core by default, so a long pass leaves the computer free for other
        # programs; SEFER_OCR_SECOND_THREADS (or threads=) asks for more
        try:
            env = int(os.environ.get("SEFER_OCR_SECOND_THREADS") or 0)
        except ValueError:
            env = 0
        opts.intra_op_num_threads = max(1, min(8, threads or env or 1))
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model or ensure_model()), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.alphabet = json.loads(meta["heocr.crnn.alphabet"])
        self.height = int(meta.get("heocr.crnn.height", 48))
        self.input = self.session.get_inputs()[0].name

    def read(self, crop) -> list[dict]:
        from PIL import Image
        np = self.np
        if crop.width < 2 or crop.height < 2:
            return []
        w = (crop.width * self.height + crop.height - 1) // crop.height
        w = min(MAX_WIDTH, max(4, (w + 3) // 4 * 4))
        a = 1.0 - np.asarray(crop.convert("L").resize((w, self.height), Image.BILINEAR), dtype=np.float32) / 255.0
        logits = self.session.run(None, {self.input: a[None, None]})[0][0]
        tok = logits.argmax(-1)
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p = (p / p.sum(-1, keepdims=True)).max(-1)
        chars: list[tuple[str, float]] = []
        prev = 0
        for f, t in enumerate(tok):
            if t and t != prev:
                chars.append((self.alphabet[t - 1].replace("ֺ", "ֹ"), float(p[f])))
            elif t:
                chars[-1] = (chars[-1][0], max(chars[-1][1], float(p[f])))
            prev = t
        words, cur = [], []
        for c, q in to_logical(chars) + [(" ", 1.0)]:
            if c == " ":
                if cur:
                    # how sure of the letters: the marks on them (niqqud, te'amim) are a matter of their own
                    base = [y for x, y in cur if not _MARKS.match(x)] or [y for _, y in cur]
                    words.append({"s": "".join(x for x, _ in cur), "p": min(base)})
                cur = []
            else:
                cur.append((c, q))
        return words

    def read_line(self, im, bbox) -> list[dict]:
        x0, y0, x1, y1 = bbox
        h = max(1, y1 - y0)
        return self.read(im.crop((max(0, round(x0 - MARGIN_X * h)), max(0, round(y0 - MARGIN_Y * h)),
                                  min(im.width, round(x1 + MARGIN_X * h)), min(im.height, round(y1 + MARGIN_Y * h)))))


# ------------------------------------------------------------------ the merge
def _letters(t: str) -> str:
    return " ".join(_HEB.findall(_MARKS.sub("", t)))


def _unknown(t: str, lex: dict) -> int:
    """Words of T (not abbreviations) that the word list does not hold."""
    n = 0
    for tok in t.split():
        if _ABBREV.search(tok):
            continue
        n += sum(1 for w in _HEB.findall(_MARKS.sub("", tok)) if len(w) > 1 and lex.get(w, 0) < lexicon.MIN_COUNT)
    return n


def _rarest(t: str, lex: dict) -> int:
    """How often the word list saw the rarest word of T."""
    f = [lex.get(w, 0) for tok in t.split() if not _ABBREV.search(tok) for w in _HEB.findall(_MARKS.sub("", tok))]
    return min(f) if f else 0


def doubtful(line: dict, lex: dict | None) -> bool:
    """A line worth a second reading: Hebrew, and read with low confidence
    or holding a word the word list does not know."""
    t = line.get("text") or ""
    if not _HEB.search(t):
        return False
    if (line.get("conf") if line.get("conf") is not None else 100.0) < LOW_CONF:
        return True
    # one word read unsurely in a line read well (the line's confidence is
    # the mean of its words, and a long line hides one bad word)
    # (round 8, every line read once and the triggers compared on the same readings: the trained
    # doubt at 5 finds a few more lines worth it than confidence under 60 did, on Dicta's Rashi
    # pages, the Vilna pages and worn synthetic ones alike)
    if WORD_LEVEL:
        for w in line.get("words") or []:
            if len(w) > 4 and w[4] is not None:
                if w[4] >= WORD_DOUBT:
                    return True
            elif w[3] is not None and w[3] < WORD_CONF:
                return True
    return bool(lex) and _unknown(t, lex) > 0


def stretches(text: str, conf: float, words: list[dict], lex: dict | None,
              wconf: list | None = None) -> list[dict]:
    """The engine's line TEXT against the second reader's WORDS, cut into
    matching stretches of whole words, in order. Each {"x": the engine's
    words, "y": the second reader's, "differ": their letters differ and the
    second reader has some, and for those: "conf" (the engine's least sure
    word of the stretch, or the line's), "sure" and "mean" (the second
    reader's least sure letter of its words, and the mean over the words),
    "ux", "uy" (words the list does not know), "same_n", "plain" (no
    digits or Latin letters), "rule": "better", "bad", "tie" or None, which
    of the three reasons of the module text speaks for taking y}."""
    line_conf = conf
    if wconf is not None and len(wconf) != len(text.split()):
        wconf = None
    # aligned on the letters alone (marks off), so that a line pointed
    # differently by the two readers still pairs word with word
    ta = text.split()
    tb = [w["s"] for w in words]
    a = " ".join(_MARKS.sub("", t) or "\u05be" for t in ta)
    b = " ".join(_MARKS.sub("", t) or "\u05be" for t in tb)
    out, ai, vi = [], 0, 0
    for sx, sy in _regions(a, b):
        nx, ny = len(sx.split()), len(sy.split())
        x, y, ws = " ".join(ta[ai:ai + nx]), " ".join(tb[vi:vi + ny]), words[vi:vi + ny]
        if wconf is not None:
            own = [c for c in wconf[ai:ai + nx] if c is not None]
            conf = min(line_conf, min(own)) if own else line_conf
        st = {"x": x, "y": y, "at": ai, "differ": False, "rule": None}
        ai += nx
        vi += ny
        lx, ly = _letters(x), _letters(y)
        if lx != ly and ly and ws:
            sure = min(w["p"] for w in ws)
            ux, uy = _unknown(x, lex), _unknown(y, lex)
            plain = not re.search(r"[0-9A-Za-z]", x + y)
            same_n = len(lx.split()) == len(ly.split())
            better = uy < ux and sure >= SURE and (same_n or conf < LOW_CONF)
            bad = conf < BAD_CONF and uy <= ux and sure >= VERY_SURE
            tie = same_n and uy <= ux and sure >= TIE and _rarest(y, lex) >= _rarest(x, lex)
            st.update(differ=True, conf=conf, line_conf=line_conf, sure=sure, mean=sum(w["p"] for w in ws) / len(ws),
                      ux=ux, uy=uy, same_n=same_n, plain=plain,
                      rule=None if not plain else "better" if better else "bad" if bad else "tie" if tie else None)
        out.append(st)
    return out


def merge(text: str, conf: float, words: list[dict], lex: dict | None,
          wconf: list | None = None, gate=None) -> tuple[str, int]:
    """(text, stretches taken): the engine's line TEXT (read with CONF,
    0-100) with the second reader's WORDS put in where it is the one to
    believe (the module text says when). WCONF: the engine's confidence in
    each word of TEXT (None where not known); a stretch is then judged by
    its own least sure word, not by the whole line. GATE: asked about each
    stretch the rules would take (a stretches() dict), False keeps the
    engine's words; default: keep_take."""
    if not words or not lex:
        return text, 0
    gate = keep_take if gate is None else gate
    out, taken = [], 0
    for st in stretches(text, conf, words, lex, wconf):
        x = st["x"]
        if st["rule"] and gate(st, lex):
            x = st["y"]
            taken += 1
        if x:
            out.append(x)
    return " ".join(out), taken


# letters the second reader itself puts for another (its own confusions, not the engine's):
# worn pages with truth, a take whose only gain was one of these and whose word was no
# commoner than the engine's: 4 right, 27 wrong (בהמה read כהמה, התם read הקם)
OWN_SLIPS = {("ב", "כ"), ("ת", "ק")}
LOST_LETTERS = 3     # a take may not drop this many letters of the engine's stretch
LOST_WORDS = 2       # ... nor this many of its words


def keep_take(st: dict, lex: dict | None) -> bool:
    """The gate on a stretch the rules would take (round 9; measured on
    Dicta's Rashi pages, the Vilna pages and worn synthetic pages, every
    line read once and the same merge scored with and without). False:
    * the second reader's words drop text: two words fewer, or three
      letters fewer, than the engine's. It reads a line from one crop and
      at times loses a piece of it (a line of ten words answered by one);
      what the engine read there stays. (Worn pages: 0 right, 3 wrong;
      Vilna: the words dropped are on the page.)
    * the two differ by a letter the second reader is known to slip on
      (OWN_SLIPS) and its word is no commoner than the engine's.
    A learned gate (a logistic rule over 22 features of the stretch, held
    out by page) was tried in its place: it cut 22 of Vilna's 38 wrong
    takes for 14 right ones, and on worn pages 5 wrong for 40 right. Not kept."""
    x, y = st["x"], st["y"]
    lx, ly = _letters(x), _letters(y)
    if len(y.split()) <= len(x.split()) - LOST_WORDS \
            or len(ly.replace(" ", "")) <= len(lx.replace(" ", "")) - LOST_LETTERS:
        return False
    if len(lx) == len(ly) and any(p in OWN_SLIPS for p in zip(lx, ly) if p[0] != p[1]) \
            and _rarest(y, lex) <= _rarest(x, lex):
        return False
    return True


def apply_layout(lp: Path, reader: Reader, lex: dict | None, pages: Path | None = None) -> tuple[int, int]:
    """Read the doubtful lines of one layout again and merge. Returns
    (lines read, lines changed); the layout is rewritten when a line was read."""
    from PIL import Image
    lay = json.loads(lp.read_text(encoding="utf-8"))
    if lay.get("extractor") != 3 or lay.get("error"):
        return 0, 0
    im = None
    read = changed = 0
    for s in lay["segments"]:
        if s.get("fixed_by") or s.get("kind") == "keep":
            continue
        hit = False
        for ln in s.get("lines", []):
            if "second" in ln or not doubtful(ln, lex):
                continue
            if im is None:
                im = Image.open((pages or lp.parent.parent / "pages") / lay["image"]).convert("L")
            read += 1
            lw = line_words(ln) if WORD_LEVEL else None
            t, n = merge(ln["text"], ln.get("conf") if ln.get("conf") is not None else 100.0,
                         reader.read_line(im, ln["bbox"]), lex, [w["conf"] for w in lw] if lw else None)
            ln["second"] = n
            if n and t != ln["text"]:
                ln.setdefault("ocr_text", ln["text"])
                ln["text"], hit = t, True
                changed += 1
        if hit:
            s["text"] = join_lines(ln["text"] for ln in s["lines"] if ln["text"])
    if read:
        fileio.write_json(lp, lay)
    return read, changed


def apply_layouts(layouts: list[Path], mode: str = "heocr", reader: Reader | None = None) -> int:
    """The second-opinion pass over a book's layouts. Returns the number of
    lines changed. Without onnxruntime, or when the model cannot be had, the
    book stays as the engine read it and a note says why."""
    if mode == "off":
        return 0
    lex = lexicon.load()
    if lex is None:
        return 0
    if reader is None:
        if not available():
            print("note: the second line reader needs onnxruntime (pip install sefer-ocr[second]); not used", flush=True)
            return 0
        try:
            reader = Reader()
        except Exception as e:   # no network, a damaged file, an onnxruntime that cannot load it
            print(f"note: the second line reader is not available ({type(e).__name__}: {e}); not used", flush=True)
            return 0
    read = changed = 0
    for lp in layouts:
        try:
            r, c = apply_layout(lp, reader, lex)
        except (OSError, ValueError, KeyError) as e:
            print(f"note: second reading skipped for {lp.name} ({type(e).__name__}: {e})", flush=True)
            continue
        read += r
        changed += c
    if read:
        print(f"second reader: {read} doubtful lines read again, {changed} changed", flush=True)
    return changed
