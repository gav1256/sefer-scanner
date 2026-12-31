"""Tune the Rashi-script reader to the typeface of one book.

DictaRashi was trained on the Rashi type of later printings. On an older
one, such as the Venice Talmud of Daniel Bomberg (1520-23), its letters
are cut differently: ש looks like ס or ט, ד like ר, נ like כ, צ like ב,
and the reader confuses them all through the book (on 18 Bomberg pages 8.0%
character error against 1.2% on the Vilna Shas). The book itself shows
it: many of the words read are not in the word list, and most of those
become common words when one of a few letter pairs is swapped.

So, after a first reading of the whole book:

1. Rate: the share of words in the re-read (Rashi-pass) lines that are not
   in the word list. A typeface the reader knows stays under about 2.5%
   (Vilna Shas 1.8%, Dicta's Rashi pages 2.4%); Bomberg 7%. Under
   GATE_OOV nothing is done.
2. Letter pairs: for each word not in the list, the single-letter swaps that
   make a common word; a pair that does so often for its letter (ר->ד,
   ס->ש ...) is a confusion of this typeface. Lines are corrected with
   those pairs (a word not in the list, or one that becomes a far more
   common word: כמי -> נמי).
3. Labels: lines whose every word is then in the list are taken as read
   right (no reference text is used), cut from the page and written with
   their text.
4. Training: DictaRashi is trained further on those lines for a few
   thousand steps (tesseract's lstmtraining; about three minutes on four cores), and
   the book is read again with the tuned copy, kept in WORK/adapt/.

On the Bomberg pages (tools/eval_vilna.py --edition bomberg) this takes the
chunk error from 8.0% to 5.7-5.9% (training is not deterministic; a second round
on the new reading gains about 0.3 more, not done by default). Books under
the gate are not touched, so Vilna and Dicta are unchanged by construction.
Needs lstmtraining, which comes with tesseract (on Windows with the UB
Mannheim installer); without it the step is skipped with a note.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

from .layout import join_lines
from . import fileio
from . import lexicon

GATE_OOV = 0.04        # share of words not in the list from which a book is adapted
MIN_WORDS = 1500       # words read in Rashi-pass lines needed to judge
MIN_LINES = 150        # labelled lines needed to train
GATE_POOR = 0.08       # a book this hard to read (a face the reader barely knows) ...
MIN_LINES_POOR = 60    # ... is tuned from fewer lines: a short book (16 pages of Vaybertaytsh
                       # type: 93 lines) gains more from a small tuning than it risks
MAX_LINES = 3000
MIN_WORDS_LINE = 4     # words a labelled line must have
PAIR_MIN = 10          # a letter pair must fix this many words ...
PAIR_RATE = 0.003      # ... and this share of the letter's occurrences
RATIO = 20             # a word in the list is swapped only for one this many times more common
ITERATIONS = 4000

LETTERS = "אבגדהוזחטיכלמנסעפצקרשתךםןףץ"
FINAL = {"כ": "ך", "מ": "ם", "נ": "ן", "פ": "ף", "צ": "ץ"}
_WORD = re.compile("[א-ת]+")
# a label must be plain Hebrew text (no Latin, digits or stray marks the model
# would learn to see)
_PLAIN = re.compile("[א-ת '\".,:;()\\[\\]-]+")


def _lines(layouts: list[Path]):
    """(page stem, line) for each line re-read by the Rashi pass."""
    for lp in layouts:
        lay = json.loads(lp.read_text(encoding="utf-8"))
        if lay.get("extractor") != 3:
            continue
        for s in lay["segments"]:
            for ln in s["lines"]:
                if ln.get("ocr") and ln.get("text"):
                    yield lp.stem, ln


def oov_rate(layouts: list[Path], lex: dict[str, int]) -> tuple[float, int]:
    """(share of words not in the list, words) over the Rashi-pass lines."""
    n = miss = 0
    for _, ln in _lines(layouts):
        for w in _WORD.findall(ln["text"]):
            if len(w) >= 2:
                n += 1
                miss += lex.get(w, 0) < lexicon.MIN_COUNT
    return miss / max(1, n), n


def _swap(w: str, i: int, b: str) -> str:
    return w[:i] + (FINAL.get(b, b) if i == len(w) - 1 else b) + w[i + 1:]


def learn_pairs(words: Counter, lex: dict[str, int], min_count: int = PAIR_MIN) -> dict[str, list[tuple[str, float]]]:
    """Letter confusions of this typeface: {read letter: [(true letter, rate)]}."""
    pair: Counter = Counter()
    letters: Counter = Counter()
    for w, c in words.items():
        for ch in w:
            letters[ch] += c
    for w, c in words.items():
        if len(w) < 2 or lex.get(w, 0) >= lexicon.MIN_COUNT:
            continue
        fixes = {(a, b) for i, a in enumerate(w) for b in LETTERS
                 if b != a and lex.get(_swap(w, i, b), 0) >= 5}
        for p in fixes:
            pair[p] += c / len(fixes)
    out: dict[str, list[tuple[str, float]]] = {}
    for (a, b), c in pair.items():
        r = c / letters[a]
        if c >= min_count and r >= PAIR_RATE:
            out.setdefault(a, []).append((b, r))
    return out


def fix_word(w: str, pairs: dict, lex: dict[str, int]) -> str:
    """W with the typeface's confusions undone where that makes a word of
    the list (up to two letters), or a far more common one (one letter)."""
    if len(w) < 2:
        return w
    f0 = lex.get(w, 0)
    if f0 >= lexicon.MIN_COUNT:
        best = None
        for i, c in enumerate(w):
            for b, _ in pairs.get(c, []):
                s = _swap(w, i, b)
                f = lex.get(s, 0)
                if f >= RATIO * f0 and (best is None or f > best[0]):
                    best = (f, s)
        return best[1] if best else w
    pos = [(i, pairs[c]) for i, c in enumerate(w) if c in pairs]
    for k in (1, 2):
        best = None
        for combo in itertools.combinations(pos, k):
            for pick in itertools.product(*[al for _, al in combo]):
                s, score = w, 0.0
                for (i, _), (b, r) in zip(combo, pick):
                    s = _swap(s, i, b)
                    score += math.log(r)
                f = lex.get(s, 0)
                if f >= 5:
                    score += lexicon.WEIGHT * math.log(f + 1)
                    if best is None or score > best[0]:
                        best = (score, s)
        if best:
            return best[1]
    return w


def make_labels(work: Path, layouts: list[Path], lex: dict[str, int], out: Path, typed: dict | None = None) -> int:
    """Line images and their (corrected) text, in OUT, for lines whose every
    word is in the list. TYPED (library.labels): what lines found in a typed
    text print, whatever their words; None for one its text cannot vouch for.
    Returns the number of lines."""
    typed = typed or {}
    lines = list(_lines(layouts))
    words = Counter(w for _, ln in lines for w in _WORD.findall(ln["text"]))
    pairs = learn_pairs(words, lex)
    if pairs:
        print("typeface confusions: " + ", ".join(f"{a}->{b}" for a, al in pairs.items() for b, _ in al), flush=True)
    good = []
    for stem, ln in lines:
        if (stem, tuple(ln["bbox"])) in typed:
            t = (typed[stem, tuple(ln["bbox"])] or "").strip()
            if len(_WORD.findall(t)) >= MIN_WORDS_LINE and _PLAIN.fullmatch(t):
                good.append((stem, ln["bbox"], t))
            continue
        t = _WORD.sub(lambda m: fix_word(m.group(0), pairs, lex), ln["text"].strip())
        ws = _WORD.findall(t)
        if len(ws) < MIN_WORDS_LINE or not _PLAIN.fullmatch(t):
            continue
        if any(lex.get(w, 0) < lexicon.MIN_COUNT for w in ws if len(w) >= 2):
            continue
        good.append((stem, ln["bbox"], t))
    if len(good) > MAX_LINES:   # spread over the book
        good = good[::math.ceil(len(good) / MAX_LINES)]
    out.mkdir(parents=True, exist_ok=True)
    pages: dict = {}
    for k, (stem, (x0, y0, x1, y1), t) in enumerate(good):
        if stem not in pages:
            pages.clear()
            pages[stem] = Image.open(work / "pages" / f"{stem}.png").convert("L")
        im = pages[stem]
        p = max(3, int(0.15 * (y1 - y0)))
        crop = im.crop((max(0, x0 - p), max(0, y0 - p), min(im.width, x1 + p), min(im.height, y1 + p)))
        b = out / f"l{k:05d}"
        crop.save(b.with_suffix(".png"))
        W, H = crop.size
        # DictaRashi's character set carries no direction, so its training
        # text is in the order of the letters on the page (right to left
        # reversed): as lstmeval prints its readings
        (b.with_suffix(".box")).write_text("".join(f"{ch} 0 0 {W} {H} 0\n" for ch in t[::-1]) + f"\t 0 0 {W} {H} 0\n",
                                           encoding="utf-8")
    return len(good)


def _tool(name: str) -> str | None:
    p = shutil.which(name)
    if p:
        return p
    t = shutil.which("tesseract")
    if t:   # the Windows installer puts its tools beside tesseract.exe
        for c in Path(t).parent.glob(name + "*"):
            return str(c)
    return None


def train(data: Path, model_dir: Path, out: Path, model: str = "DictaRashi",
          iterations: int = ITERATIONS) -> Path | None:
    """Train MODEL (in MODEL_DIR) further on the labelled lines in DATA;
    the tuned model is written to OUT/MODEL.traineddata, which is returned."""
    tess, lstm, comb = _tool("tesseract"), _tool("lstmtraining"), _tool("combine_tessdata")
    if not (tess and lstm and comb):
        print("note: tesseract's lstmtraining is not installed; the reader is not tuned to this typeface", flush=True)
        return None
    base = model_dir / f"{model}.traineddata"
    env = {**os.environ, "OMP_THREAD_LIMIT": str(max(1, min(4, os.cpu_count() or 1)))}
    one = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    cfg = data / "lstm.train"
    cfg.write_text("file_type .bl\ntessedit_train_line_recognizer T\ntextord_no_rejects T\n"
                   "tessedit_init_config_only T\n", encoding="utf-8")
    for png in sorted(data.glob("*.png")):
        fileio.run([tess, str(png), str(png.with_suffix("")), "--tessdata-dir", str(model_dir),
                        "-l", model, "--psm", "13", str(cfg)], capture_output=True, env=one)
    lst = sorted(data.glob("*.lstmf"))
    if len(lst) < MIN_LINES_POOR:
        return None
    (data / "list.txt").write_text("\n".join(str(p) for p in lst) + "\n", encoding="utf-8")
    with tempfile.TemporaryDirectory() as d:
        start = Path(d) / "start.lstm"
        fileio.run([comb, "-e", str(base), str(start)], capture_output=True, check=True)
        r = fileio.run([lstm, "--continue_from", str(start), "--traineddata", str(base),
                            "--model_output", str(Path(d) / "m"), "--train_listfile", str(data / "list.txt"),
                            "--max_iterations", str(iterations), "--target_error_rate", "0.001"],
                           capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
        ck = Path(d) / "m_checkpoint"
        if r.returncode != 0 or not ck.exists():
            print(f"note: tuning the reader failed: {(r.stderr or r.stdout)[-300:]}", flush=True)
            return None
        out.mkdir(parents=True, exist_ok=True)
        dst = out / f"{model}.traineddata"
        fileio.run([lstm, "--stop_training", "--continue_from", str(ck), "--traineddata", str(base),
                        "--model_output", str(dst)], capture_output=True, check=True)
    return dst


def tune(work: Path, layouts: list[Path], model_dir: Path, force: bool = False,
         library: str | Path | None = None) -> Path | None:
    """After a first reading of the book: the tuned DictaRashi's file, or
    None when the book does not need it (or it cannot be done). LIBRARY: a
    folder of typed texts; lines found there are learned from too (library.py)."""
    lex = lexicon.load()
    if lex is None:
        return None
    rate, n = oov_rate(layouts, lex)
    if not force and (n < MIN_WORDS or rate < GATE_OOV):
        return None
    print(f"{100 * rate:.1f}% of the words read in Rashi script are not in the word list: "
          "tuning the reader to this typeface", flush=True)
    d = work / "adapt"
    shutil.rmtree(d / "lines", ignore_errors=True)
    from . import library as _library
    m = _library.match_book(layouts, library)
    typed = _library.labels(m, lex) if m else {}
    n_lab = make_labels(work, layouts, lex, d / "lines", typed)
    need = MIN_LINES_POOR if rate >= GATE_POOR or typed else MIN_LINES
    if n_lab < need:
        print(f"note: only {n_lab} clean lines to learn from; the reader is not tuned", flush=True)
        return None
    got = train(d / "lines", model_dir, d / "model")
    shutil.rmtree(d / "lines", ignore_errors=True)
    if got:
        (d / "about.json").write_text(json.dumps({"oov": round(rate, 4), "words": n, "lines": n_lab}), encoding="utf-8")
    return got


def tuned_model(work: Path, model: str = "DictaRashi") -> Path | None:
    """The reader tune() made for this book on an earlier run, if it is
    still there (work/adapt/model/)."""
    p = work / "adapt" / "model" / f"{model}.traineddata"
    return p if p.is_file() and p.stat().st_size > 0 else None


SQUARE_PAIR_MIN = 3     # words a letter pair must fix in square-type lines
SQUARE_TWO_WAY_WORDS = 5000   # words read before a pair is trusted both ways ...
SQUARE_TWO_WAY_RATE = 0.004   # ... each way fixing this share of the letter
SQUARE_RARE = 5         # a word seen fewer times than this may still be a misread (נאמד: 2, נאמר: 6657)
SQUARE_RARE_RATIO = 100  # ... when a swap makes one this many times more common
# square letters that differ by a small stroke, which a worn face or a
# blurred scan loses or adds; other pairs that "fix" words are chance
# (a modern book's words the word list does not know)
SQUARE_LOOKALIKE = {frozenset(p) for p in ("בכ", "דר", "הח", "חת", "הת", "וי", "וז", "ון", "טמ", "סם", "גנ", "עצ")}
_POINTS = re.compile("[\u0591-\u05c7]")
_ABBREV = re.compile("[\"'\u05f3\u05f4\u201c\u201d]")


def fix_square(layouts: list[Path]) -> int:
    """Undo a reader's letter confusions in one book, without training: a
    worn or old face (the Baer siddur of 1901 reads ט for מ and כ for ב all
    through) makes the same few swaps everywhere. Letter pairs are learned
    from the book's own unpointed lines (learn_pairs), separately for each
    reader (the square-type reader, and DictaRashi on lines it read), and
    applied only to words not in the word list, never to pointed words, and
    only pairs of look-alike letters (SQUARE_LOOKALIKE; for DictaRashi also
    RASHI_LOOKALIKE); a word the list knows is left alone (שים is not changed
    to the commoner שום). A typeface the reader knows yields no pairs (Vilna,
    Dicta, Bomberg, the format pages in square print) and nothing changes.
    DictaRashi's lines on a page read again by a reader tuned to the book
    (tune: "adapted") are left as they are: the tuning saw those confusions.
    Bold square type that DictaRashi reads better than the square reader
    (lexicon vote) still fills the gap of its ה: חקב"ח, חפרח (HebrewBooks
    2230, New York 1921). Returns the number of lines changed; the layouts are
    rewritten."""
    lex = lexicon.load()
    if lex is None:
        return 0
    lays = {}
    for lp in layouts:
        lay = json.loads(lp.read_text(encoding="utf-8"))
        if lay.get("extractor") == 3:
            lays[lp] = lay
    readers = {ln.get("ocr") or "" for lay in lays.values() for s in lay["segments"] for ln in s["lines"]
               if ln.get("text") and (not ln.get("ocr") or ln.get("ocr") in RASHI_READERS)}
    changed = 0
    for reader in sorted(readers):
        changed += _fix_reader(lays, reader, lex)
    return changed


# words of Yiddish (Teitsch) that Hebrew and Aramaic text does not use
# (אין, די, אז, צו are left out: Hebrew or Aramaic words too)
YIDDISH_WORDS = frozenset("פון דער און איז מיט אויף ניט נישט זיך דאס וואס זיינען האט געווען ווערט אויך נאך "
                          "זייער זיי מען אונז ביי ווען ווייל דעם דעמ עס האבן קען וועט גאט".split())


def yiddish_line(text: str) -> bool:
    """A line in Yiddish (a Teitsch translation, a Yiddish book): the
    Hebrew word list does not hold its words, so the look-alike repairs
    learned from it must not touch it (ניט is no misread נים)."""
    if re.search("[\u05f0-\u05f2\ufb1f]", text):
        return True
    ws = _WORD.findall(_POINTS.sub("", text))
    k = sum(w in YIDDISH_WORDS for w in ws)
    return k >= 2 or (k >= 1 and len(ws) <= 4)


RASHI_READERS = ("DictaRashi",)
# a pair for DictaRashi's lines must turn this many different unknown words
# into known ones: one root the list lacks, repeated (הטביעה, דנטבע in a
# responsum about a drowned man), is not a worn letter
READER_PAIR_WORDS = 4
# Rashi-type look-alikes (see the docstring at the top): ש/ס, ש/ט, ע/ט, ד/ר, נ/כ, צ/ב
RASHI_LOOKALIKE = {frozenset(p) for p in ("סש", "טש", "עט", "דר", "נכ", "בצ")}


def _fix_reader(lays: dict, reader: str, lex: dict[str, int]) -> int:
    """fix_square for the lines one reader read ("" = the square-type reader)."""
    look = SQUARE_LOOKALIKE | (RASHI_LOOKALIKE if reader else set())

    def mine(ln, lay):
        if not ln.get("text") or (ln.get("ocr") or "") != reader or yiddish_line(ln["text"]):
            return False
        return not (reader and lay.get("adapted"))
    words = Counter(w for lay in lays.values() for s in lay["segments"] for ln in s["lines"] if mine(ln, lay)
                    for t in _POINTS.sub("", ln["text"]).split() if not _ABBREV.search(t)
                    for w in _WORD.findall(t))
    learned = learn_pairs(words, lex, SQUARE_PAIR_MIN)
    both = {(a, b) for a, al in learned.items() for b, _ in al}
    # a pair learned both ways (ר->ד and ד->ר) is the word list's own
    # spelling noise, not a worn letter: the swap would turn known
    # abbreviations and names into other words (הרבש"ע -> הדבש"ע)
    # ... unless both ways are frequent in a book long enough to tell: a worn
    # face that swaps ד and ר (or ב and כ) both ways all through (Krakow 1580)
    rate = {(a, b): r for a, al in learned.items() for b, r in al}

    def two_way_ok(a, b):
        return (sum(words.values()) >= SQUARE_TWO_WAY_WORDS and rate[(a, b)] >= SQUARE_TWO_WAY_RATE
                and rate[(b, a)] >= SQUARE_TWO_WAY_RATE)
    def distinct(a, b):
        return sum(1 for w in words if len(w) >= 2 and lex.get(w, 0) < lexicon.MIN_COUNT
                   and any(c == a and lex.get(_swap(w, i, b), 0) >= 5 for i, c in enumerate(w)))
    pairs = {a: al for a, al in ((a, [(b, r) for b, r in al if frozenset(a + b) in look
                                      and ((b, a) not in both or two_way_ok(a, b))
                                      and (not reader or distinct(a, b) >= READER_PAIR_WORDS)])
                                 for a, al in learned.items()) if al}
    if not pairs:
        return 0

    def fix(m):
        w = m.group(0)
        f0 = lex.get(w, 0)
        if f0 < lexicon.MIN_COUNT:
            return fix_word(w, pairs, lex)
        if f0 < SQUARE_RARE:
            # a word the list holds only once or twice may be its own typo
            # (נאמד 2, נאמר 6657): swapped for one far more common, by a pair
            # of shapes only (ו/י is spelling: איתו, הייתה are words)
            best = max(((lex.get(s, 0), s) for i, c in enumerate(w) for b, _ in pairs.get(c, [])
                        if c + b not in ("וי", "יו") for s in [_swap(w, i, b)]), default=(0, w))
            return best[1] if best[0] >= SQUARE_RARE_RATIO * f0 else w
        return w

    def token(m):
        t = m.group(0)
        # pointed words, and abbreviations (רש"י, הרבש"ע, ר') which the
        # word list does not hold whole, are left as read
        return t if _POINTS.search(t) or _ABBREV.search(t) else _WORD.sub(fix, t)
    changed = 0
    for lp, lay in lays.items():
        n = 0
        for s in lay["segments"]:
            if s.get("fixed_by"):       # text a person typed or other readers settled: the lines are
                continue                # still as OCR read them, and the box's text is not built from them
            hit = False
            for ln in s["lines"]:
                if mine(ln, lay):
                    t = re.sub(r"\S+", token, ln["text"])
                    if t != ln["text"]:
                        ln["text"], hit = t, True
                        n += 1
            if hit:
                s["text"] = join_lines(ln["text"] for ln in s["lines"] if ln["text"])
        if n:
            fileio.write_json(lp, lay)
            changed += n
    if changed:
        print(f"{'square-type' if not reader else reader} confusions: "
              + ", ".join(f"{a}->{b}" for a, al in pairs.items() for b, _ in al)
              + f" ({changed} lines fixed)", flush=True)
    return changed


# A face the reader hardly knows (Vaybertaytsh, the "Tzeina u-Re'ina" type of
# Yiddish and popular Hebrew books: ש and final ם drawn like ס, final ן and ו
# like ז, צ like כ) is misread so often that a misread letter makes a word of
# the list as often as not: סנה for שנה, לז for לו, אז for או, ימכא for ימצא.
# fix_square leaves known words alone; for such a book that keeps most errors.
STRONG_LOOKALIKE = SQUARE_LOOKALIKE | RASHI_LOOKALIKE | {frozenset(p) for p in ("זן", "זי", "אח", "הם", "כצ", "כפ")}
STRONG_RATE = 0.05      # a pair is this face's own when it explains this share of the letter's readings ...
STRONG_COUNT = 6        # ... in at least this many words read
STRONG_KNOWN = 50       # a known word is swapped only for a word the list holds this often ...
STRONG_MARGIN = 2.0     # ... and that wins by this factor once the pair's rate is weighed in
STRONG_RATIO = 20       # (learning) a known word counts as a misread when a swap is this much commoner


def strong_pairs(words: Counter, lex: dict[str, int]) -> dict[str, list[tuple[str, float]]]:
    """The look-alike pairs a face confuses all through the book: {read: [(true, rate)]},
    counting misreads that make words of the list (far rarer ones) as well
    as those that make none. A face the reader knows gives none: its pairs
    stay well under STRONG_RATE."""
    pair: Counter = Counter()
    letters: Counter = Counter()
    for w, c in words.items():
        for ch in w:
            letters[ch] += c
    for w, c in words.items():
        if len(w) < 2:
            continue
        f0 = lex.get(w, 0)
        fixes = set()
        for i, a in enumerate(w):
            for b in LETTERS:
                if b == a or frozenset(a + b) not in STRONG_LOOKALIKE:
                    continue
                fs = lex.get(_swap(w, i, b), 0)
                if (f0 < lexicon.MIN_COUNT and fs >= 5) or (f0 >= lexicon.MIN_COUNT and fs >= max(STRONG_KNOWN, STRONG_RATIO * f0)):
                    fixes.add((a, b))
        for p in fixes:
            pair[p] += c / len(fixes)
    out: dict[str, list[tuple[str, float]]] = {}
    for (a, b), c in pair.items():
        r = c / letters[a]
        if c >= STRONG_COUNT and r >= STRONG_RATE:
            out.setdefault(a, []).append((b, min(r, 0.9)))
    return out


def strong_word(w: str, pairs: dict, lex: dict[str, int]) -> str:
    """W read in a face with these strong confusions: the likeliest word,
    weighing how common each candidate is against how often the face makes
    the swap (one swap for a word of the list, up to two for one not in it)."""
    if len(w) < 2:
        return w
    f0 = lex.get(w, 0)
    known = f0 >= lexicon.MIN_COUNT
    best_score, best = math.log(f0 + 1) + math.log(STRONG_MARGIN), w
    pos = [(i, pairs[c]) for i, c in enumerate(w) if c in pairs]
    for k in ((1,) if known else (1, 2)):
        for combo in itertools.combinations(pos, k):
            for pick in itertools.product(*[al for _, al in combo]):
                s, score = w, 0.0
                for (i, _), (b, r) in zip(combo, pick):
                    s = _swap(s, i, b)
                    score += math.log(r / (1 - r))
                fs = lex.get(s, 0)
                if fs < (STRONG_KNOWN if known else 5):
                    continue
                score += math.log(fs + 1) + (0 if known else 3)
                if score > best_score:
                    best_score, best = score, s
        if best != w:
            break
    return best


def fix_strong(layouts: list[Path]) -> int:
    """Undo the confusions of a face the reader hardly knows (see
    STRONG_LOOKALIKE), in known words too, over the whole book (tuned pages
    included: a short book's tuning leaves many). Pointed words,
    abbreviations, Yiddish lines and boxes a person or other readers settled
    are left. Returns the number of lines changed."""
    lex = lexicon.load()
    if lex is None:
        return 0
    lays = {}
    for lp in layouts:
        lay = json.loads(lp.read_text(encoding="utf-8"))
        if lay.get("extractor") == 3:
            lays[lp] = lay

    def mine(ln):
        return bool(ln.get("text")) and not yiddish_line(ln["text"])
    words = Counter(w for lay in lays.values() for s in lay["segments"] if not s.get("fixed_by")
                    for ln in s["lines"] if mine(ln)
                    for t in _POINTS.sub("", ln["text"]).split() if not _ABBREV.search(t)
                    for w in _WORD.findall(t))
    pairs = strong_pairs(words, lex)
    if not pairs:
        return 0

    def token(m):
        t = m.group(0)
        if _POINTS.search(t) or _ABBREV.search(t):
            return t
        return _WORD.sub(lambda mm: strong_word(mm.group(0), pairs, lex), t)
    changed = 0
    for lp, lay in lays.items():
        n = 0
        for s in lay["segments"]:
            if s.get("fixed_by"):
                continue
            hit = False
            for ln in s["lines"]:
                if mine(ln):
                    t = re.sub(r"\S+", token, ln["text"])
                    if t != ln["text"]:
                        ln["text"], hit = t, True
                        n += 1
            if hit:
                s["text"] = join_lines(ln["text"] for ln in s["lines"] if ln["text"])
        if n:
            lay["strong_pairs"] = {a: [b for b, _ in al] for a, al in pairs.items()}
            fileio.write_json(lp, lay)
            changed += n
    if changed:
        print("a face the reader hardly knows: "
              + ", ".join(f"{a}->{b} {100 * r:.0f}%" for a, al in pairs.items() for b, r in al)
              + f" ({changed} lines fixed)", flush=True)
    return changed


# Some faces (kabbalah prints such as the Tikkunim, older Sephardic type)
# draw ח as two zayins under a roof. The square-type reader then reads it as
# two letters (זז, זו, וז): מוֹזוִין for מוֹחִין, זזכמה for חכמה.
SPLIT_CHET = re.compile("זז|זו|וז")
SPLIT_CHET_MIN = 5      # distinct unknown words that ח must turn into known ones,
SPLIT_CHET_ZZ = 3       # of them read with זז (two zayins: rare in real words,
                        # while זו / וז are common in Yiddish: אזוי)


def _clusters(t: str) -> list[str]:
    """Letters with their points and marks."""
    out: list[str] = []
    for ch in t:
        if out and _POINTS.match(ch):
            out[-1] += ch
        else:
            out.append(ch)
    return out


def _chet_fixes(w: str, lex: dict[str, int]) -> str | None:
    """The best known word made from W (unpointed) by reading one or two of
    its זז/זו/וז as ח, or None."""
    best = None
    spans = [m.start() for m in re.finditer("(?=זז|זו|וז)", w)]
    for k in (1, 2):
        for combo in itertools.combinations(spans, k):
            if any(b - a < 2 for a, b in zip(combo, combo[1:])):
                continue
            s = w
            for i in reversed(combo):
                s = s[:i] + "ח" + s[i + 2:]
            f = lex.get(s, 0)
            if f >= lexicon.MIN_COUNT and (best is None or f > best[0]):
                best = (f, s, combo)
        if best:
            break
    return best


def fix_split_chet(layouts: list[Path]) -> int:
    """Read the two-zayin ח as ח in a book whose face draws it so: only in
    words the word list does not know, and only when the book shows the
    pattern in at least SPLIT_CHET_MIN different words, SPLIT_CHET_ZZ of
    them with זז (a modern book's unknown names, and Yiddish, do not). Points stay on their letters.
    Returns the number of lines changed; the layouts are rewritten."""
    lex = lexicon.load()
    if lex is None:
        return 0
    lays = {}
    for lp in layouts:
        lay = json.loads(lp.read_text(encoding="utf-8"))
        if lay.get("extractor") == 3:
            lays[lp] = lay

    def square(ln):
        return ln.get("text") and not ln.get("ocr") and not yiddish_line(ln["text"])

    def plain(t):
        return _POINTS.sub("", t)
    seen = set()
    for lay in lays.values():
        for s in lay["segments"]:
            for ln in s["lines"]:
                if square(ln):
                    for w in _WORD.findall(plain(ln["text"])):
                        if SPLIT_CHET.search(w) and lex.get(w, 0) < lexicon.MIN_COUNT and _chet_fixes(w, lex):
                            seen.add(w)
    zz = sum(1 for w in seen if "זז" in w)
    if len(seen) < SPLIT_CHET_MIN or zz < SPLIT_CHET_ZZ:
        return 0

    def token(m):
        t = m.group(0)
        if _ABBREV.search(t):
            return t
        cl = _clusters(t)
        letters = "".join(c[0] for c in cl)
        out, last = [], 0
        for wm in _WORD.finditer(letters):
            w = wm.group(0)
            if lex.get(w, 0) >= lexicon.MIN_COUNT or not SPLIT_CHET.search(w):
                continue
            fx = _chet_fixes(w, lex)
            if not fx:
                continue
            i0 = wm.start()
            out += cl[last:i0]
            j = 0
            for i in fx[2]:
                out += cl[i0 + j:i0 + i]
                marks = "".join(dict.fromkeys(cl[i0 + i][1:] + cl[i0 + i + 1][1:]))
                out.append("ח" + marks)
                j = i + 2
            out += cl[i0 + j:wm.end()]
            last = wm.end()
        out += cl[last:]
        return "".join(out)
    changed = 0
    for lp, lay in lays.items():
        n = 0
        for s in lay["segments"]:
            if s.get("fixed_by"):
                continue
            hit = False
            for ln in s["lines"]:
                if square(ln):
                    t = re.sub(r"\S+", token, ln["text"])
                    if t != ln["text"]:
                        ln["text"], hit = t, True
                        n += 1
            if hit:
                s["text"] = join_lines(ln["text"] for ln in s["lines"] if ln["text"])
        if n:
            fileio.write_json(lp, lay)
            changed += n
    if changed:
        print(f"ח printed as two zayins: {len(seen)} words ({changed} lines fixed)", flush=True)
    return changed


# ---------------------------------------------------------------- display type
# Headings, framed titles and the entries of a contents page are set in bold
# display faces the square-type reader confuses in its own way: ר read as ד,
# ח as ת or מ, ג as פ or נ, final ם as ס (אידוסין, הדגליים, התזונה, השמתה,
# להרפיל, לבס). Only words of such lines that are not in the word list are
# changed, to a common word one or two of these swaps away, and only when one
# word clearly wins (no other spelling as common). How common a word is
# counts both the word list and the book's own body text, read well
# (התוכן, החתונה, השמחה are in every book of this kind, but few in the list).
DISPLAY_LOOKALIKE = {"ר": "ד", "ד": "ר", "ח": "תמה", "ת": "חמ", "מ": "תח", "ג": "פנ", "פ": "ג", "נ": "ג",
                     "ם": "ס", "ס": "ם", "ז": "ו", "ו": "ז", "כ": "ב", "ב": "כ", "ה": "ח"}
DISPLAY_ROLES = ("heading", "title", "index")
DISPLAY_MIN = 30        # the word chosen must be seen this often in the word list
DISPLAY_WIN = 4         # ... and this many times more often than the next best
DISPLAY_TALL = 1.35     # a line this many times the page's body size is display type
DISPLAY_COMMON = 300    # ... unless the book's body uses it, a word at least this common
DISPLAY_BOOK = 5        # a word read well in the book's body counts this many times
DISPLAY_BODY_CONF = 85  # body lines read at least this surely count
_HEB_WORD = re.compile(r"[א-ת]+")
# words of a book's own apparatus, printed large in its titles, that the
# word list (classical texts) has seldom or never
DISPLAY_WORDS = {w: DISPLAY_COMMON for w in (
    "התוכן", "תוכן", "הקדמה", "הקדמת", "מבוא", "מפתח", "מפתחות", "הסכמה", "הסכמות", "מהדורה", "שער",
    "החתונה", "חתונה", "הנישואין", "נישואין", "אירוסין", "שידוכין", "השידוך", "פתח", "דבר", "המערכת",
    "המחבר", "המו\"ל", "הערות", "מילואים", "הוספות", "תיקונים", "לוח", "ראשי", "תיבות")}


def _display_candidates(w: str, lex: dict[str, int], book: dict | None = None) -> list[tuple[int, str]]:
    seen: dict[str, int] = {}
    pos = [i for i, c in enumerate(w) if c in DISPLAY_LOOKALIKE]
    for n in (1, 2):
        for combo in itertools.combinations(pos, n):
            for pick in itertools.product(*[DISPLAY_LOOKALIKE[w[i]] for i in combo]):
                c = list(w)
                for i, b in zip(combo, pick):
                    c[i] = b
                s = "".join(c)
                # a final letter stays at the end, a plain one inside
                if s[-1] in "כמנפצ" or any(ch in "ךםןףץ" for ch in s[:-1]):
                    continue
                f = max(lex.get(s, 0), DISPLAY_WORDS.get(s, 0)) + DISPLAY_BOOK * (book or {}).get(s, 0)
                if f:
                    seen[s] = max(seen.get(s, 0), f * (1 if n == 1 else 0.25))
        if seen:
            break          # one swap explains it: two are not tried
    return sorted(((f, s) for s, f in seen.items()), reverse=True)


def display_word(w: str, lex: dict[str, int], book: dict | None = None) -> str:
    """w as read in display type, or the common word it was misread from.
    book: word counts of the book's own body text."""
    if len(w) < 4 or lex.get(w, 0) >= lexicon.MIN_COUNT or (book or {}).get(w, 0) >= 2 or w in DISPLAY_WORDS:
        return w
    cands = _display_candidates(w, lex, book)
    if not cands or cands[0][0] < DISPLAY_MIN:
        return w
    if len(cands) > 1 and cands[1][0] * DISPLAY_WIN > cands[0][0]:
        return w
    best = cands[0][1]
    # the word must be one the book itself uses, or a very common one: a
    # title word the list lacks (התוכן) is not turned into a rarer one (המוכן)
    if book is not None and book.get(best, 0) < 2 and max(lex.get(best, 0), DISPLAY_WORDS.get(best, 0)) < DISPLAY_COMMON:
        return w
    return best


def fix_display(layouts: list[Path]) -> int:
    """Correct display-type misreads in headings, titles and contents
    entries (see DISPLAY_LOOKALIKE). Pointed words and text typed or read
    by someone else are left alone. Returns the number of words changed;
    the layouts are rewritten."""
    lex = lexicon.load()
    if lex is None:
        return 0
    lays = {}
    for lp in layouts:
        lay = json.loads(lp.read_text(encoding="utf-8"))
        if lay.get("extractor") == 3:
            lays[lp] = lay
    book: Counter = Counter()
    for lay in lays.values():
        body = float(lay.get("body_size") or 0)
        for sg in lay.get("segments", []):
            if sg.get("role") in DISPLAY_ROLES or sg.get("role") in ("head", "foot", "pageno"):
                continue
            for ln in sg.get("lines", []):
                if float(ln.get("conf", 0)) >= DISPLAY_BODY_CONF and not \
                        (body and float(ln.get("body") or 0) >= DISPLAY_TALL * body):
                    book.update(_HEB_WORD.findall(ln.get("text") or ""))
    changed = 0
    for lp, lay in lays.items():
        body = float(lay.get("body_size") or 0)
        n0 = changed
        for sg in lay.get("segments", []):
            if sg.get("fixed_by") or sg.get("kind") == "keep":
                continue
            role_display = sg.get("role") in DISPLAY_ROLES
            touched = False
            for ln in sg.get("lines", []):
                t = ln.get("text") or ""
                if not t or _NIQQUD_RE.search(t) or yiddish_line(t):
                    continue
                tall = body and float(ln.get("body") or 0) >= DISPLAY_TALL * body
                if not (role_display or tall):
                    continue

                def sub(m):
                    nonlocal changed
                    a, b = m.start(), m.end()
                    # part of an abbreviation (חרב"נ, הרבש"ע) or a name in quotes: left alone
                    if (a > 0 and t[a - 1] in "\"'״׳") or (b < len(t) and t[b] in "\"'״׳"):
                        return m.group(0)
                    new = display_word(m.group(0), lex, book)
                    if new != m.group(0):
                        changed += 1
                    return new
                nt = _HEB_WORD.sub(sub, t)
                if sg.get("role") in ("heading", "title"):
                    st = _strip_flourish(nt)
                    changed += st != nt
                    nt = st
                if nt != t:
                    ln.setdefault("ocr_text", t)
                    ln["text"] = nt
                    touched = True
            if touched:
                sg["text"] = " ".join(ln.get("text", "") for ln in sg.get("lines", []))
        if changed != n0:
            fileio.write_json(lp, lay)
    if changed:
        print(f"display type (headings, titles, contents): {changed} words fixed", flush=True)
    return changed


_NIQQUD_RE = re.compile(r"[֑-ׇ]")


def _strip_flourish(t: str) -> str:
    """A title between two flourishes (~ התוכן ~) reads with a stray letter
    or figure at each end: "ה התוכן אש", "6 ההכנה לשמחת 4". Both ends go
    when both are such crumbs and the title itself has two or more letters
    a side."""
    toks = t.split()
    if len(toks) < 3:
        return t
    first, last = toks[0], toks[-1]
    crumb = lambda w: len(w) <= 2 and not any(c in "\"'״׳.:" for c in w)
    if len(first) == 1 and crumb(last) and all(len(x) >= 2 for x in toks[1:-1]):
        return " ".join(toks[1:-1])
    return t
