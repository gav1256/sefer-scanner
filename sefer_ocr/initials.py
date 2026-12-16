"""Decorated initial letters (drop caps) read by a small learned classifier.

A chapter often opens with a big letter in an ornamental box: a black letter
with a white outline on a floral woodcut ground, a white letter in a black
box, an outlined or hatched letter. Tesseract reads few of these. A small
trained classifier gives a probability for each letter; `choose` weighs
that against the word the letter must complete (ום -> יום), so a clear
reading wins over the word list and the word list breaks near-ties.

The model is optional: without onnxruntime or the model file `letter_probs`
returns None and callers keep their old path. Model file: the environment
variable SEFER_OCR_INITIALS_MODEL, else sefer_ocr/data/initials.onnx if
present, else the released model (weights.py; downloaded once, 2.8 MB).
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
LETTERS = "אבגדהוזחטיכלמנסעפצקרשת"
SIZE = 80


@lru_cache(maxsize=1)
def _session():
    if os.environ.get("SEFER_OCR_INITIALS") == "off":
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    env = os.environ.get("SEFER_OCR_INITIALS_MODEL")
    path = Path(env) if env else DATA / "initials.onnx"
    if not env and not path.exists():
        from . import weights
        d = weights.try_ensure("initials")
        if d is None:
            return None
        path = d / "initials.onnx"
    if not path.exists():
        return None
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    meta = json.loads(path.with_name(path.stem + ".meta.json").read_text(encoding="utf-8"))
    return sess, meta["classes"], float(meta.get("temperature", 1.0))


def to_input(gray: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Same preparation as training: stretch contrast, fit into size x size
    on white keeping the aspect."""
    from PIL import Image
    g = np.asarray(gray, np.float32)
    lo, hi = np.percentile(g, 2), np.percentile(g, 98)
    g = np.clip((g - lo) / max(1.0, hi - lo) * 255, 0, 255).astype(np.uint8)
    h, w = g.shape
    s = size / max(h, w)
    im = Image.fromarray(g).resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    out = Image.new("L", (size, size), 255)
    out.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2))
    return np.asarray(out)


def letter_probs(gray: np.ndarray) -> dict[str, float] | None:
    """{class: probability} for a grey crop of the whole decorated box
    (classes: the 22 letters, װ, ײ and 'none'), or None without a model.
    The crop is read as is and also a little tighter; the two are averaged."""
    s = _session()
    if s is None or gray is None or gray.size == 0:
        return None
    sess, classes, temp = s
    h, w = gray.shape[:2]
    m = max(1, int(0.04 * min(h, w)))
    crops = [gray, gray[m:h - m, m:w - m] if h > 4 * m and w > 4 * m else gray]
    x = np.stack([to_input(c) for c in crops]).astype(np.float32)[:, None] / 255.0
    lo = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    lo = lo / temp
    lo = lo - lo.max(1, keepdims=True)
    p = np.exp(lo)
    p = (p / p.sum(1, keepdims=True)).mean(0)
    return {c: float(v) for c, v in zip(classes, p)}


def choose(probs: dict[str, float], rest: str, lex: dict | None,
           margin: float = 1.0) -> tuple[str | None, float, bool]:
    """The letter for a drop cap before `rest` (the rest of the first word).
    Score = log P(letter | image) + a bonus when letter + rest is a known
    word (a little more for common words). Returns (letter, P of it from the
    image, guessed). None when the image says 'no letter' most. guessed is
    True when the runner-up scores within `margin` (the image did not settle
    it: e.g. ר/ט/ש/ח before וב all make words)."""
    top = max(probs, key=probs.get)
    if top == "none":
        return None, probs[top], True
    if top in ("װ", "ײ") and probs[top] > 0.5:
        return top, probs[top], probs[top] < 0.8
    scores = []
    for c in LETTERS:
        s = math.log(probs.get(c, 0.0) + 1e-4)
        if lex and rest:
            f = lex.get(c + rest, 0)
            s += (2.0 + 0.2 * math.log1p(f)) if f else 0.0
        scores.append((s, c))
    scores.sort(reverse=True)
    (s1, c1), (s2, _) = scores[0], scores[1]
    return c1, probs.get(c1, 0.0), s1 - s2 < margin
