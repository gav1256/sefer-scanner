"""Decorated initial letters (drop caps) read by a small learned classifier.

A chapter often opens with a big letter in an ornamental box: a black letter
with a white outline on a floral woodcut ground, a white letter in a black
box, an outlined or hatched letter. Tesseract reads few of these. The
classifier (tools/initials/train_initials.py, trained only on synthetic
boxes from tools/initials/synth_initials.py) gives a probability for each
letter; `choose` weighs that against the word the letter must complete
(ום -> יום), so a clear reading wins over the word list and the word list
breaks near-ties.

The model is optional: without onnxruntime or the model file `letter_probs`
returns None and callers keep their old path. Model file: the environment
variable SEFER_OCR_INITIALS_MODEL, else sefer_ocr/data/initials.onnx.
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
    path = Path(os.environ.get("SEFER_OCR_INITIALS_MODEL", DATA / "initials.onnx"))
    if os.environ.get("SEFER_OCR_INITIALS") == "off" or not path.exists():
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    cls_path = path.with_name(path.stem + ".classes.json")
    if not cls_path.exists():
        cls_path = path.with_name("classes.json")
    classes = json.loads(cls_path.read_text(encoding="utf-8"))
    return sess, classes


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
    sess, classes = s
    h, w = gray.shape[:2]
    m = max(1, int(0.04 * min(h, w)))
    crops = [gray, gray[m:h - m, m:w - m] if h > 4 * m and w > 4 * m else gray]
    x = np.stack([to_input(c) for c in crops]).astype(np.float32)[:, None] / 255.0
    lo = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    lo = lo - lo.max(1, keepdims=True)
    p = np.exp(lo)
    p = (p / p.sum(1, keepdims=True)).mean(0)
    return {c: float(v) for c, v in zip(classes, p)}


def choose(probs: dict[str, float], rest: str, lex: dict | None) -> tuple[str | None, float]:
    """The letter for a drop cap before `rest` (the rest of the first word).
    Score = log P(letter | image) + a bonus when letter + rest is a known
    word (a little more for common words). Returns (letter, P of it from
    the image); None when the image says 'no letter' clearly."""
    if probs.get("none", 0) > 0.8:
        return None, probs["none"]
    best, bs = None, -1e9
    for c in LETTERS:
        p = probs.get(c, 0.0)
        s = math.log(p + 1e-4)
        if lex and rest:
            f = lex.get(c + rest, 0)
            s += (2.0 + 0.2 * math.log1p(f)) if f else 0.0
        if s > bs:
            best, bs = c, s
    return best, probs.get(best, 0.0)
