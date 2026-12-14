"""Merge two readings of one line word by word: DictaRashi's and the
square-type model's (heb_rivok), both read from the same line crop with
their letter alternatives (rashi.read_lines).

The two readings are aligned letter by letter and cut at the spaces both
share; each stretch of whole words where they differ is a region (about one
a line). A small logistic model decides, per region, whether to put the
square model's words in place of DictaRashi's, from: the word and letter
confidences on both sides, the difference in length and word count,
whether each model's letter alternatives hold the other's letters,
characters that are not Hebrew letters, the line's score difference
(rashi.score), whether the words appear whole in the page-wide reading,
and how common the words are (word list).

Trained by Fable (ideas round 10) on the 30 Vilna Shas pages of
tools/eval_vilna.py: held out page by page, 2.31% -> 2.21% character error
in 4-word chunks over the line rule (pick the better scoring line); with a
word list that leaves out the Bavli, Rashi and Tosafot, 2.32% -> 2.21%,
so the gain does not come from the Talmud being in the word list.
"""
from __future__ import annotations

import difflib
import math
import re

COEF = {
    "dr_wcmin": -0.02498397778233641,
    "rv_wcmin": 0.01148134297962356,
    "dr_cmin": 0.026320923757445828,
    "rv_cmin": -0.008384494780682353,
    "dlen": -1.0025314786137167,
    "dspaces": -1.7390278424924064,
    "logp_dr_has_rv": 0.39401428106172903,
    "logp_rv_has_dr": -0.3350294329502771,
    "nonheb_a": -1.3820581088668753,
    "nonheb_b": 1.7228969352583203,
    "line_scorediff": -0.030249954890328702,
    "a_in_sq": -0.9716490606191973,
    "b_in_sq": 0.8656084228869845,
    "lf_a": -0.226321854626293,
    "lf_b": 0.2397984745830486,
}
INTERCEPT = -1.82075723016944
THRESHOLD = 0.35      # take the square model's words above this probability

_HEB = re.compile("[א-ת]+")


def words_of(ws: list, lex: dict | None, fix) -> list[dict]:
    """The parsed words of one reading (lexicon.parse_hocr): text after
    word correction (FIX), word confidence, letter confidences and each
    letter's alternatives."""
    out = []
    for w in ws:
        wc, chars = w
        s = fix(chars, lex) if lex else "".join(c for c, _ in chars)
        if not s.strip() or " " in s:
            continue
        out.append({"s": s, "wc": wc, "cc": [(a[0][1] if a else 100.0) for _, a in chars],
                    "alts": [dict(a) for _, a in chars], "box": getattr(w, "box", None)})
    return out


def _regions(a: str, b: str) -> list[tuple[str, str]]:
    """A and B cut into matching stretches of whole words at the spaces
    the alignment pairs."""
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    anchors = [(-1, -1)]
    for i, j, n in sm.get_matching_blocks():
        for k in range(n):
            if a[i + k] == " ":
                anchors.append((i + k, j + k))
    anchors.append((len(a), len(b)))
    return [(a[i0 + 1:i1], b[j0 + 1:j1]) for (i0, j0), (i1, j1) in zip(anchors, anchors[1:])]


def _side(ws: list[dict]) -> tuple[float, float]:
    if not ws:
        return 0.0, 0.0
    cc = [c for w in ws for c in w["cc"]] or [0.0]
    return min(w["wc"] for w in ws), min(cc)


def _whole(s: str, text: str) -> float:
    return float(f" {s} " in f" {text} ") if s else -1.0


def _freq(ws: list[dict], lex: dict | None) -> float:
    f = [lex.get(x, 0) for w in ws for x in _HEB.findall(w["s"])] if lex else []
    return math.log1p(min(f)) if f else -1.0


def prob(a: str, b: str, dw: list[dict], vw: list[dict], scorediff: float, page_text: str,
         lex: dict | None) -> float:
    """P(the square model's words B are better than DictaRashi's A)."""
    pa = pb = -1.0
    if len(dw) == 1 and len(vw) == 1 and len(dw[0]["s"]) == len(vw[0]["s"]) == len(dw[0]["alts"]) == len(vw[0]["alts"]):
        pa = pb = 0.0
        for k, (x, y) in enumerate(zip(dw[0]["s"], vw[0]["s"])):
            if x != y:
                pa += math.log((dw[0]["alts"][k].get(y, 0) + 1) / 100)
                pb += math.log((vw[0]["alts"][k].get(x, 0) + 1) / 100)
    ha = sum("א" <= c <= "ת" for c in a)
    hb = sum("א" <= c <= "ת" for c in b)
    (dwc, dcc), (vwc, vcc) = _side(dw), _side(vw)
    f = {"dr_wcmin": dwc, "dr_cmin": dcc, "rv_wcmin": vwc, "rv_cmin": vcc,
         "dlen": len(b) - len(a), "dspaces": a.count(" ") - b.count(" "),
         "logp_dr_has_rv": pa, "logp_rv_has_dr": pb,
         "nonheb_a": len(a) - ha - a.count(" "), "nonheb_b": len(b) - hb - b.count(" "),
         "line_scorediff": scorediff, "a_in_sq": _whole(a, page_text), "b_in_sq": _whole(b, page_text),
         "lf_a": _freq(dw, lex), "lf_b": _freq(vw, lex)}
    z = INTERCEPT + sum(COEF[k] * v for k, v in f.items())
    return 1 / (1 + math.exp(-max(-50.0, min(50.0, z))))


def merge(dw: list[dict], vw: list[dict], scorediff: float, page_text: str, lex: dict | None,
          fix_brackets, words_out: list | None = None) -> tuple[str, int]:
    """(merged text, regions taken from the square model) of one line:
    DictaRashi's words DW with the square model's VW swapped in where
    prob() says so. words_out, when given, gets the word dicts the merged
    text is made of, in order (each from the reader whose word was taken)."""
    def text(ws):
        t = " ".join(w["s"] for w in ws)
        if fix_brackets(t) != t:
            tr = str.maketrans("()[]", ")(][")
            for w in ws:
                w["s"] = w["s"].translate(tr)
            t = " ".join(w["s"] for w in ws)
        return t
    a, b = text(dw), text(vw)
    out, taken, di, vi = [], 0, 0, 0
    for x, y in _regions(a, b):
        nx, ny = len(x.split()), len(y.split())
        if x != y and prob(x, y, dw[di:di + nx], vw[vi:vi + ny], scorediff, page_text, lex) > THRESHOLD:
            x = y
            taken += 1
            if words_out is not None:
                words_out += vw[vi:vi + ny]
        elif words_out is not None:
            words_out += dw[di:di + nx]
        di += nx
        vi += ny
        if x:
            out.append(x)
    return " ".join(out), taken
