"""Optional: read the English (Latin-script) lines with Google Cloud Vision.

Our tesseract reading of old English print confuses letters such as h/b
(`bigh`, `Abrabam`) and reads ornaments as words. Google's document OCR
reads them far better, but it is much worse than ours on Hebrew (square and
Rashi script) and it merges columns. So our OCR still decides the layout
and reads every Hebrew line; Google's words only replace the text of lines
in translated ("text") segments whose Google words are mostly Latin.

On the Messianic Temple eval (two English spreads with Hebrew verses),
English word F1 went 0.975 -> 0.989 and 0.972 -> 0.983; Hebrew unchanged.
On Dicta's Rashi pages Google alone gets 31% of the words right (ours 98.6%),
which is why it never touches Hebrew.

It is off unless asked for (`--english-ocr google`), sends the page image to
Google, and needs an API key with the Cloud Vision API enabled, read from
the environment (GOOGLE_VISION_API_KEY, GOOGLE_API_KEY or
GOOGLE_CONSOLE_API). Price (2026): first 1,000 pages a month free, then
$1.50 per 1,000. Google's readings are kept beside ours (`text_ocr`).
"""
from __future__ import annotations

import base64
import io
import json
import os
import re

from .layout import join_lines
import urllib.request
from pathlib import Path

URL = "https://vision.googleapis.com/v1/images:annotate?key="
KEY_VARS = ("GOOGLE_VISION_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CONSOLE_API")
LAT = re.compile(r"[A-Za-z]")
HEB = re.compile(r"[א-ת]")


def api_key() -> str | None:
    for v in KEY_VARS:
        if os.environ.get(v):
            return os.environ[v].strip()
    return None


def annotate(img: Path, key: str) -> dict:
    """Google's DOCUMENT_TEXT_DETECTION answer for the page (cached beside the image)."""
    cache = img.with_suffix(".google.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from PIL import Image
    buf = io.BytesIO()
    Image.open(img).convert("RGB").save(buf, "JPEG", quality=93)  # under Vision's 20 MB limit
    body = {"requests": [{"image": {"content": base64.b64encode(buf.getvalue()).decode()},
                          "features": [{"type": "DOCUMENT_TEXT_DETECTION"}],
                          "imageContext": {"languageHints": ["en", "he"]}}]}
    req = urllib.request.Request(URL + key, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            ans = json.loads(r.read())["responses"][0]
    except urllib.error.HTTPError as e:  # never echo the URL: it holds the key
        raise RuntimeError(f"Google Vision answered HTTP {e.code}: {e.read()[:300]!r}") from None
    if "error" in ans:
        raise RuntimeError(f"Google Vision: {ans['error'].get('message')}")
    from . import fileio
    fileio.write_text(cache, json.dumps(ans, ensure_ascii=False))
    return ans


def words(ans: dict) -> list[tuple[float, float, str, str]]:
    """(x centre, y centre, text, break after it) of every word, in Google's reading order."""
    out = []
    for page in ans.get("fullTextAnnotation", {}).get("pages", []):
        for block in page.get("blocks", []):
            for para in block.get("paragraphs", []):
                for w in para.get("words", []):
                    v = w.get("boundingBox", {}).get("vertices", [])
                    if not v:
                        continue
                    xs = [p.get("x", 0) for p in v]
                    ys = [p.get("y", 0) for p in v]
                    syms = w.get("symbols", [])
                    t = "".join(s.get("text", "") for s in syms)
                    br = syms[-1].get("property", {}).get("detectedBreak", {}).get("type", "") if syms else ""
                    out.append(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, t, br))
    return out


def _line_text(ws: list) -> str:
    t = ""
    for _, _, w, br in ws:
        # Google splits punctuation into its own words with no break before it
        t += w + (" " if br else "")
        if br == "HYPHEN":
            t = t.rstrip() + "- "
    return re.sub(r"\s+", " ", t).strip()


def apply(layout: dict, ans: dict) -> dict:
    """Replaces in place the text of Latin lines in translated segments with Google's words."""
    ws = words(ans)
    used: set[int] = set()
    stats = {"lines": 0, "segments": 0}
    for seg in layout["segments"]:
        if seg["kind"] != "text":
            continue
        changed = False
        new = []
        for ln in seg.get("lines", []):
            x0, y0, x1, y1 = ln["bbox"]
            mine = [i for i, (x, y, _, _) in enumerate(ws)
                    if i not in used and x0 - 2 <= x <= x1 + 2 and y0 <= y <= y1]
            g = [ws[i] for i in mine]
            lat = sum(len(LAT.findall(w[2])) for w in g)
            heb = sum(len(HEB.findall(w[2])) for w in g)
            ours = ln["text"] or ""
            # only lines that both readings see as Latin text (never a Hebrew line, never one Google barely read)
            if (lat < 2 or lat < 3 * heb or lat < 0.5 * len(LAT.findall(ours))
                    or len(HEB.findall(ours)) > lat):
                new.append(ours)
                continue
            used.update(mine)
            ln["text_ocr"] = ours
            ln["text"] = _line_text(g)
            new.append(ln["text"])
            stats["lines"] += 1
            changed = True
        if changed:
            seg["text_ocr"] = seg["text"]
            seg["text"] = join_lines(t for t in new if t)
            stats["segments"] += 1
    layout["google_ocr"] = stats
    return stats
