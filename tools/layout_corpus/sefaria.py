"""Fetch and cache texts from Sefaria (the only text source used for the
synthetic corpus). Texts are cached under CACHE, outside any repo."""
import html
import os
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

CACHE = Path(os.environ.get("SEFARIA_CACHE", Path.home() / ".cache" / "sefaria-texts"))
NIKUD = re.compile(r"[֑-ׇ]")
TAG = re.compile(r"<[^>]+>")


def fetch(ref: str, version: str = "hebrew", lang: str = "he") -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    key = CACHE / (re.sub(r"[^\w.,-]+", "_", f"{ref}__{version}") + ".json")
    if key.exists():
        return json.loads(key.read_text(encoding="utf-8"))
    url = ("https://www.sefaria.org/api/v3/texts/" + urllib.parse.quote(ref) +
           "?version=" + urllib.parse.quote(version) + "&return_format=text_only")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                d = json.loads(r.read())
            break
        except Exception:
            time.sleep(2 + 3 * attempt)
    else:
        raise RuntimeError(url)
    vs = [v for v in d.get("versions", []) if v.get("language") == lang]
    out = {"ref": ref, "version": vs[0]["versionTitle"] if vs else None,
           "license": vs[0].get("license") if vs else None, "text": vs[0]["text"] if vs else []}
    key.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    time.sleep(0.3)
    return out


def flat(t) -> list[str]:
    if isinstance(t, str):
        return [t]
    return [x for s in t for x in flat(s)]


def clean(s: str, keep_nikud=False) -> str:
    s = html.unescape(TAG.sub("", s))
    s = re.sub(r"\{[^}]*\}|\[[^\]]{0,3}\]", "", s)  # parasha markers {פ}
    s = re.sub(r"[\u0591-\u05af\u05bd\u05c0\u05c3]", lambda m: "" if m.group() != "\u05c3" else ":", s)  # cantillation
    if not keep_nikud:
        s = NIKUD.sub("", s)
    s = s.replace("־", " ").replace("‏", "").replace("‎", "")
    return " ".join(s.split())


def paragraphs(ref, version="hebrew", keep_nikud=False, lang="he") -> list[str]:
    return [c for c in (clean(x, keep_nikud) for x in flat(fetch(ref, version, lang)["text"])) if c]
