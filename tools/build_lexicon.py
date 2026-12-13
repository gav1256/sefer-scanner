"""Build the Hebrew word-frequency list that lexicon.py uses to correct
misread words.

    python tools/build_lexicon.py OUT.tsv.gz [--refs refs.txt] [--min-count 2]

Counts every Hebrew word (vowel points dropped) in about 200 classical
works fetched from the Sefaria API: the Bavli with Rashi and Tosafot,
Tanakh, the Torah commentaries, Midrash, Shulchan Arukh and its
commentaries, Rambam, responsa and musar. Only Hebrew versions whose
licence lets the counts be shared are used (public domain, CC0, CC-BY,
CC-BY-SA); for each work the first such version is taken, and a work with
none is skipped. The output is a list of words and counts, not text: no
sentence of any book can be read back from it.

Books that contain pages of the Dicta Rashi test set (Ramban on Genesis,
Chayei Adam, Penei Yehoshua) are left out on purpose, so that
tools/eval_dicta_rashi.py measures the correction honestly; a unigram list
barely leaks anyway (Fable's check: 331 vs 332 edits with them in).

The texts are cached in ~/.cache/sefer-ocr/sefaria-lexicon, so a second
run is offline. A full first run fetches about 150 MB and takes some
minutes.
"""
from __future__ import annotations

import collections
import gzip
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sefer_ocr.rashi import cache_dir  # noqa: E402

API = "https://www.sefaria.org/api/"
FREE = {"Public Domain", "CC0", "CC-BY", "CC-BY-SA"}
TAG = re.compile(r"<[^>]+>")
NIKUD = re.compile("[֑-ׇ]")

TALMUD = ["Berakhot.2a-64a", "Shabbat.2a-157b", "Eruvin.2a-105a", "Pesachim.2a-121b", "Yoma.2a-88a",
          "Sukkah.2a-56b", "Beitzah.2a-40b", "Rosh Hashanah.2a-35a", "Taanit.2a-31a", "Megillah.2a-32a",
          "Chagigah.2a-27a", "Yevamot.2a-122b", "Ketubot.2a-112b", "Nedarim.2a-91b", "Gittin.2a-90b",
          "Kiddushin.2a-82b", "Bava Kamma.2a-119b", "Bava Metzia.2a-119a", "Bava Batra.2a-176b",
          "Sanhedrin.2a-113b", "Makkot.2a-24b", "Shevuot.2a-49b", "Avodah Zarah.2a-76b", "Chullin.2a-142a",
          "Niddah.2a-73a", "Sotah.2a-49b", "Zevachim.2a-120b", "Menachot.2a-110a"]
TALMUD_COMM = ["Berakhot.2a-64a", "Shabbat.2a-157b", "Pesachim.2a-121b", "Sukkah.2a-56b",
               "Bava Kamma.2a-119b", "Bava Metzia.2a-119a", "Ketubot.2a-112b", "Kiddushin.2a-82b",
               "Gittin.2a-90b", "Chullin.2a-142a", "Sanhedrin.2a-113b", "Yevamot.2a-122b"]
TANAKH = ["Genesis.1-50", "Exodus.1-40", "Leviticus.1-27", "Numbers.1-36", "Deuteronomy.1-34",
          "Joshua.1-24", "Judges.1-21", "I Samuel.1-31", "II Samuel.1-24", "I Kings.1-22", "II Kings.1-25",
          "Isaiah.1-66", "Jeremiah.1-52", "Ezekiel.1-48", "Psalms.1-150", "Proverbs.1-31", "Job.1-42",
          "Esther.1-10", "Ecclesiastes.1-12", "Song of Songs.1-8", "Ruth.1-4", "Lamentations.1-5",
          "Daniel.1-12", "Hosea.1-14", "Amos.1-9", "Zechariah.1-14"]
CHUMASH = {"Genesis": 50, "Exodus": 40, "Leviticus": 27, "Numbers": 36, "Deuteronomy": 34}
ON = ["Rashi on {b}", "Ramban on {b}", "Kli Yakar on {b}", "Or HaChaim on {b}", "Ibn Ezra on {b}",
      "Sforno on {b}", "Rabbeinu Bahya, {b}", "Alshich on Torah, {b}", "Malbim on {b}", "Chizkuni, {b}",
      "Siftei Chakhamim, {b}"]
OTHER = ["Bereshit Rabbah.1-100", "Shemot Rabbah.1-52", "Vayikra Rabbah.1-37", "Bamidbar Rabbah.1-23",
         "Devarim Rabbah.1-11", "Shir HaShirim Rabbah.1-8", "Eichah Rabbah.1-5", "Kohelet Rabbah.1-12",
         "Esther Rabbah.1-10", "Pirkei DeRabbi Eliezer.1-54", "Mesilat Yesharim.1-26",
         "Kitzur Shulchan Arukh.1-221", "Shulchan Arukh, Orach Chayim.1-697",
         "Shulchan Arukh, Yoreh Deah.1-403", "Shulchan Arukh, Choshen Mishpat.1-427",
         "Shulchan Arukh, Even HaEzer.1-178", "Mishnah Berurah.1-697", "Magen Avraham.1-697",
         "Turei Zahav on Shulchan Arukh, Orach Chayim.1-697", "Shakh on Shulchan Arukh, Yoreh Deah.1-403",
         "Ketzot HaChoshen on Shulchan Arukh, Choshen Mishpat.1-427", "Sefer HaChinukh.1-613",
         "Tanya, Part I; Likkutei Amarim.1-53", "Sefer HaIkkarim, Maamar 1.1-26", "Derashot HaRan.1-12",
         "Akeidat Yitzchak.1-105", "Teshuvot HaRashba part I.1-1255", "Teshuvot HaRosh.1-108",
         "Noda BiYehudah I, Orach Chayim.1-35", "Responsa Chatam Sofer, Orach Chayim.1-208",
         "Midrash Tehillim.1-150", "Yalkut Shimoni on Torah.1-963", "Sefer Chasidim.1-1178",
         "Shaarei Teshuvah.1-4", "Kuzari.1-5", "Guide for the Perplexed, Part 1.1-76"]
TANCHUMA = ["Bereshit", "Noach", "Lech Lecha", "Vayera", "Shemot", "Vaera", "Bo", "Beshalach", "Yitro",
            "Mishpatim", "Kedoshim", "Emor", "Bamidbar", "Korach", "Devarim", "Nitzavim"]
RAMBAM = ["Sabbath.1-30", "Repentance.1-10", "Prayer and the Priestly Blessing.1-15",
          "Shofar, Sukkah and Lulav.1-8", "Leavened and Unleavened Bread.1-8",
          "Robbery and Lost Property.1-18", "Murderer and the Preservation of Life.1-13",
          "Kings and Wars.1-12", "Forbidden Foods.1-17", "Marriage.1-25", "Divorce.1-13", "Sales.1-30",
          "Foundations of the Torah.1-10", "Human Dispositions.1-7", "Testimony.1-22",
          "The Sanhedrin and the Penalties within their Jurisdiction.1-26"]
# books with pages in the Dicta Rashi test set: never counted (see above)
EXCLUDE = ("Ramban on Genesis", "Chayei Adam", "Penei Yehoshua")


def default_refs() -> list[str]:
    refs = TALMUD + [f"{c} on {r}" for r in TALMUD_COMM for c in ("Rashi", "Tosafot")] + TANAKH
    refs += [p.format(b=b) + f".1-{n}" for b, n in CHUMASH.items() for p in ON]
    refs += OTHER + [f"Midrash Tanchuma, {p}.1-30" for p in TANCHUMA]
    refs += [f"Mishneh Torah, {r}" for r in RAMBAM]
    return [r for r in refs if not r.startswith(EXCLUDE)]


def _get(url: str):
    for a in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001 - network: retry, then give up on this work
            err = e
            time.sleep(2 + 3 * a)
    print(f"  failed: {url}: {err}", flush=True)
    return None


def free_version(index: str) -> tuple[str, str] | None:
    """(versionTitle, licence) of the first Hebrew version of INDEX that may be shared."""
    vs = _get(API + "texts/versions/" + urllib.parse.quote(index))
    for v in vs if isinstance(vs, list) else []:
        if isinstance(v, dict) and v.get("language") == "he" and v.get("license") in FREE:
            return v["versionTitle"], v["license"]
    return None


def fetch(ref: str, cache: Path) -> dict | None:
    key = cache / (re.sub(r"[^\w.,-]+", "_", ref) + ".json")
    if key.exists():
        return json.loads(key.read_text(encoding="utf-8"))
    index = ref.rsplit(".", 1)[0]
    v = free_version(index)
    if not v:
        print(f"  {index}: no Hebrew version with a shareable licence, skipped", flush=True)
        out = {"ref": ref, "version": None, "license": None, "text": []}
    else:
        d = _get(API + "v3/texts/" + urllib.parse.quote(ref) + "?version="
                 + urllib.parse.quote("hebrew|" + v[0]) + "&return_format=text_only")
        if d is None:
            return None
        vs = [x for x in d.get("versions", []) if x.get("language") == "he"]
        out = {"ref": ref, "version": v[0], "license": v[1], "text": vs[0]["text"] if vs else []}
    key.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def flat(t) -> list[str]:
    if isinstance(t, str):
        return [t]
    return [x for s in t or [] for x in flat(s)]


def words(s: str) -> list[str]:
    s = NIKUD.sub("", html.unescape(TAG.sub(" ", s)))
    return re.findall("[א-ת]+", s)


def main(argv: list[str]) -> None:
    if not argv or argv[0].startswith("-"):
        raise SystemExit(__doc__)
    out = Path(argv[0])
    refs = default_refs()
    if "--refs" in argv:
        refs = [r.strip() for r in Path(argv[argv.index("--refs") + 1]).read_text(encoding="utf-8").splitlines() if r.strip()]
    minc = int(argv[argv.index("--min-count") + 1]) if "--min-count" in argv else 2
    cache = cache_dir().parent / "sefaria-lexicon"
    cache.mkdir(parents=True, exist_ok=True)
    counts: collections.Counter = collections.Counter()
    lic: collections.Counter = collections.Counter()
    with ThreadPoolExecutor(4) as ex:
        for ref, d in zip(refs, ex.map(lambda r: fetch(r, cache), refs)):
            if not d or not d["version"]:
                continue
            n = 0
            for seg in flat(d["text"]):
                w = words(seg)
                counts.update(w)
                n += len(w)
            lic[d["license"]] += n
            print(f"{ref}: {n} words ({d['version']}, {d['license']})", flush=True)
    kept = sorted(((w, c) for w, c in counts.items() if c >= minc), key=lambda x: (-x[1], x[0]))
    with gzip.open(out, "wt", encoding="utf-8") as f:
        f.write(f"# Hebrew word counts from Sefaria ({sum(counts.values())} tokens; licences by tokens: "
                f"{dict(lic)}); built by sefer-scanner tools/build_lexicon.py\n")
        for w, c in kept:
            f.write(f"{w}\t{c}\n")
    print(f"{len(kept)} words (count >= {minc}) from {sum(counts.values())} tokens -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
