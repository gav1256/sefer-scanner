"""One command for the regression sets: read each set that is present with
the engine as it is now, score it, and compare the numbers with the stored
baseline (tools/baseline.json). Exit status 1 when a metric got worse by
more than its tolerance, 0 otherwise.

    python tools/regress.py                      # every set that is present
    python tools/regress.py --synth /tmp/syn     # synthetic pages already made
    python tools/regress.py --scans DIR          # the formats set's page images
    python tools/regress.py --update             # store the numbers as the new baseline

Sets:
  synth    synthetic sefer pages with exact truth (--synth DIR, or made by the
           private page generator when SEFER_OCR_TRAINING names its folder),
           scored by tools/layout_corpus/eval_layout.py.
  formats  tools/eval_formats.py: needs the page images (--scans or
           SEFER_OCR_FORMATS_SCANS) and its cached reference texts.
  vilna    tools/eval_vilna.py: 30 scans of the Vilna Shas against Sefaria's text
           of the daf. Besides the error rates it stores how the lines are FILED
           (pages found as Talmud pages, the share of a stream's lines that are
           of its own text, margin notes filed with a text) and in which ORDER
           they are read: a change of the line finder or of the page analysis
           can lose Talmud pages without moving any error rate. Read only when
           the scans and texts are in the cache already (a run of the eval puts
           them there), or with --fetch.
  bomberg  the same on 18 scans of the Venice printing (--sets bomberg; not
           one of the default sets).
           Both keep the names of the pages not found as Talmud pages: a page
           lost is named, even when another found makes up the count.
A set whose inputs are not there is skipped and says so. Each set is read
into a fresh work folder with --adapt off. Only numbers are stored in the
baseline: no page images, no book text.

Seconds per page are stored and shown; they depend on the machine, so they
fail the run only with --time-tolerance (e.g. 1.5 = half again as slow).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("baseline.json")

# metric -> (which way is better, how much worse it may get). Percent points,
# counts or F1 points, as the evals print them. The sets are read the same
# way every time, so these only leave room for a page or two changing.
SYNTH_RULES = {
    "lines found": ("up", 0.3), "stream right": ("up", 0.5), "order right": ("up", 0.5),
    "para break F1": ("up", 0.5), "column join": ("up", 3.0), "page link recall": ("up", 5.0),
    "head role": ("up", 1.5), "heading role": ("up", 1.5), "head words found": ("up", 1.0),
    "head order right": ("up", 1.5), "page no peeled": ("up", 1.5),
    "lines across streams": ("down", 0.2), "lines across columns": ("down", 0.2),
    "head rows joined": ("down", 2), "streams split": ("down", 1), "false heads": ("down", 2),
    "false headings": ("down", 2), "CER square": ("down", 0.05), "CER rashi": ("down", 0.1),
}
FORMATS_RULES = {"CER": ("down", 0.15), "matched": ("up", 1.0), "lexicon": ("up", 0.5)}
# Talmud pages: one page no longer found as a Talmud page is a regression
# (the count has no room at all); purity and order move by 0.1 to 0.2 when
# a handful of lines changes stream, the notes by a few lines. Text lines
# filed outside the central text and the commentaries (as margin notes or
# footnotes) are counted too: purity and order see only the lines left in
# those streams, and look BETTER when a column of commentary leaves them.
TALMUD_RULES = {"talmud pages": ("up", 0), "purity": ("up", 0.5), "notes in text streams": ("down", 15),
                "text in other streams": ("down", 15),
                "order follow": ("up", 0.3), "order in sequence": ("up", 0.3),
                "line CER": ("down", 0.05), "chunk CER": ("down", 0.04), "coverage": ("up", 0.7)}
FAMILY_SLACK = 2.0     # a single family has fewer pages: twice the tolerance of the whole set


def number(v) -> float | None:
    """The number in an eval's cell: 97.6 from ' 97.6%', 1 from '1/114',
    None from '   - ' (nothing to count)."""
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d+(?:\.\d+)?", str(v))
    return float(m.group()) if m else None


def compare(base: dict, now: dict, rules: dict, time_tolerance: float | None = None) -> list[str]:
    """Regressions of one set: metrics of NOW worse than BASE by more than
    the rule allows. Metric names are 'family/metric'; rows named ALL (or
    with no family) get the plain tolerance, single families FAMILY_SLACK
    times it. A metric missing now, or with nothing counted, is a regression;
    metrics new since the baseline are not compared."""
    bad = []
    for name, b in base["metrics"].items():
        fam, _, metric = name.rpartition("/")
        rule = rules.get(metric)
        if rule is None or b is None:
            continue
        way, tol = rule
        if fam not in ("", "ALL"):
            tol *= FAMILY_SLACK
        n = now["metrics"].get(name)
        if n is None:
            bad.append(f"{name}: was {b}, now missing")
        elif (b - n if way == "up" else n - b) > tol + 1e-9:
            bad.append(f"{name}: {b} -> {n} (allowed {'-' if way == 'up' else '+'}{tol:g})")
    # Talmud sets: the pages not found as Talmud pages, by name (a page lost
    # while another is gained leaves the count as it was)
    if base.get("not_talmud") is not None and now.get("not_talmud") is not None:
        lost = sorted(set(now["not_talmud"]) - set(base["not_talmud"]))
        if lost:
            bad.append(f"no longer found as Talmud pages: {', '.join(lost)}")
    if time_tolerance and base.get("seconds_per_page") and now.get("seconds_per_page"):
        if now["seconds_per_page"] > time_tolerance * base["seconds_per_page"]:
            bad.append(f"seconds/page: {base['seconds_per_page']} -> {now['seconds_per_page']} "
                       f"(allowed x{time_tolerance:g})")
    return bad


def git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def run_synth(synth: Path | None, work: Path, workers: int | None, books: list[str] | None) -> dict | str:
    """Read and score the synthetic pages; a string says why it was skipped."""
    sys.path.insert(0, str(ROOT / "tools" / "layout_corpus"))
    sys.path.insert(0, str(ROOT))
    from sefer_ocr.cli import main as cli_main
    if synth is None:
        gen = os.environ.get("SEFER_OCR_TRAINING")
        if not gen or not (Path(gen) / "tools" / "layout_corpus" / "synth.py").exists():
            return "no --synth pages, and SEFER_OCR_TRAINING does not name the page generator's folder"
        sys.path.insert(0, str(Path(gen) / "tools" / "layout_corpus"))
        synth = work / "synth-pages"
        try:
            import synth as make
            make.main(synth)
        except Exception as e:    # no fonts, or no cached texts and no network
            return f"could not make the pages ({type(e).__name__}: {e})"
    if not synth.is_dir():
        return f"{synth} is not a folder"
    dirs = sorted(d for d in synth.iterdir() if d.is_dir() and list(d.glob("p*.gt.json")))
    if books:
        dirs = [d for d in dirs if d.name in books]
    if not dirs:
        return f"no synthetic books in {synth}"
    try:
        import eval_layout
    except ImportError as e:     # it needs rapidfuzz
        return f"the layout eval cannot be loaded ({e})"
    out = work / "synth-work"
    if out.exists():
        shutil.rmtree(out)
    # the eval scores every book folder it finds: give it only the ones read
    view = work / "synth-view"
    if view.exists():
        shutil.rmtree(view)
    view.mkdir(parents=True)
    pages, t0 = 0, time.time()
    for d in dirs:
        imgs = sorted(d.glob("p*.jpg"))
        pages += len(imgs)
        (view / d.name).mkdir()
        for g in d.glob("p*.gt.json"):
            shutil.copy(g, view / d.name / g.name)
        args = ["extract", "-o", str(out / d.name), "--source", "Hebrew", "--target", "English", "--adapt", "off"]
        if workers:
            args += ["--workers", str(workers)]
        with contextlib.redirect_stdout(io.StringIO()):
            cli_main(args + [str(i) for i in imgs])
        print(f"  read {d.name} ({len(imgs)} pages)", flush=True)
    secs = time.time() - t0
    res = work / "synth-eval.json"
    with contextlib.redirect_stdout(io.StringIO()):
        eval_layout.main(str(view), str(out), str(res))
    scored = json.loads(res.read_text(encoding="utf-8"))
    rows = scored["summary"]
    metrics = {f"{r['family']}/{k}": number(v) for r in rows for k, v in r.items() if k in SYNTH_RULES}
    # the eval prints error rates to one decimal; over all pages, keep three
    for k in ("square", "rashi"):
        chars = sum(pg.get(f"cer_{k}_chars", 0) for pg in scored["pages"])
        if chars:
            metrics[f"ALL/CER {k}"] = round(100 * sum(pg.get(f"cer_{k}_err", 0) for pg in scored["pages"]) / chars, 3)
    return {"config": {"books": [d.name for d in dirs], "pages": pages},
            "metrics": metrics, "seconds_per_page": round(secs / max(1, pages), 2)}


def run_formats(scans: Path | None, work: Path, workers: int | None) -> dict | str:
    scans = scans or (Path(os.environ["SEFER_OCR_FORMATS_SCANS"]) if os.environ.get("SEFER_OCR_FORMATS_SCANS") else None)
    if scans is None or not scans.is_dir():
        return "the page images are not here (--scans DIR or SEFER_OCR_FORMATS_SCANS)"
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT))
    try:
        import eval_formats
    except ImportError as e:
        return f"the formats eval cannot be loaded ({e})"
    man = json.loads(eval_formats.MANIFEST.read_text(encoding="utf-8"))
    have = [f for f, ps in man["families"].items() if all((scans / p["file"]).exists() for p in ps)]
    if not have:
        return f"none of the set's page images are in {scans}"
    out = work / "formats-work"
    if out.exists():
        shutil.rmtree(out)
    buf = io.StringIO()
    args = ["--scans", str(scans), "--work", str(out), "--families", ",".join(have), "--adapt", "off"]
    if workers:
        args += ["--workers", str(workers)]
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        eval_formats.main(args)
    secs = time.time() - t0
    report = json.loads(buf.getvalue().strip().splitlines()[-1])
    pages = sum(len(man["families"][f]) for f in report)
    metrics = {f"{fam}/{k}": number(v) for fam, r in report.items() for k, v in r.items() if k in FORMATS_RULES}
    return {"config": {"families": sorted(report), "pages": pages},
            "metrics": metrics, "seconds_per_page": round(secs / max(1, pages), 2)}


def talmud_metrics(report: dict) -> dict:
    """The numbers of an eval_vilna report that are kept and compared."""
    m = {"ALL/line CER": report["line"]["CER"], "ALL/chunk CER": report["chunk"]["CER"]}
    for k in ("gemara", "rashi", "tosafot"):
        m[f"{k}/line CER"] = report["line"][k]["CER"]
        m[f"{k}/chunk CER"] = report["chunk"][k]["CER"]
        m[f"{k}/coverage"] = report["line"][k]["coverage"]
    st, order = report["streams"], report["order"]
    m.update({"ALL/talmud pages": st["talmud_pages"], "ALL/purity": st["purity"],
              "ALL/notes in text streams": st["notes_in_text_streams"],
              "ALL/text in other streams": st["text_in_other_streams"],
              "ALL/order follow": order["follow"], "ALL/order in sequence": order["in_sequence"]})
    return {k: number(v) for k, v in m.items()}


def run_talmud(edition: str, work: Path, workers: int | None, fetch: bool, score_only: bool) -> dict | str:
    """Read and score the Talmud scans of EDITION (vilna or bomberg)."""
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT))
    try:
        import eval_vilna
    except ImportError as e:     # it needs rapidfuzz
        return f"the Talmud eval cannot be loaded ({e})"
    missing = eval_vilna.not_cached(edition)
    if missing and not fetch:
        return (f"{len(missing)} of the scans are not in the cache (run tools/eval_vilna.py"
                f"{' --edition bomberg' if edition == 'bomberg' else ''} once, or give --fetch)")
    out = work / f"{edition}-work"
    args = ["--edition", edition, "--work", str(out)]
    if score_only:
        if not (out / "layout").is_dir():
            return f"--score-only: no pages read in {out}"
        args.append("--score-only")
    else:
        if out.exists():
            shutil.rmtree(out)
        args += ["--adapt", "off"] + (["--workers", str(workers)] if workers else [])
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            report = eval_vilna.evaluate(args)
    except OSError as e:         # no network for a scan or a text
        return f"could not get the pages ({type(e).__name__}: {e})"
    pages = report["streams"]["of"]
    return {"config": {"edition": edition, "pages": pages}, "metrics": talmud_metrics(report),
            "not_talmud": sorted(report["streams"].get("not_talmud") or []),
            "seconds_per_page": None if score_only else round((time.time() - t0) / max(1, pages), 2)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", default="synth,formats,vilna")
    ap.add_argument("--synth", type=Path, help="folder of synthetic books already made (else they are made)")
    ap.add_argument("--books", default="", help="synthetic books to read, comma separated (default: all)")
    ap.add_argument("--scans", type=Path, help="page images of the formats set")
    ap.add_argument("--fetch", action="store_true", help="vilna, bomberg: download scans and texts that are not cached")
    ap.add_argument("--score-only", action="store_true",
                    help="vilna, bomberg: score the pages already read in the --work folder")
    ap.add_argument("--work", type=Path, help="scratch folder (default: a temporary one, removed afterwards)")
    ap.add_argument("--workers", type=int, default=None, help="pages read at once (see sefer-ocr extract)")
    ap.add_argument("--baseline", type=Path, default=BASELINE)
    ap.add_argument("--update", action="store_true", help="store this run as the baseline")
    ap.add_argument("--json", type=Path, help="also write this run's numbers here")
    ap.add_argument("--time-tolerance", type=float, default=None)
    a = ap.parse_args(argv)
    tmp = None if a.work else tempfile.TemporaryDirectory()
    work = a.work or Path(tmp.name)
    work.mkdir(parents=True, exist_ok=True)
    rules = {"synth": SYNTH_RULES, "formats": FORMATS_RULES, "vilna": TALMUD_RULES, "bomberg": TALMUD_RULES}
    now: dict = {}
    try:
        for name in [s for s in a.sets.split(",") if s]:
            print(f"{name}:", flush=True)
            if name == "synth":
                r = run_synth(a.synth, work, a.workers, [b for b in a.books.split(",") if b] or None)
            elif name == "formats":
                r = run_formats(a.scans, work, a.workers)
            elif name in ("vilna", "bomberg"):
                r = run_talmud(name, work, a.workers, a.fetch, a.score_only)
            else:
                r = "no such set"
            if isinstance(r, str):
                print(f"  skipped: {r}")
            else:
                now[name] = r
                print(f"  {r['config']['pages']} pages" + (f", {r['seconds_per_page']} s/page" if r["seconds_per_page"] else ""))
    finally:
        if tmp:
            tmp.cleanup()
    run = {"git": git_sha(), "sets": now}
    if a.json:
        a.json.write_text(json.dumps(run, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    base = json.loads(a.baseline.read_text(encoding="utf-8")) if a.baseline.exists() else {"sets": {}}
    if a.update:
        base["sets"].update(now)     # sets not run keep their stored numbers
        base["git"] = run["git"]
        a.baseline.write_text(json.dumps(base, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"baseline written: {a.baseline} ({', '.join(now) or 'nothing run'})")
        return 0
    status = 0
    for name, r in now.items():
        b = base["sets"].get(name)
        if b is None:
            print(f"{name}: no baseline yet (run with --update)")
            continue
        if b["config"] != r["config"]:
            print(f"{name}: not the pages the baseline was made on ({b['config']['pages']} pages there, "
                  f"{r['config']['pages']} here): not compared")
            status = max(status, 2)
            continue
        bad = compare(b, r, rules[name], a.time_tolerance)
        better = [k for k, v in r["metrics"].items() if v is not None and b["metrics"].get(k) is not None
                  and v != b["metrics"][k] and k.rpartition("/")[2] in rules[name]]
        print(f"{name}: {'REGRESSION' if bad else 'ok'} against {base.get('git') or 'baseline'} "
              f"({len(b['metrics'])} metrics, {len(better)} changed; "
              f"{b.get('seconds_per_page')} -> {r['seconds_per_page']} s/page)")
        for k in better:
            print(f"  changed  {k}: {b['metrics'][k]} -> {r['metrics'][k]}")
        if b.get("not_talmud") is not None and r.get("not_talmud") is not None:
            found = sorted(set(b["not_talmud"]) - set(r["not_talmud"]))
            if found:
                print(f"  changed  now found as Talmud pages: {', '.join(found)}")
        for line in bad:
            print(f"  WORSE    {line}")
        if bad:
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
