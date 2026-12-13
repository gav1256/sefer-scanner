"""Score extractor 3 (lines, streams, reading order, paragraphs, roles,
running heads, page links, OCR) against the synthetic ground truth.

python tools/layout_corpus/eval_layout.py SYNTH_DIR WORK_DIR [--json out.json]

WORK_DIR/<book> is the work folder of each synthetic book, made with
python -m sefer_ocr extract -o WORK_DIR/<book> --source Hebrew
--target English SYNTH_DIR/<book>/p*.jpg (OMP_THREAD_LIMIT=1 when several
run at once).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:  # the running-head rules (sizes.py) are in Preserved-Translations, if installed
    from preserved_translations import sizes  # noqa: E402
except ImportError:  # pragma: no cover
    sizes = None

NIKUD = re.compile(r"[֑-ׇ]")
PUNCT = re.compile(r"[^א-ת0-9a-zA-Z ]")


def norm(t):
    return " ".join(PUNCT.sub(" ", NIKUD.sub("", t or "")).split())


def cover(g, e):
    """Share of the ground-truth box g covered by the extracted box e."""
    ix = max(0, min(g[2], e[2]) - max(g[0], e[0]))
    iy = max(0, min(g[3], e[3]) - max(g[1], e[1]))
    a = max(1, (g[2] - g[0]) * (g[3] - g[1]))
    return ix * iy / a


def ext_lines(lay):
    """Extracted lines in reading order: (index, line, seg, stream, para)."""
    segs = {s["id"]: s for s in lay["segments"]}
    paras = {p["id"]: p for p in lay["paragraphs"]}
    out, seen = [], set()
    for st in lay["streams"]:
        for pid in st["paragraphs"]:
            for sid in paras[pid]["segs"]:
                s = segs[sid]
                seen.add(sid)
                for l in s["lines"]:
                    out.append((len(out), l, s, st["id"], pid))
    for s in lay["segments"]:  # segments outside streams (heads...)
        if s["id"] not in seen:
            for l in s["lines"]:
                out.append((len(out), l, s, s.get("stream") or "-", s.get("para") or s["id"]))
    return out


def score_page(gt, lay, links_from, links_to, key):
    E = ext_lines(lay)
    G = gt["lines"]
    match = []  # per gt line: best ext index or None
    for g in G:
        best, bc = None, 0.0
        for i, l, *_ in E:
            c = cover(g["bbox"], l["bbox"])
            if c > bc:
                best, bc = i, c
        match.append(best if bc >= 0.5 else None)
    m = Counter()
    # lines
    for g, mi in zip(G, match):
        m["gt_lines"] += 1
        m["found"] += mi is not None
    # an extracted line that holds lines of two ground-truth streams
    by_ext = defaultdict(set)
    for g, mi in zip(G, match):
        if mi is not None:
            by_ext[mi].add(g["stream"])
    m["ext_lines"] = len(E)
    # an extracted line that holds two ground-truth lines side by side
    # (read across a column gutter)
    # Only body and heading lines count: the ground truth stores a head row
    # (running title, page number, column titles) as separate lines, and an
    # extracted head row that holds them is counted on its own.
    side = defaultdict(list)
    for g, mi in zip(G, match):
        if mi is not None:
            side[mi].append((g["bbox"], g["role"] in ("body", "heading")))

    def apart(v):
        return any(a[2] < b[0] or b[2] < a[0] for a in v for b in v)
    m["ext_across_cols"] = sum(apart([b for b, body in v if body]) for v in side.values())
    m["ext_head_row_joined"] = sum(apart([b for b, body in v if not body]) and not apart([b for b, body in v if body])
                                   for v in side.values())
    m["ext_cross_stream"] = sum(len(v) > 1 for v in by_ext.values())
    # streams: map each ext stream to its majority gt stream
    body = [(g, mi) for g, mi in zip(G, match) if g["role"] in ("body", "heading") and mi is not None]
    votes = defaultdict(Counter)
    for g, mi in body:
        votes[E[mi][3]][g["stream"]] += 1
    major = {es: c.most_common(1)[0][0] for es, c in votes.items()}
    for g, mi in body:
        m["stream_n"] += 1
        m["stream_ok"] += major.get(E[mi][3]) == g["stream"]
    # a gt stream spread over several ext streams (>=3 lines each)
    per_gt = defaultdict(Counter)
    for g, mi in body:
        per_gt[g["stream"]][E[mi][3]] += 1
    m["gt_streams"] = len(per_gt)
    m["gt_stream_split"] = sum(sum(1 for n in c.values() if n >= 3) > 1 for c in per_gt.values())
    # reading order and paragraphs within each gt stream
    seqs = defaultdict(list)
    for g, mi in zip(G, match):
        if g["role"] == "body":
            seqs[g["stream"]].append((g, mi))
    for st, seq in seqs.items():
        for (g1, m1), (g2, m2) in zip(seq, seq[1:]):
            if m1 is None or m2 is None:
                continue
            if m1 == m2:  # one ext line holds both (merged): order unknown
                m["order_merged"] += 1
                continue
            m["order_n"] += 1
            m["order_ok"] += m2 > m1
            gbreak = g1["para"] != g2["para"]
            ebreak = E[m1][4] != E[m2][4]
            new_col = abs(g2["bbox"][1] - g1["bbox"][1]) > 3 * (g1["bbox"][3] - g1["bbox"][1]) or \
                g2["bbox"][1] < g1["bbox"][1]
            m["para_tp"] += gbreak and ebreak
            m["para_fp"] += ebreak and not gbreak
            m["para_fn"] += gbreak and not ebreak
            if new_col and not gbreak:
                m["coljoin_n"] += 1
                m["coljoin_ok"] += not ebreak
    # roles
    role_of = {"head": "head", "pageno": "head", "coltitle": "head", "heading": "heading", "body": ""}
    for g, mi in zip(G, match):
        if mi is None:
            continue
        want = role_of[g["role"]]
        got = E[mi][2].get("role") or ""
        got = "head" if got in ("head", "foot") else got
        m[f"role_{want or 'body'}_n"] += 1
        m[f"role_{want or 'body'}_ok"] += got == want
        if got == "head" and want != "head":
            m["role_false_head"] += 1
        if got == "heading" and want != "heading":
            m["role_false_heading"] += 1
    # OCR: one gt line to one ext line
    cnt = Counter(mi for mi in match if mi is not None)
    for g, mi in zip(G, match):
        if mi is None or cnt[mi] != 1:
            continue
        a, b = norm(g["text"]), norm(E[mi][1].get("text"))
        fam = "rashi" if g["stream"] in ("rashi", "tosafot") or g.get("font", "").startswith("rashi") else "square"
        m[f"cer_{fam}_chars"] += len(a)
        m[f"cer_{fam}_err"] += Levenshtein.distance(a, b)
    # running head: phrase from the head pieces in the source's reading order
    if sizes is None:
        return m, match
    lay2 = json.loads(json.dumps(lay))
    for s in lay2["segments"]:
        s["he"] = s.get("text") or ""
    rows = sizes.head_rows(lay2)
    want = norm(gt["head_phrase"]).split()
    got_rows = [norm(" ".join(s["he"] for s in r["pieces"])).split() for r in rows]
    m["head_n"] += 1
    # the row with most words in common with the gt phrase
    best = max(got_rows, key=lambda r: len(set(r) & set(want)), default=[])
    common = [w for w in best if w in want]
    m["head_words_found"] += len(set(common))
    m["head_words"] += len(want)
    m["head_order_ok"] += common == [w for w in want if w in common] and len(set(common)) >= len(want) - 1
    nums = [s for r in rows for s in r["numbers"]]
    m["pageno_n"] += 1
    m["pageno_peeled"] += any(norm(s["he"]) for s in nums)
    # cross-page links for the main stream(s)
    return m, match


def gt_links(gts):
    """(page key, gt para) pairs that should be linked: a paragraph whose
    lines are on two consecutive pages."""
    out = set()
    for a, b in zip(gts, gts[1:]):
        pa = {l["para"] for l in a[1]["lines"] if l["role"] == "body"}
        pb = {l["para"] for l in b[1]["lines"] if l["role"] == "body"}
        for p in pa & pb:
            out.add((a[0], b[0], p))
    return out


def main(synth, work, out_json=None):
    total = defaultdict(Counter)
    per_page = []
    for bd in sorted(p for p in Path(synth).iterdir() if p.is_dir()):
        wd = Path(work) / bd.name
        gts = [(gp.name.split(".")[0], json.loads(gp.read_text(encoding="utf-8"))) for gp in sorted(bd.glob("p*.gt.json"))]
        flow = json.loads((wd / "flow.json").read_text(encoding="utf-8")) if (wd / "flow.json").exists() else {"links": []}
        links = {(a.split("/")[0], b.split("/")[0], a.split("/")[1], b.split("/")[1]) for a, b in flow["links"]}
        matches = {}
        for key, gt in gts:
            lp = wd / "layout" / f"{key}.json"
            if not lp.exists():
                continue
            lay = json.loads(lp.read_text(encoding="utf-8"))
            m, match = score_page(gt, lay, None, None, key)
            matches[key] = (gt, lay, match)
            fam = gt["family"]
            total[fam].update(m)
            total["ALL"].update(m)
            per_page.append({"book": bd.name, "page": key, **m})
        # page links: the gt paragraph's last line on page a and first on page b
        for a, b, p in gt_links(gts):
            if a not in matches or b not in matches:
                continue
            fam = matches[a][0]["family"]
            total[fam]["link_n"] += 1
            total["ALL"]["link_n"] += 1
            ea = [ext_lines(matches[a][1])[mi][4] for g, mi in zip(matches[a][0]["lines"], matches[a][2])
                  if g["para"] == p and mi is not None]
            eb = [ext_lines(matches[b][1])[mi][4] for g, mi in zip(matches[b][0]["lines"], matches[b][2])
                  if g["para"] == p and mi is not None]
            ok = bool(ea and eb) and (a, b, ea[-1], eb[0]) in links
            total[fam]["link_ok"] += ok
            total["ALL"]["link_ok"] += ok
        n_links = len(links)
        total[gts[0][1]["family"]]["link_pred"] += n_links
        total["ALL"]["link_pred"] += n_links

    def pct(a, b):
        return f"{100 * a / b:5.1f}%" if b else "   - "

    rows = []
    for fam, m in sorted(total.items()):
        p = m["para_tp"] / max(1, m["para_tp"] + m["para_fp"])
        r = m["para_tp"] / max(1, m["para_tp"] + m["para_fn"])
        rows.append({
            "family": fam,
            "lines found": pct(m["found"], m["gt_lines"]),
            "lines across streams": pct(m["ext_cross_stream"], m["ext_lines"]),
            "lines across columns": pct(m["ext_across_cols"], m["ext_lines"]),
            "head rows joined": m["ext_head_row_joined"],
            "stream right": pct(m["stream_ok"], m["stream_n"]),
            "streams split": f"{m['gt_stream_split']}/{m['gt_streams']}",
            "order right": pct(m["order_ok"], m["order_n"]),
            "para break F1": f"{200 * p * r / max(1e-9, p + r):5.1f}",
            "column join": pct(m["coljoin_ok"], m["coljoin_n"]),
            "page link recall": pct(m["link_ok"], m["link_n"]),
            "links predicted/true": f"{m['link_pred']}/{m['link_n']}",
            "head role": pct(m["role_head_ok"], m["role_head_n"]),
            "heading role": pct(m["role_heading_ok"], m["role_heading_n"]),
            "false heads": m["role_false_head"],
            "false headings": m["role_false_heading"],
            "head words found": pct(m["head_words_found"], m["head_words"]),
            "head order right": pct(m["head_order_ok"], m["head_n"]),
            "page no peeled": pct(m["pageno_peeled"], m["pageno_n"]),
            "CER square": pct(m["cer_square_err"], m["cer_square_chars"]),
            "CER rashi": pct(m["cer_rashi_err"], m["cer_rashi_chars"]),
        })
    keys = list(rows[0])
    for k in keys:
        print(f"{k:22s}" + "".join(f"{str(r[k]):>14s}" for r in rows))
    if out_json:
        Path(out_json).write_text(json.dumps({"summary": rows, "pages": per_page}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[3] if len(a) > 3 and a[2] == "--json" else None)
