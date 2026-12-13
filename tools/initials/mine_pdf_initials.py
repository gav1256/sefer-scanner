"""Find decorated initials (drop caps, framed initial words) in scanned
PDFs that carry a text layer (HebrewBooks, archive scans), crop them and
guess their label from the text layer, for the real test set of the
initials classifier.

python tools/initials/mine_pdf_initials.py OUT_DIR PDF_OR_DIR [...] [--dpi 110] [--crop-dpi 300] [--max-pages 0]

A candidate is an ink blob (after closing the pattern's gaps) 1.8-7 text
lines tall, about square (or up to 4x wide for a framed word), with dense
but not solid ink, few text-layer words inside it, and text starting right
beside it (to its left in a right-to-left book) near its top. For each one
OUT_DIR/crops/<book>_p<page>_<n>.png is written (the box at --crop-dpi) and
OUT_DIR/candidates.jsonl gets: file, page, bbox (PDF points), the text-layer
words inside the box ("inside"), the first word of the line beside it
("next"), and a label guess (the inside letter, else empty). A contact
sheet OUT_DIR/sheet_NN.png shows 48 crops at a time for checking by eye.
Single-threaded and light on memory; run it at low priority.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np


def page_candidates(page, dpi):
    import fitz
    words = page.get_text("words")
    if len(words) < 10:
        return []
    s = dpi / 72.0
    lh_pt = statistics.median(w[3] - w[1] for w in words)
    lh = lh_pt * s
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    g = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    b = (g < 140).astype(np.uint8)
    k = max(3, int(0.25 * lh) | 1)
    bc = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(bc, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if not (1.8 * lh <= h <= 7 * lh and 0.55 * h <= w <= 4 * h):
            continue
        dens = b[y:y + h, x:x + w].mean()
        if not 0.18 <= dens <= 0.85:
            continue
        # a big letter or a frame: one ink piece at least half the box's
        # height; and not a patch of body text (many line-high pieces)
        sub = b[y:y + h, x:x + w]
        m, _, st2, _ = cv2.connectedComponentsWithStats(sub, 8)
        hs = st2[1:, cv2.CC_STAT_HEIGHT] if m > 1 else np.array([0])
        if hs.max() < max(0.6 * h, 1.6 * lh) or ((hs >= 0.4 * lh) & (hs <= 1.3 * lh)).sum() > 6:
            continue
        box = (x / s, y / s, (x + w) / s, (y + h) / s)
        inside = [wd for wd in words if wd[0] >= box[0] - 1 and wd[2] <= box[2] + 1 and wd[1] >= box[1] - 1
                  and wd[3] <= box[3] + 1]
        if len(inside) > 3:
            continue
        # text beside it: a word whose right end is just left of the box, near its top
        beside = [wd for wd in words if 0 <= box[0] - wd[2] <= 2.5 * lh_pt and abs(wd[1] - box[1]) <= 1.2 * lh_pt]
        border = (b[y:y + 2, x:x + w].mean() + b[y + h - 2:y + h, x:x + w].mean()
                  + b[y:y + h, x:x + 2].mean() + b[y:y + h, x + w - 2:x + w].mean()) / 4
        if not beside and border < 0.6:
            continue
        nxt = max(beside, key=lambda wd: wd[2])[4] if beside else ""
        ins = "".join(wd[4] for wd in inside)
        letter = re.sub(r"[^א-ת]", "", ins)[:1]
        out.append({"bbox": [round(v, 1) for v in box], "inside": ins, "next": nxt, "guess": letter,
                    "density": round(float(dens), 2), "border": round(float(border), 2),
                    "kind": "word" if w > 1.6 * h else "letter"})
    return out


def main(argv=None):
    import fitz
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("pdfs", nargs="+")
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--crop-dpi", type=int, default=300)
    ap.add_argument("--max-pages", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    files = []
    for p in a.pdfs:
        p = Path(p)
        files += sorted(p.glob("**/*.pdf")) if p.is_dir() else [p]
    rec = open(out / "candidates.jsonl", "a", encoding="utf-8")
    crops = []
    for f in files:
        try:
            doc = fitz.open(f)
        except Exception as e:  # noqa: BLE001
            print("skip", f, e, file=sys.stderr)
            continue
        npages = len(doc) if not a.max_pages else min(len(doc), a.max_pages)
        for pno in range(npages):
            try:
                cands = page_candidates(doc[pno], a.dpi)
            except Exception as e:  # noqa: BLE001
                print("page failed", f, pno, e, file=sys.stderr)
                continue
            for k, c in enumerate(cands):
                r = fitz.Rect(*c["bbox"])
                pix = doc[pno].get_pixmap(dpi=a.crop_dpi, clip=r + (-2, -2, 2, 2), colorspace=fitz.csGRAY)
                name = f"{f.stem}_p{pno + 1:04d}_{k}.png"
                Image.frombytes("L", (pix.width, pix.height), pix.samples).save(out / "crops" / name)
                c.update({"file": str(f), "page": pno + 1, "crop": name})
                rec.write(json.dumps(c, ensure_ascii=False) + "\n")
                crops.append(name)
        print(f.name, npages, "pages,", len(crops), "candidates so far", flush=True)
    rec.close()
    for s in range(0, len(crops), 48):
        tiles = []
        for name in crops[s:s + 48]:
            im = Image.open(out / "crops" / name)
            im.thumbnail((150, 150))
            t = Image.new("L", (160, 160), 255)
            t.paste(im, (5, 5))
            tiles.append(t)
        sheet = Image.new("L", (160 * 8, 160 * ((len(tiles) + 7) // 8)), 255)
        for j, t in enumerate(tiles):
            sheet.paste(t, ((j % 8) * 160, (j // 8) * 160))
        sheet.save(out / f"sheet_{s // 48:02d}.png")


if __name__ == "__main__":
    main()
