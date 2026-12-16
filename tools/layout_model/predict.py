"""Run a trained layout detector on page images or PDFs and draw its boxes.

python tools/layout_model/predict.py MODEL_DIR OUT_DIR PAGES... [--threshold 0.4] [--dpi 150] [--pdf-pages 0]

MODEL_DIR: a model folder, or "default" for the released model (downloaded
once, 80 MB; sefer_ocr/weights.py). Needs torch and transformers
(pip install sefer-ocr[layout]).

PAGES: image files, folders of images, or PDFs (each page; --pdf-pages N
takes at most N evenly spaced pages from each PDF). Writes
OUT_DIR/predictions.json ({file name: [{category, score, bbox x,y,w,h}]}) and
OUT_DIR/vis/<name>.jpg with the boxes drawn and labelled, plus contact
sheets OUT_DIR/sheet_NN.jpg (6 pages each) for checking by eye. Pages are
shrunk to at most 1024 px on the long side first, as in training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf", "#e377c2", "#8c564b",
          "#000000", "#bcbd22", "#ff69b4"]


def pages(args, dpi, pdf_pages):
    for a in args:
        p = Path(a)
        if p.is_dir():
            for f in sorted(p.iterdir()):
                if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
                    yield f.stem, Image.open(f)
                elif f.suffix.lower() == ".pdf":
                    yield from pages([f], dpi, pdf_pages)
        elif p.suffix.lower() == ".pdf":
            import fitz
            doc = fitz.open(p)
            n = len(doc)
            idx = range(n) if not pdf_pages or n <= pdf_pages else \
                sorted({round(i * (n - 1) / (pdf_pages - 1)) for i in range(pdf_pages)})
            for i in idx:
                pix = doc[i].get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
                yield f"{p.stem}_p{i + 1:04d}", Image.frombytes("L", (pix.width, pix.height), pix.samples)
        else:
            yield p.stem, Image.open(p)


def main(argv=None):
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("pages", nargs="+")
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--pdf-pages", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.model == "default":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from sefer_ocr import weights
        a.model = str(weights.ensure("layout") or sys.exit("the layout model is not here and downloads are off"))
    proc = AutoImageProcessor.from_pretrained(a.model)
    model = AutoModelForObjectDetection.from_pretrained(a.model).to(dev).eval()
    names = model.config.id2label
    out = Path(a.out)
    (out / "vis").mkdir(parents=True, exist_ok=True)
    res, vis, sizes = {}, [], {}
    for name, im in pages(a.pages, a.dpi, a.pdf_pages):
        im = im.convert("RGB")
        f = min(1.0, 1024 / max(im.size))
        if f < 1:
            im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
        with torch.no_grad():
            o = model(**{k: v.to(dev) for k, v in proc(images=im, return_tensors="pt").items()})
        r = proc.post_process_object_detection(o, threshold=a.threshold,
                                               target_sizes=torch.tensor([(im.height, im.width)]))[0]
        boxes = []
        d = ImageDraw.Draw(im)
        for s, l, b in zip(r["scores"].tolist(), r["labels"].tolist(), r["boxes"].tolist()):
            c = names[int(l)] if int(l) in names else names[str(int(l))]
            boxes.append({"category": c, "score": round(s, 3), "bbox": [round(b[0]), round(b[1]),
                                                                        round(b[2] - b[0]), round(b[3] - b[1])]})
            col = COLORS[int(l) % len(COLORS)]
            d.rectangle(b, outline=col, width=3)
            d.text((b[0] + 3, b[1] + 2), f"{c} {s:.2f}", fill=col)
        res[name] = boxes
        sizes[name] = [im.width, im.height]
        im.save(out / "vis" / f"{name}.jpg", quality=80)
        vis.append(name)
        print(name, len(boxes), "boxes", flush=True)
    (out / "predictions.json").write_text(json.dumps(res, ensure_ascii=False, indent=0), encoding="utf-8")
    (out / "sizes.json").write_text(json.dumps(sizes, ensure_ascii=False), encoding="utf-8")
    for s in range(0, len(vis), 6):
        tiles = []
        for n in vis[s:s + 6]:
            t = Image.open(out / "vis" / f"{n}.jpg")
            t.thumbnail((700, 1000))
            tiles.append(t)
        sheet = Image.new("RGB", (2100, 2000), "white")
        for j, t in enumerate(tiles):
            sheet.paste(t, ((j % 3) * 700, (j // 3) * 1000))
        sheet.save(out / f"sheet_{s // 6:02d}.jpg", quality=80)


if __name__ == "__main__":
    main()
