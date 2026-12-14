"""Fine-tune a page-layout detector (RT-DETRv2 or D-FINE, both Apache-2.0)
on make_dataset.py pages.

python tools/layout_model/train_detector.py DATA_DIR OUT_DIR [--model PekingU/rtdetr_v2_r18vd]
       [--epochs 30] [--batch 4] [--workers 2] [--threads 2] [--height 1024] [--width 736]

DATA_DIR: images/, train.json, val.json (COCO). Several DATA_DIRs may be
given comma separated (their train.json files are joined; val comes from
the first). Needs torch (CUDA build), transformers >= 4.52, pillow.
The checkpoint is downloaded from Hugging Face the first time.

CPU use is kept small for other programs on the machine: torch threads
(--threads) and --workers loader processes, each limited to one thread.
Each epoch prints the loss; every --eval-every epochs the per-class
region F1 on val (tools/layout_model/score.py) is printed and written to
OUT_DIR/val_score_<epoch>.json. The best model (macro F1) is saved to
OUT_DIR/best (transformers format).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).parent))
from score import score  # noqa: E402


class Pages(torch.utils.data.Dataset):
    def __init__(self, items, processor, train):
        self.items, self.p, self.train = items, processor, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, img_id, anns = self.items[i]
        im = Image.open(path).convert("RGB")
        if self.train:
            if random.random() < 0.5:
                im = ImageEnhance.Contrast(im).enhance(random.uniform(0.6, 1.4))
            if random.random() < 0.5:
                im = ImageEnhance.Brightness(im).enhance(random.uniform(0.8, 1.15))
            if random.random() < 0.3:
                im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
        target = {"image_id": img_id, "annotations": anns}
        enc = self.p(images=im, annotations=target, return_tensors="pt")
        return enc["pixel_values"][0], enc["labels"][0], (im.height, im.width), img_id


def collate(b):
    return torch.stack([x[0] for x in b]), [x[1] for x in b], [x[2] for x in b], [x[3] for x in b]


def _worker_init(_):
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"


def load(data_dirs, split):
    items, coco0 = [], None
    for d in data_dirs:
        d = Path(d)
        f = d / f"{split}.json"
        if not f.exists():
            continue
        coco = json.loads(f.read_text(encoding="utf-8"))
        coco0 = coco0 or coco
        by = {}
        for a in coco["annotations"]:
            by.setdefault(a["image_id"], []).append(a)
        for im in coco["images"]:
            items.append((str(d / "images" / im["file_name"]), im["id"], by.get(im["id"], [])))
        if split == "val":
            break
    return items, coco0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--model", default="PekingU/rtdetr_v2_r18vd")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width", type=int, default=736)
    ap.add_argument("--eval-every", type=int, default=3)
    a = ap.parse_args(argv)
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    torch.set_num_threads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dirs = a.data.split(",")
    classes = json.loads((Path(dirs[0]) / "classes.json").read_text(encoding="utf-8"))
    id2label = {i: c for i, c in enumerate(classes)}
    proc = AutoImageProcessor.from_pretrained(a.model, size={"height": a.height, "width": a.width},
                                              do_pad=False)
    model = AutoModelForObjectDetection.from_pretrained(
        a.model, id2label=id2label, label2id={c: i for i, c in id2label.items()},
        ignore_mismatched_sizes=True).to(dev)
    tr_items, _ = load(dirs, "train")
    va_items, va_coco = load(dirs, "val")
    print("device", dev, "train", len(tr_items), "val", len(va_items), "model", a.model, flush=True)
    dl = torch.utils.data.DataLoader(Pages(tr_items, proc, True), batch_size=a.batch, shuffle=True,
                                     num_workers=a.workers, collate_fn=collate, worker_init_fn=_worker_init,
                                     persistent_workers=a.workers > 0, drop_last=True)
    vdl = torch.utils.data.DataLoader(Pages(va_items, proc, False), batch_size=a.batch, shuffle=False,
                                      num_workers=a.workers, collate_fn=collate, worker_init_fn=_worker_init)
    bb = [p for n, p in model.named_parameters() if "backbone" in n]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n]
    opt = torch.optim.AdamW([{"params": bb, "lr": a.lr / 10}, {"params": rest, "lr": a.lr}], weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr / 10, a.lr], total_steps=steps, pct_start=0.05)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    log = []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for pv, labels, _, _ in dl:
            pv = pv.to(dev)
            labels = [{k: v.to(dev) for k, v in l.items()} for l in labels]
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                loss = model(pixel_values=pv, labels=labels).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            sched.step()
            tot += loss.item()
            n += 1
        rec = {"epoch": ep, "loss": round(tot / max(1, n), 4), "sec": round(time.time() - t0)}
        if ep % a.eval_every == 0 or ep == a.epochs:
            preds = predict(model, proc, vdl, dev)
            sc = score(va_coco, preds, 0.3)
            rec["val_macro_F1"] = sc["_macro_F1"]
            rec["val"] = {k: v["F1"] for k, v in sc.items() if not k.startswith("_")}
            (out / f"val_score_{ep}.json").write_text(json.dumps(sc, indent=1), encoding="utf-8")
            if sc["_macro_F1"] > best:
                best = sc["_macro_F1"]
                model.save_pretrained(out / "best")
                proc.save_pretrained(out / "best")
        log.append(rec)
        print(json.dumps(rec), flush=True)
        (out / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    model.save_pretrained(out / "last")
    proc.save_pretrained(out / "last")
    print("best macro F1", best)


@torch.no_grad()
def predict(model, proc, dl, dev, threshold=0.05):
    model.eval()
    preds = []
    for pv, _, sizes, ids in dl:
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            o = model(pixel_values=pv.to(dev))
        o.logits = o.logits.float()
        o.pred_boxes = o.pred_boxes.float()
        res = proc.post_process_object_detection(o, threshold=threshold, target_sizes=torch.tensor(sizes))
        for r, img_id in zip(res, ids):
            for s, l, b in zip(r["scores"].tolist(), r["labels"].tolist(), r["boxes"].tolist()):
                preds.append({"image_id": img_id, "category_id": int(l), "score": s,
                              "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
    model.train()
    return preds


if __name__ == "__main__":
    main()
