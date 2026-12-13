"""Train the decorated-initial classifier on synth_initials.py output.

python tools/initials/train_initials.py DATA_DIR OUT_DIR [--real REAL_DIR] [--epochs 20] [--threads 2]

DATA_DIR holds images.npy / labels.npy / classes.json (several DATA_DIRs may
be given, comma separated). REAL_DIR, if given, holds real crops named
<letter>_<anything>.png (letter = one of the classes, "none" for no letter):
they are only scored, never trained on.

Runs on a CUDA GPU when there is one (else CPU). The data sits in memory and
is augmented on the GPU, so no loader workers are started: CPU use stays
at --threads (default 2) to leave the machine to other programs.
Writes OUT_DIR/initials.onnx (input: float32 N x 1 x S x S, 0..1, black ink
low; output: logits over classes.json), classes.json and train_log.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from synth_initials import to_input  # noqa: E402


def block(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Net(nn.Module):
    """About 0.6 M parameters: four conv stages, global pooling."""

    def __init__(self, n):
        super().__init__()
        self.f = nn.Sequential(block(1, 32, 1), nn.MaxPool2d(2), block(32, 64, 1), nn.MaxPool2d(2),
                               block(64, 128, 1), nn.MaxPool2d(2), block(128, 160, 1))
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(160, n)

    def forward(self, x):
        x = self.f(x)
        x = torch.cat([F.adaptive_avg_pool2d(x, 1)], 1).flatten(1)
        return self.head(self.drop(x))


def augment(x):
    """GPU-side: random shift/scale, contrast, inversion-free noise, erasing."""
    n = x.shape[0]
    theta = torch.zeros(n, 2, 3, device=x.device)
    s = torch.empty(n, device=x.device).uniform_(0.85, 1.15)
    theta[:, 0, 0] = s * torch.empty(n, device=x.device).uniform_(0.85, 1.15)
    theta[:, 1, 1] = s
    theta[:, :, 2] = torch.empty(n, 2, device=x.device).uniform_(-0.1, 0.1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x - 1, grid, align_corners=False, padding_mode="zeros") + 1   # pad white
    g = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.7, 1.3)
    x = ((x - 0.5) * g + 0.5 + torch.randn(n, 1, 1, 1, device=x.device) * 0.05)
    x = x + torch.randn_like(x) * torch.empty(n, 1, 1, 1, device=x.device).uniform_(0, 0.06)
    # erase a small patch on a third of the images
    m = torch.rand(n, device=x.device) < 0.33
    if m.any():
        S = x.shape[-1]
        for i in torch.nonzero(m).flatten().tolist():
            w = np.random.randint(S // 8, S // 4)
            y0, x0 = np.random.randint(0, S - w), np.random.randint(0, S - w)
            x[i, :, y0:y0 + w, x0:x0 + w] = float(np.random.rand() > 0.5)
    return x.clamp(0, 1)


def load_real(d, classes, size):
    from PIL import Image
    X, Y, names = [], [], []
    for p in sorted(Path(d).glob("*.png")) + sorted(Path(d).glob("*.jpg")):
        lab = p.stem.split("_")[0]
        if lab not in classes:
            continue
        g = np.asarray(Image.open(p).convert("L"))
        X.append(to_input(g, size))
        Y.append(classes.index(lab))
        names.append(p.name)
    return np.array(X), np.array(Y), names


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--real")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--val-dir", help="separate validation set (fonts held out of training): replaces the random split")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)
    Xs, Ys, classes = [], [], None
    for d in a.data.split(","):
        d = Path(d)
        Xs.append(np.load(d / "images.npy"))
        Ys.append(np.load(d / "labels.npy"))
        c = json.loads((d / "classes.json").read_text(encoding="utf-8"))
        assert classes in (None, c)
        classes = c
    X = np.concatenate(Xs)
    Y = np.concatenate(Ys)
    size = X.shape[-1]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    if a.val_dir:
        ti = idx
        XV, YV = np.load(Path(a.val_dir) / "images.npy"), np.load(Path(a.val_dir) / "labels.npy")
    else:
        nv = int(len(X) * a.val)
        vi, ti = idx[:nv], idx[nv:]
        XV, YV = X[vi], Y[vi]
    nv = len(XV)
    Xt = torch.from_numpy(X[ti]).to(dev)
    Yt = torch.from_numpy(Y[ti]).to(dev)
    Xv = torch.from_numpy(XV).to(dev)
    Yv = torch.from_numpy(YV).to(dev)
    real = load_real(a.real, classes, size) if a.real else None
    net = Net(len(classes)).to(dev)
    print("params", sum(p.numel() for p in net.parameters()), "train", len(ti), "val", nv, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(ti) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    log = []

    def evaluate(Xe, Ye):
        net.eval()
        correct, top3 = 0, 0
        with torch.no_grad():
            for i in range(0, len(Xe), 1024):
                xb = Xe[i:i + 1024].float().unsqueeze(1) / 255
                lo = net(xb)
                correct += (lo.argmax(1) == Ye[i:i + 1024]).sum().item()
                top3 += (lo.topk(3, 1).indices == Ye[i:i + 1024, None]).any(1).sum().item()
        net.train()
        return correct / max(1, len(Xe)), top3 / max(1, len(Xe))

    t0 = time.time()
    for ep in range(a.epochs):
        perm = torch.randperm(len(ti), device=dev)
        tl = 0.0
        for i in range(0, len(ti), a.batch):
            b = perm[i:i + a.batch]
            xb = augment(Xt[b].float().unsqueeze(1) / 255)
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = F.cross_entropy(net(xb), Yt[b], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item() * len(b)
        va = evaluate(Xv, Yv)
        rec = {"epoch": ep + 1, "loss": tl / len(ti), "val_acc": va[0], "val_top3": va[1], "sec": round(time.time() - t0)}
        if real is not None and len(real[0]):
            rec["real_acc"], rec["real_top3"] = evaluate(torch.from_numpy(real[0]).to(dev), torch.from_numpy(real[1]).to(dev))
        log.append(rec)
        print(json.dumps(rec), flush=True)
    # temperature on the held-out set, so probabilities are less overconfident
    net.eval()
    with torch.no_grad():
        lv = torch.cat([net(Xv[i:i + 1024].float().unsqueeze(1) / 255).float() for i in range(0, len(Xv), 1024)])
    best_t, best_nll = 1.0, 1e9
    for t in np.arange(0.5, 4.01, 0.1):
        nll = F.cross_entropy(lv / float(t), Yv).item()
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    print("temperature", round(best_t, 2), "val nll", round(best_nll, 4), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    net.cpu()
    torch.save(net.state_dict(), out / "initials.pt")
    dummy = torch.zeros(1, 1, size, size)
    torch.onnx.export(net, dummy, str(out / "initials.onnx"), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "n"}, "logits": {0: "n"}}, opset_version=17,
                      dynamo=False)
    (out / "classes.json").write_text(json.dumps(classes, ensure_ascii=False), encoding="utf-8")
    (out / "initials.meta.json").write_text(json.dumps({"classes": classes, "temperature": round(best_t, 2),
                                                         "size": size}, ensure_ascii=False), encoding="utf-8")
    (out / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    if real is not None and len(real[0]):
        with torch.no_grad():
            pr = F.softmax(net(torch.from_numpy(real[0]).float().unsqueeze(1) / 255) / best_t, 1).numpy()
        rows = []
        for n_, y, p in zip(real[2], real[1], pr):
            top = np.argsort(-p)[:3]
            rows.append({"file": n_, "true": classes[y], "top3": [[classes[k], round(float(p[k]), 3)] for k in top]})
        (out / "real_predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        for r in rows:
            print(r["file"], r["true"], r["top3"])
    print("saved", out / "initials.onnx")


if __name__ == "__main__":
    main()
