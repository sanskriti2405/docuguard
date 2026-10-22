"""
Train the ForensicUNet (deep-learning stage).

    python -m docuguard.train DATASET_DIR [--epochs 24] [--out models]

Steps
  1. compute the 7 forensic channels for every image once and cache them (int8, on disk)
  2. train on 192x192 FULL-RESOLUTION crops (half of them centred on forged areas)
  3. keep the epoch with the best validation score, export it to ONNX for the website/app
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .forensics import model_input, N_CHANNELS
from .model import ForensicUNet

SCALES = np.array([250, 60, 60, 60, 60, 60, 60], np.float32)[:, None, None]   # float -> int8 storage
H, W = 512, 768


def _feat(path):
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return np.clip(np.round(model_input(rgb) * SCALES), -127, 127).astype(np.int8)


def build_cache(root, cache_dir):
    from multiprocessing import Pool
    df = pd.read_csv(os.path.join(root, "metadata.csv"))
    os.makedirs(cache_dir, exist_ok=True)
    xp, mp = os.path.join(cache_dir, "X.npy"), os.path.join(cache_dir, "M.npy")
    if os.path.exists(xp) and os.path.exists(mp):
        return df, np.load(xp, mmap_mode="r"), np.load(mp, mmap_mode="r")
    X = np.lib.format.open_memmap(xp + ".tmp", mode="w+", dtype=np.int8, shape=(len(df), N_CHANNELS, H, W))
    M = np.zeros((len(df), H, W), np.uint8)
    paths = [os.path.join(root, r.split, "images", r.filename) for r in df.itertuples()]
    t0 = time.time()
    with Pool(2) as pool:
        for i, x in enumerate(pool.imap(_feat, paths, chunksize=16)):
            X[i] = x
            if i % 400 == 0:
                print(f"  cache {i}/{len(df)}  {time.time() - t0:.0f}s", flush=True)
    for i, r in enumerate(df.itertuples()):
        M[i] = (cv2.imread(os.path.join(root, r.split, "masks", r.filename.replace(".jpg", ".png")), 0) > 127)
    X.flush(); del X
    os.replace(xp + ".tmp", xp)
    np.save(mp, M)
    return df, np.load(xp, mmap_mode="r"), np.load(mp, mmap_mode="r")


def page_score(prob, k=150):
    """Image-level score: mean of the k most suspicious pixels."""
    flat = prob.reshape(prob.shape[0], -1)
    return np.sort(flat, axis=1)[:, -k:].mean(1)


@torch.no_grad()
def predict(model, X, idx, bs=4):
    model.eval()
    dev = next(model.parameters()).device
    out = np.zeros((len(idx), H, W), np.float32)
    for s in range(0, len(idx), bs):
        xb = torch.from_numpy(np.asarray(X[idx[s:s + bs]], np.float32) / SCALES[None]).to(dev)
        out[s:s + bs] = torch.sigmoid(model(xb))[:, 0].cpu().numpy()
    return out


def evaluate(model, X, M, idx, y):
    P = predict(model, X, idx)
    sc = page_score(P)
    auc = roc_auc_score(y, sc)
    f1s = []
    for k, i in enumerate(idx):
        if y[k] == 1:
            p, g = P[k] > 0.5, M[i] > 0
            f1s.append(2 * (p & g).sum() / (p.sum() + g.sum() + 1e-6))
    ths = np.quantile(sc, np.linspace(0.02, 0.98, 97))
    acc = max(((sc > t) == y).mean() for t in ths)
    return auc, acc, float(np.mean(f1s)), P

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--crop", type=int, default=192)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="models")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default="", help="prefix of extra crop files from docuguard.extra_crops")
    ap.add_argument("--init", default="", help="start from this checkpoint (fine-tuning)")
    ap.add_argument("--steps", type=int, default=0, help="steps per epoch (0 = automatic)")
    ap.add_argument("--hard", default="", help="prefix of hard-example crops from docuguard.hard_crops")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)

    print("building forensic cache ...", flush=True)
    df, X, M = build_cache(a.root, a.cache)
    y = df.is_forged.values
    tr = np.where(df.split == "train")[0]
    va = np.where(df.split == "val")[0]
    va_eval = va if dev.type == "cuda" else va[::2]           # half of val per epoch on CPU (speed)

    # where are the forged regions? (crop centres)
    boxes = {}
    for i in tr:
        if y[i]:
            n, lab, st, _ = cv2.connectedComponentsWithStats(np.asarray(M[i]), 8)
            boxes[i] = [tuple(st[k, :4]) for k in range(1, n)]
    inkpos = {}
    for i in tr:
        g = (np.asarray(X[i, 0], np.float32) / 250 + 0.5) * 255
        ys, xs = np.nonzero(g < np.median(g) - 40)
        sel = rng.choice(len(ys), min(len(ys), 2000), replace=False) if len(ys) else []
        inkpos[i] = (ys[sel], xs[sel]) if len(ys) else (np.array([256]), np.array([384]))

    c = a.crop

    def crop(i):
        r = rng.random()
        if y[i] and r < 0.6:
            bx, by, bw, bh = boxes[i][rng.integers(len(boxes[i]))]
            cy = by + bh // 2 + rng.integers(-c // 3, c // 3 + 1)
            cx = bx + bw // 2 + rng.integers(-c // 3, c // 3 + 1)
        elif r < 0.9:
            ys, xs = inkpos[i]
            j = rng.integers(len(ys))
            cy, cx = ys[j], xs[j]
        else:
            cy, cx = rng.integers(0, H), rng.integers(0, W)
        y0 = int(np.clip(cy - c // 2, 0, H - c)); x0 = int(np.clip(cx - c // 2, 0, W - c))
        xc = np.asarray(X[i, :, y0:y0 + c, x0:x0 + c], np.float32) / SCALES
        mc = np.asarray(M[i, y0:y0 + c, x0:x0 + c], np.float32)
        if rng.random() < 0.5:
            xc, mc = xc[:, :, ::-1], mc[:, ::-1]
        return xc, mc

    model = ForensicUNet().to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
        print("starting from", a.init, flush=True)
    EX = EM = HX = HM = None
    if a.hard:
        HX = np.load(a.hard + "_X.npy", mmap_mode="r"); HM = np.load(a.hard + "_M.npy", mmap_mode="r")
        nh = int(open(a.hard + "_count.txt").read())
        HX, HM = HX[:nh], HM[:nh]
        print("hard crops:", nh, flush=True)
    if a.extra:
        EX = np.load(a.extra + "_X.npy", mmap_mode="r"); EM = np.load(a.extra + "_M.npy", mmap_mode="r")
        if os.path.exists(a.extra + "_count.txt"):
            nn = int(open(a.extra + "_count.txt").read())
            EX, EM = EX[:nn], EM[:nn]
        print("extra crops:", EX.shape[0], flush=True)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M | device {dev}", flush=True)
    # each epoch: every forged train image once + the same number of genuine ones
    per_epoch = 2 * int(y[tr].sum())
    steps = a.steps or per_epoch // a.bs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps, pct_start=0.15)
    best, t0, log = -1.0, time.time(), []
    for ep in range(a.epochs):
        model.train()
        order = rng.permutation(tr)
        tl = 0.0
        for s in range(steps):
            ii = order[(s * a.bs) % len(order):(s * a.bs) % len(order) + a.bs]
            if len(ii) < a.bs:
                ii = rng.choice(tr, a.bs)
            n_hard = a.bs // 4 if HX is not None else 0
            if EX is not None:                      # part of the batch from the extra crops
                ii = ii[: (a.bs - n_hard) // 2]
            elif n_hard:
                ii = ii[: a.bs - n_hard]
            cr = [crop(i) for i in ii]
            for j in (rng.integers(0, HX.shape[0], n_hard) if n_hard else []):   # hard examples
                xc = np.asarray(HX[j], np.float32) / SCALES
                mc = np.asarray(HM[j], np.float32)
                if rng.random() < 0.5:
                    xc, mc = xc[:, :, ::-1], mc[:, ::-1]
                cr.append((xc, mc))
            if EX is not None:
                for j in rng.integers(0, EX.shape[0], a.bs - len(cr)):
                    xc = np.asarray(EX[j], np.float32) / SCALES
                    mc = np.asarray(EM[j], np.float32)
                    if xc.shape[1] != c:
                        o = (xc.shape[1] - c) // 2
                        xc, mc = xc[:, o:o + c, o:o + c], mc[o:o + c, o:o + c]
                    if rng.random() < 0.5:
                        xc, mc = xc[:, :, ::-1], mc[:, ::-1]
                    cr.append((xc, mc))
            xb = torch.from_numpy(np.stack([q[0] for q in cr]).copy()).to(dev)
            mb = torch.from_numpy(np.stack([q[1] for q in cr]).copy())[:, None].to(dev)
            lg = model(xb)
            bce = F.binary_cross_entropy_with_logits(lg, mb, pos_weight=torch.tensor(4.0, device=dev))
            p = torch.sigmoid(lg)
            dice = 1 - (2 * (p * mb).sum() + 1) / (p.sum() + mb.sum() + 1)
            loss = bce + dice
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tl += loss.item()
        auc, acc, f1, _ = evaluate(model, X, M, va_eval, y[va_eval])
        msg = f"epoch {ep + 1:02d}/{a.epochs} loss {tl / steps:.3f} | val AUC {auc:.3f} acc {acc:.3f} pixel-F1 {f1:.3f} | {time.time() - t0:.0f}s"
        print(msg, flush=True)
        log.append(dict(epoch=ep + 1, loss=tl / steps, val_auc=auc, val_acc=acc, val_pixel_f1=f1))
        score = auc + 0.5 * f1
        if score > best:
            best = score
            torch.save(model.state_dict(), os.path.join(a.out, "forensic_unet.pt"))
    pd.DataFrame(log).to_csv(os.path.join(a.out, "training_log.csv"), index=False)
    model.load_state_dict(torch.load(os.path.join(a.out, "forensic_unet.pt"), map_location="cpu"))
    export_onnx(model.cpu(), os.path.join(a.out, "forensic_unet.onnx"))
    print("saved", os.path.join(a.out, "forensic_unet.onnx"))


def export_onnx(model, path):
    model.eval()
    dummy = torch.randn(1, N_CHANNELS, 512, 768)
    kw = dict(input_names=["forensics"], output_names=["logits"], opset_version=17,
              dynamic_axes={"forensics": {0: "n", 2: "h", 3: "w"}, "logits": {0: "n", 2: "h", 3: "w"}})
    try:
        torch.onnx.export(model, dummy, path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, dummy, path, **kw)


if __name__ == "__main__":
    main()
