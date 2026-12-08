"""CNN shortcut experiment, step 2: train a 3D U-Net to predict FLAIR change from baseline MRI (+ dose), one fold.

  --model dose     inputs: baseline FLAIR, T1Gd, brain mask, exp(-dist_GTV/15), OWN planned EQD2
  --model anat     same without any dose channel (anatomy only)
  --model borrow   same, but the dose channel holds ANOTHER patient's plan (borrowed-dose control)
  --inject k       add a known radiation effect k * (EQD2/60)^0.6 to the FLAIR-change target (power check)
Patient-grouped 5-fold cross-validation; the held-out patients' predictions are written at the analysis voxels, both
with the dose channel as given ("pred") and with the dose channel set to zero ("pred0"; dose/borrow models only).
Output: cnn_shortcut/runs/<model>_k<inject>_s<seed>/fold<f>.npz
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CACHE, RUNS = HERE / "cache", HERE / "runs"
CH = {"dose": [0, 1, 2, 3, 4], "anat": [0, 1, 2, 3], "borrow": [0, 1, 2, 3, 5]}
PATCH = 48
N_FOLD = 5


def folds(ids, seed=0):
    ids = np.array(sorted(set(ids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    return {int(p): i % N_FOLD for i, p in enumerate(ids)}


def load_all(inject):
    idx = pd.read_csv(CACHE / "index.csv")
    X, Y, V = [], [], []
    for r in idx.itertuples():
        z = np.load(CACHE / f"{r.id:03d}_{r.tp}.npz")
        x = z["x"]                                   # float16 in RAM (two trainings share the machine)
        y = z["y"].astype(np.float32)
        if inject:
            m = np.isfinite(y)
            y[m] += inject * np.clip(x[4][m].astype(np.float32), 0, None) ** 0.6     # x[4] = own EQD2 / 60 Gy
            y[m] -= np.median(y[m])
        X.append(x), Y.append(y), V.append(z["vox"])
    return idx, X, Y, V


def block(i, o):
    return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.1),
                         nn.Conv3d(o, o, 3, padding=1), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.1))


class UNet(nn.Module):
    def __init__(self, cin, w=16):
        super().__init__()
        self.e1, self.e2, self.e3 = block(cin, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.b = block(4 * w, 8 * w)
        self.u3, self.d3 = nn.ConvTranspose3d(8 * w, 4 * w, 2, 2), block(8 * w, 4 * w)
        self.u2, self.d2 = nn.ConvTranspose3d(4 * w, 2 * w, 2, 2), block(4 * w, 2 * w)
        self.u1, self.d1 = nn.ConvTranspose3d(2 * w, w, 2, 2), block(2 * w, w)
        self.out = nn.Conv3d(w, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool3d(e1, 2))
        e3 = self.e3(F.max_pool3d(e2, 2))
        b = self.b(F.max_pool3d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)[:, 0]


def sample(X, Y, train_idx, ch, rng, bs):
    xs, ys = [], []
    while len(xs) < bs:
        i = train_idx[rng.integers(len(train_idx))]
        sh = Y[i].shape
        o = [rng.integers(0, s - PATCH + 1) for s in sh]
        sl = tuple(slice(a, a + PATCH) for a in o)
        y = Y[i][sl]
        if np.isfinite(y).sum() < 150:
            continue
        x = X[i][(ch,) + sl]
        if rng.random() < 0.5:                              # left-right flip (axis 0), inputs and target together
            x, y = x[:, ::-1], y[::-1]
        xs.append(np.ascontiguousarray(x, dtype=np.float32)), ys.append(np.ascontiguousarray(y))
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(CH), required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--inject", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(1000 * a.seed + a.fold)
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    idx, X, Y, V = load_all(a.inject)
    fmap = folds(idx.id, seed=0)
    test = [i for i, p in enumerate(idx.id) if fmap[int(p)] == a.fold]
    train = [i for i, p in enumerate(idx.id) if fmap[int(p)] != a.fold]
    ch = CH[a.model]
    net = UNet(len(ch), w=12).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.steps, pct_start=0.1)
    t0, run = time.time(), 0.0
    for step in range(a.steps):
        xb, yb = sample(X, Y, train, ch, rng, a.bs)
        xb, yb = xb.to(dev), yb.to(dev)
        m = torch.isfinite(yb)
        p = net(xb)
        loss = F.huber_loss(p[m], yb[m], delta=0.2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
        if step % 250 == 0 or (a.bench and step == 20):
            print(f"step {step} loss {run:.4f} {time.time() - t0:.0f}s", flush=True)
        if a.bench and step == 20:
            print(f"~{(time.time() - t0) / 21 * a.steps / 60:.1f} min for {a.steps} steps")
            return
    net.eval()
    out = {}
    with torch.no_grad():
        for i in test:
            x = torch.from_numpy(X[i][ch][None].astype(np.float32)).to(dev)
            vx = tuple(V[i].astype(int))
            out[f"{idx.id[i]:03d}_{idx.tp[i]}_pred"] = net(x)[0].cpu().numpy()[vx]
            if a.model != "anat":
                x0 = x.clone()
                x0[:, -1] = 0
                out[f"{idx.id[i]:03d}_{idx.tp[i]}_pred0"] = net(x0)[0].cpu().numpy()[vx]
    d = RUNS / f"{a.model}_k{a.inject:g}_s{a.seed}"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"fold{a.fold}.npz", **out)
    print(f"done {d.name} fold {a.fold} in {(time.time() - t0) / 60:.1f} min, final loss {run:.4f}")


if __name__ == "__main__":
    main()
