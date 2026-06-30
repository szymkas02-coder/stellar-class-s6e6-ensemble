"""Wave 3 — TabM-style batch-ensemble MLP (Tier-2 diversity, GPU).

What it is: instead of training k separate MLPs, TabM trains ONE network whose weights are
"batch-ensembled" — each of k members shares the base weights but has its own cheap rank-1
multiplicative adapters (r_i, s_i). You get an implicit ensemble of k MLPs at ~1x the cost,
then average their heads. It was the top performer in Deotte's table, and it's a very different
error surface from both trees and a plain MLP -> strong blend diversity.

Run (Kaggle GPU):  python -m models.train_tabm --seed 42 --epochs 30 --k 8
Local smoke:       python -m models.train_tabm --sample 20000 --epochs 2 --k 4
"""
from __future__ import annotations
import argparse
import numpy as np

from src.config import N_CLASSES
from src.trainer import run_cv, drop_categoricals
from src.oof import save_oof
from src.data import load_raw, get_y


def _make_fit_fn(epochs, batch, lr, hidden, dropout, k):
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler
    from src.trainer import pick_torch_device
    device = pick_torch_device()

    class BatchLinear(nn.Module):
        """Shared weight W with per-member rank-1 adapters: y_i = ((x*s_i) @ W) * r_i + b."""
        def __init__(self, d_in, d_out, k):
            super().__init__()
            self.lin = nn.Linear(d_in, d_out)
            self.s = nn.Parameter(torch.ones(k, d_in))
            self.r = nn.Parameter(torch.ones(k, d_out))

        def forward(self, x):  # x: (B, k, d_in)
            return self.lin(x * self.s) * self.r

    class TabM(nn.Module):
        def __init__(self, d_in, k):
            super().__init__()
            self.k = k
            self.l1 = BatchLinear(d_in, hidden, k)
            self.l2 = BatchLinear(hidden, hidden, k)
            self.head = BatchLinear(hidden, N_CLASSES, k)
            self.act = nn.ReLU()
            self.drop = nn.Dropout(dropout)

        def forward(self, x):                 # x: (B, d_in)
            x = x.unsqueeze(1).expand(-1, self.k, -1)   # (B,k,d_in)
            x = self.drop(self.act(self.l1(x)))
            x = self.drop(self.act(self.l2(x)))
            return self.head(x)               # (B,k,C) — logits per member

    def fit_predict(X_tr, y_tr, X_va, X_te, seed, sample_weight=None):
        # Balanced sample_weight (the competition metric is BALANCED accuracy) is wired into the
        # loss: per-row CE × row weight, normalised by the batch weight sum so the effective LR is
        # unchanged. Each row is replicated k times (one per ensemble member), so its weight is too.
        torch.manual_seed(seed)
        Xtr, Xva, Xte = map(drop_categoricals, (X_tr, X_va, X_te))
        sc = StandardScaler().fit(Xtr)
        Xtr, Xva, Xte = (sc.transform(Xtr).astype(np.float32),
                         sc.transform(Xva).astype(np.float32),
                         sc.transform(Xte).astype(np.float32))
        net = TabM(Xtr.shape[1], k).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        lossf = nn.CrossEntropyLoss(reduction="none")
        xt = torch.tensor(Xtr, device=device); yt = torch.tensor(y_tr, device=device).long()
        wt = (torch.tensor(sample_weight, device=device, dtype=torch.float32)
              if sample_weight is not None else None)
        n = len(xt)
        for ep in range(epochs):
            net.train(); perm = torch.randperm(n, device=device)
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                out = net(xt[idx])                       # (B,k,C)
                # train every member toward the label
                per_row = lossf(out.reshape(-1, N_CLASSES),
                                yt[idx].repeat_interleave(k))   # (B*k,)
                if wt is not None:
                    w = wt[idx].repeat_interleave(k)            # align weight to replicated rows
                    loss = (per_row * w).sum() / w.sum()
                else:
                    loss = per_row.mean()
                loss.backward(); opt.step()

        net.eval()
        with torch.no_grad():
            def pred(A):
                out = []
                t = torch.tensor(A, device=device)
                for i in range(0, len(t), 8192):
                    logits = net(t[i:i + 8192])          # (B,k,C)
                    p = torch.softmax(logits, -1).mean(1)  # average members
                    out.append(p.cpu().numpy())
                return np.vstack(out)
            return pred(Xva), pred(Xte)
    return fit_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--features", default="full", help="feature set (see build_features)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--sample", type=int, default=None)
    args = ap.parse_args()

    name = f"tabm_{args.suffix}_s{args.seed}" if args.suffix else f"tabm_s{args.seed}"
    fit_fn = _make_fit_fn(args.epochs, args.batch, args.lr, args.hidden, args.dropout, args.k)
    print(f"[run] full 5-fold OOF for {name} ({args.features})")
    oof, test_pred, cv_acc, info = run_cv(fit_fn, seed=args.seed, sample=args.sample,
                                          feature_set=args.features)
    if args.sample is None:
        train, _ = load_raw(); y = get_y(train)
        save_oof(name, oof, test_pred, y, cv_acc=cv_acc,
                 meta={"family": "tabm", "macro_f1": info["macro_f1"], "k": args.k,
                       "features": args.features, "weighted": True})
    else:
        print("[run] sample mode — OOF NOT saved")


if __name__ == "__main__":
    main()
