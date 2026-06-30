"""Wave next — 1D-CNN over features (Tier-2 diversity, GPU). No extra deps (pure torch).

What it is: treat the standardized feature vector as a 1D "signal" and run 1D convolutions over it.
A convolutional inductive bias on tabular features is unusual and tends to make errors unlike MLPs/
transformers/trees -> good blend decorrelation, cheaply. (Feature order is arbitrary, but learned
filters + a couple of layers still extract useful local-combination patterns; it's a diversity play.)

Run (Kaggle GPU):  python -m models.train_cnn1d --seed 42 --epochs 30
Local smoke:       python -m models.train_cnn1d --sample 20000 --epochs 1
"""
from __future__ import annotations
import argparse
import numpy as np

from src.config import N_CLASSES
from src.trainer import run_cv, drop_categoricals
from src.oof import save_oof
from src.data import load_raw, get_y


def _make_fit_fn(epochs, batch, lr, channels, dropout):
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler
    from src.trainer import pick_torch_device
    device = pick_torch_device()

    class CNN1D(nn.Module):
        def __init__(self, n_features):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(1, channels, kernel_size=3, padding=1), nn.ReLU(),
                nn.BatchNorm1d(channels), nn.Dropout(dropout),
                nn.Conv1d(channels, channels * 2, kernel_size=3, padding=1), nn.ReLU(),
                nn.BatchNorm1d(channels * 2), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                nn.Linear(channels * 2, 128), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(128, N_CLASSES))

        def forward(self, x):           # x: (B, F) -> (B, 1, F)
            return self.net(x.unsqueeze(1))

    def fit_predict(X_tr, y_tr, X_va, X_te, seed, sample_weight=None):
        # Balanced sample_weight wired into the loss (metric is BALANCED accuracy): per-row CE × row
        # weight, normalised by batch weight sum so the effective LR is unchanged. None => unweighted.
        torch.manual_seed(seed)
        Xtr, Xva, Xte = map(drop_categoricals, (X_tr, X_va, X_te))
        sc = StandardScaler().fit(Xtr)
        Xtr, Xva, Xte = (sc.transform(Xtr).astype(np.float32),
                         sc.transform(Xva).astype(np.float32),
                         sc.transform(Xte).astype(np.float32))
        net = CNN1D(Xtr.shape[1]).to(device)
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
                per_row = lossf(net(xt[idx]), yt[idx])
                loss = ((per_row * wt[idx]).sum() / wt[idx].sum()) if wt is not None else per_row.mean()
                loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            def pred(A):
                out = []; t = torch.tensor(A, device=device)
                for i in range(0, len(t), 8192):
                    out.append(torch.softmax(net(t[i:i + 8192]), 1).cpu().numpy())
                return np.vstack(out)
            return pred(Xva), pred(Xte)
    return fit_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--features", default="full", help="feature set (see build_features)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--sample", type=int, default=None)
    args = ap.parse_args()

    name = f"cnn1d_{args.suffix}_s{args.seed}" if args.suffix else f"cnn1d_s{args.seed}"
    fit_fn = _make_fit_fn(args.epochs, args.batch, args.lr, args.channels, args.dropout)
    print(f"[run] full 5-fold OOF for {name} ({args.features})", flush=True)
    oof, test_pred, cv_acc, info = run_cv(fit_fn, seed=args.seed, sample=args.sample,
                                          feature_set=args.features)
    if args.sample is None:
        train, _ = load_raw(); y = get_y(train)
        save_oof(name, oof, test_pred, y, cv_acc=cv_acc,
                 meta={"family": "cnn1d", "macro_f1": info["macro_f1"],
                       "features": args.features, "weighted": True})
    else:
        print("[run] sample mode — OOF NOT saved")


if __name__ == "__main__":
    main()
