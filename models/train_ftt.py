"""Wave 3 — FT-Transformer (Feature Tokenizer + Transformer) (Tier-2 diversity, GPU).

What it is: each numeric feature is turned into a learned token (a d-dim embedding scaled by
the feature value), a [CLS] token is prepended, and a small Transformer encoder applies
self-attention ACROSS features. The [CLS] output is classified. Attention over columns is a
genuinely different inductive bias from trees and from plain/PLR MLPs -> good blend diversity.

Run (Kaggle GPU):  python -m models.train_ftt --seed 42 --epochs 25
Local smoke:       python -m models.train_ftt --sample 20000 --epochs 1
"""
from __future__ import annotations
import argparse
import numpy as np

from src.config import N_CLASSES
from src.trainer import run_cv, drop_categoricals
from src.oof import save_oof
from src.data import load_raw, get_y


def _make_fit_fn(epochs, batch, lr, d_token, n_heads, n_layers, dropout):
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler
    from src.trainer import pick_torch_device
    device = pick_torch_device()

    class FTT(nn.Module):
        def __init__(self, n_features):
            super().__init__()
            # per-feature linear tokenizer: token_j = w_j * x_j + b_j  (each in R^d_token)
            self.weight = nn.Parameter(torch.randn(n_features, d_token) * 0.02)
            self.bias = nn.Parameter(torch.zeros(n_features, d_token))
            self.cls = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=d_token, nhead=n_heads, dim_feedforward=d_token * 2,
                dropout=dropout, batch_first=True, activation="gelu")
            self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
            self.head = nn.Sequential(nn.LayerNorm(d_token), nn.Linear(d_token, N_CLASSES))

        def forward(self, x):                       # x: (B, F)
            tok = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)  # (B,F,d)
            cls = self.cls.expand(x.size(0), -1, -1)                                   # (B,1,d)
            h = self.encoder(torch.cat([cls, tok], dim=1))                            # (B,1+F,d)
            return self.head(h[:, 0])                                                  # (B,C)

    def fit_predict(X_tr, y_tr, X_va, X_te, seed, sample_weight=None):
        # Balanced sample_weight wired into the loss (metric is BALANCED accuracy): per-row CE × row
        # weight, normalised by batch weight sum so the effective LR is unchanged. None => unweighted.
        torch.manual_seed(seed)
        Xtr, Xva, Xte = map(drop_categoricals, (X_tr, X_va, X_te))
        sc = StandardScaler().fit(Xtr)
        Xtr, Xva, Xte = (sc.transform(Xtr).astype(np.float32),
                         sc.transform(Xva).astype(np.float32),
                         sc.transform(Xte).astype(np.float32))
        net = FTT(Xtr.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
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
                for i in range(0, len(t), 4096):
                    out.append(torch.softmax(net(t[i:i + 4096]), 1).cpu().numpy())
                return np.vstack(out)
            return pred(Xva), pred(Xte)
    return fit_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-token", type=int, default=64)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--features", default="full", help="feature set (see build_features)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--sample", type=int, default=None)
    args = ap.parse_args()

    name = f"ftt_{args.suffix}_s{args.seed}" if args.suffix else f"ftt_s{args.seed}"
    fit_fn = _make_fit_fn(args.epochs, args.batch, args.lr, args.d_token, args.n_heads,
                          args.n_layers, args.dropout)
    print(f"[run] full 5-fold OOF for {name} ({args.features})")
    oof, test_pred, cv_acc, info = run_cv(fit_fn, seed=args.seed, sample=args.sample,
                                          feature_set=args.features)
    if args.sample is None:
        train, _ = load_raw(); y = get_y(train)
        save_oof(name, oof, test_pred, y, cv_acc=cv_acc,
                 meta={"family": "ft_transformer", "macro_f1": info["macro_f1"],
                       "features": args.features, "weighted": True})
    else:
        print("[run] sample mode — OOF NOT saved")


if __name__ == "__main__":
    main()
