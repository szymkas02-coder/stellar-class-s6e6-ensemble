"""Wave 3 — TabNet (Tier-2 diversity, GPU). Requires `pytorch-tabnet` (kernel pip-installs it).

What it is: a deep net that uses SEQUENTIAL ATTENTION to choose which features to reason about
at each decision step (sparse, learnable feature masks), interleaving feature selection with
processing. That inductive bias is genuinely different from a plain MLP, a batch-ensemble MLP,
and a feature-tokenizer transformer — so it should correlate LESS with our existing nets and
actually add to the blend (unlike another MLP/TabM seed).

Run (Kaggle GPU):  python -m models.train_tabnet --seed 42 --epochs 40
Local smoke:       (skipped — pytorch-tabnet not installed locally)
"""
from __future__ import annotations
import argparse
import numpy as np

from src.config import N_CLASSES
from src.trainer import run_cv, drop_categoricals
from src.oof import save_oof
from src.data import load_raw, get_y


def _make_fit_fn(epochs, batch, lr, n_d, n_steps):
    import torch
    from sklearn.preprocessing import StandardScaler
    from pytorch_tabnet.tab_model import TabNetClassifier
    from src.trainer import pick_torch_device
    device = pick_torch_device()

    def fit_predict(X_tr, y_tr, X_va, X_te, seed, sample_weight=None):
        # ⚠️ sample_weight NOT wired (unlike train_mlp/tabm/cnn1d/ftt). pytorch-tabnet's .fit() takes
        # `weights=` (1=auto-balanced, or a per-class dict) — library-specific, not the hand-rolled
        # one-liner. Low priority (TabNet is saturated/weak in the blend). See LEARNINGS net-weighting note.
        Xtr, Xva, Xte = map(drop_categoricals, (X_tr, X_va, X_te))
        sc = StandardScaler().fit(Xtr)
        Xtr, Xva, Xte = (sc.transform(Xtr).astype(np.float32),
                         sc.transform(Xva).astype(np.float32),
                         sc.transform(Xte).astype(np.float32))
        clf = TabNetClassifier(
            n_d=n_d, n_a=n_d, n_steps=n_steps, gamma=1.3, seed=seed,
            optimizer_params=dict(lr=lr), verbose=0, device_name=device)
        clf.fit(Xtr, y_tr, max_epochs=epochs, batch_size=batch,
                virtual_batch_size=batch // 8, patience=epochs)  # no early stop -> stable OOF
        return clf.predict_proba(Xva), clf.predict_proba(Xte)
    return fit_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=2e-2)
    ap.add_argument("--n-d", type=int, default=32)
    ap.add_argument("--n-steps", type=int, default=4)
    ap.add_argument("--sample", type=int, default=None)
    args = ap.parse_args()

    name = f"tabnet_s{args.seed}"
    fit_fn = _make_fit_fn(args.epochs, args.batch, args.lr, args.n_d, args.n_steps)
    print(f"[run] full 5-fold OOF for {name}")
    oof, test_pred, cv_acc, info = run_cv(fit_fn, seed=args.seed, sample=args.sample)
    if args.sample is None:
        train, _ = load_raw(); y = get_y(train)
        save_oof(name, oof, test_pred, y, cv_acc=cv_acc,
                 meta={"family": "tabnet", "macro_f1": info["macro_f1"]})
    else:
        print("[run] sample mode — OOF NOT saved")


if __name__ == "__main__":
    main()
