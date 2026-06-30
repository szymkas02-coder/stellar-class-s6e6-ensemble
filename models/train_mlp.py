"""Wave 3 — MLP with PLR (periodic-linear) numeric embeddings (Tier-2 diversity, GPU).

What it is: a plain feed-forward net, but each numeric feature is first expanded with
periodic (sin/cos of learned frequencies) + linear embeddings before the MLP. PLR embeddings
are a strong, simple way to make MLPs competitive on tabular data. A neural error surface is
maximally diverse from the tree models -> good for the blend.

Designed to run on a Kaggle GPU kernel. Falls back to CPU (slow) for local smoke checks only.

Run (Kaggle GPU):  python -m models.train_mlp --seed 42 --epochs 30
Local smoke:       python -m models.train_mlp --sample 20000 --epochs 2
"""
from __future__ import annotations
import argparse
import numpy as np

from src.config import N_CLASSES
from src.trainer import run_cv, score_one_split, drop_categoricals
from src.oof import save_oof
from src.data import load_raw, get_y


def _make_fit_fn(epochs, batch, lr, n_freqs, hidden, dropout, n_layers=2, weight_decay=1e-4):
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler
    from src.trainer import pick_torch_device

    device = pick_torch_device()

    class PLR(nn.Module):
        """Per-feature periodic-linear embedding."""
        def __init__(self, n_features, n_freqs, d_out):
            super().__init__()
            self.freqs = nn.Parameter(torch.randn(n_features, n_freqs) * 0.1)
            self.lin = nn.Linear(n_features * (2 * n_freqs + 1), d_out)

        def forward(self, x):  # x: (B, F)
            z = x.unsqueeze(-1) * self.freqs.unsqueeze(0) * 2 * np.pi  # (B,F,K)
            emb = torch.cat([torch.sin(z), torch.cos(z), x.unsqueeze(-1)], dim=-1)  # (B,F,2K+1)
            return self.lin(emb.flatten(1))

    class Net(nn.Module):
        def __init__(self, n_features):
            super().__init__()
            self.plr = PLR(n_features, n_freqs, hidden)
            blocks = [nn.ReLU(), nn.BatchNorm1d(hidden), nn.Dropout(dropout)]
            for _ in range(max(1, n_layers) - 1):       # n_layers hidden blocks (>=1)
                blocks += [nn.Linear(hidden, hidden), nn.ReLU(),
                           nn.BatchNorm1d(hidden), nn.Dropout(dropout)]
            blocks += [nn.Linear(hidden, N_CLASSES)]
            self.body = nn.Sequential(*blocks)

        def forward(self, x):
            return self.body(self.plr(x))

    def fit_predict(X_tr, y_tr, X_va, X_te, seed, sample_weight=None):
        # Balanced sample_weight (the competition metric is BALANCED accuracy) is wired into the
        # loss: per-row CE multiplied by the row weight, mean-normalised by the batch weight sum so
        # the effective LR is unchanged. None => unweighted (reduction='mean' equivalent).
        torch.manual_seed(seed)
        Xtr, Xva, Xte = map(drop_categoricals, (X_tr, X_va, X_te))
        sc = StandardScaler().fit(Xtr)
        Xtr, Xva, Xte = (sc.transform(Xtr).astype(np.float32),
                         sc.transform(Xva).astype(np.float32),
                         sc.transform(Xte).astype(np.float32))
        net = Net(Xtr.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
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
                if wt is not None:
                    w = wt[idx]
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
                    out.append(torch.softmax(net(t[i:i + 8192]), 1).cpu().numpy())
                return np.vstack(out)
            return pred(Xva), pred(Xte)
    return fit_predict


def tune_mlp(n_trials, seed, sample, tune_epochs, tune_timeout=None, feature_set="full",
             te_max_card=None):
    """Optuna sweep over MLP-PLR arch/optim (user 2026-06-26: 'tune to the limit'). Single-split
    objective on a SUBSAMPLE with FEWER epochs (tune_epochs) so each trial is fast on GPU — the
    ranking transfers to the full-epoch final fit (same tuning principle as the GBDTs)."""
    import optuna, time
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()

    def objective(trial):
        p = dict(
            lr=trial.suggest_float("lr", 3e-4, 6e-3, log=True),
            n_freqs=trial.suggest_int("n_freqs", 4, 24),
            hidden=trial.suggest_categorical("hidden", [256, 384, 512, 768]),  # bigger capacity
            dropout=trial.suggest_float("dropout", 0.0, 0.4),
            batch=trial.suggest_categorical("batch", [2048, 4096, 8192]),
            n_layers=trial.suggest_int("n_layers", 2, 4),                       # depth
            weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        )
        fit = _make_fit_fn(tune_epochs, p["batch"], p["lr"], p["n_freqs"], p["hidden"], p["dropout"],
                           n_layers=p["n_layers"], weight_decay=p["weight_decay"])
        return score_one_split(fit, seed=seed, sample=sample, feature_set=feature_set,
                               te_max_card=te_max_card)

    def _log(s_, t_):
        print(f"[tune] trial {t_.number+1}/{n_trials}  bacc={t_.value}  "
              f"best={s_.best_value:.5f}  elapsed={time.time()-t0:.0f}s", flush=True)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=n_trials, callbacks=[_log], timeout=tune_timeout)
    print(f"[tune] best subsample BALANCED acc={study.best_value:.5f}\n[tune] best={study.best_params}")
    return study.best_params


def _fit_from(params, epochs):
    """Build a fit_fn from a param dict (tuned or explicit), tolerating missing optional keys."""
    return _make_fit_fn(epochs, params["batch"], params["lr"], params["n_freqs"], params["hidden"],
                        params["dropout"], n_layers=params.get("n_layers", 2),
                        weight_decay=params.get("weight_decay", 1e-4))


def main():
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="if set, train the (tuned/explicit) config on EACH seed and AVERAGE the OOF "
                         "(a self-contained seed-bag — fills a big GPU budget, strengthens the single)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--n-freqs", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--features", default="full", help="feature set (see build_features)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--te-max-card", type=int, default=None,
                    help="drop categoricals with > this many levels before TE (Deotte uses 5000)")
    ap.add_argument("--trials", type=int, default=0,
                    help="Optuna trials for arch/optim; 0 = use the explicit --lr/--hidden/... flags")
    ap.add_argument("--tune-sample", type=int, default=80000)
    ap.add_argument("--tune-epochs", type=int, default=12, help="epochs per tuning trial (fast)")
    ap.add_argument("--tune-timeout", type=int, default=None)
    ap.add_argument("--sample", type=int, default=None)
    args = ap.parse_args()

    name = f"mlp_{args.suffix}_s{args.seed}" if args.suffix else f"mlp_s{args.seed}"

    # tune once (on args.seed); the winning config is then used for every bag seed.
    tuned = None
    if args.trials > 0 and args.sample is None:
        print(f"[tune] MLP Optuna {args.trials} trials ({args.features}, {args.tune_epochs} ep/trial)")
        tuned = tune_mlp(args.trials, args.seed, args.tune_sample, args.tune_epochs,
                         args.tune_timeout, feature_set=args.features, te_max_card=args.te_max_card)
        params = tuned
    else:
        params = dict(batch=args.batch, lr=args.lr, n_freqs=args.n_freqs, hidden=args.hidden,
                      dropout=args.dropout, n_layers=args.n_layers, weight_decay=args.weight_decay)

    seeds = args.seeds if args.seeds else [args.seed]
    train, _ = load_raw(); y = get_y(train)
    oof_sum = test_sum = None
    for sd in seeds:
        print(f"[run] {'bag ' if len(seeds) > 1 else ''}5-fold OOF for {name} seed={sd} ({args.features})",
              flush=True)
        oof, test_pred, cv_acc, info = run_cv(_fit_from(params, args.epochs), seed=sd,
                                              sample=args.sample, feature_set=args.features,
                                              te_max_card=args.te_max_card)
        print(f"[run]   seed {sd}: balanced acc={cv_acc:.5f}", flush=True)
        oof_sum = oof if oof_sum is None else oof_sum + oof
        test_sum = test_pred if test_sum is None else test_sum + test_pred
    oof_avg = oof_sum / len(seeds); test_avg = test_sum / len(seeds)

    if args.sample is None:
        bacc = balanced_accuracy_score(y, oof_avg.argmax(1))
        f1 = f1_score(y, oof_avg.argmax(1), average="macro")
        print(f"[run] FINAL ({len(seeds)}-seed bag) balanced acc={bacc:.5f}  macro-F1={f1:.4f}", flush=True)
        save_oof(name, oof_avg, test_avg, y, cv_acc=bacc,
                 meta={"family": "mlp_plr", "macro_f1": f1, "epochs": args.epochs,
                       "features": args.features, "weighted": True, "tuned": tuned,
                       "bag_seeds": seeds})
    else:
        print("[run] sample mode — OOF NOT saved")


if __name__ == "__main__":
    main()
