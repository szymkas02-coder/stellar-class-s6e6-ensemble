"""Wave next — pytorch_tabular model zoo (Tier-2 diversity, GPU). One script, many architectures.

Requires `pytorch_tabular` (kernel pip-installs it). Covers several genuinely-different NN families
in one parameterized script, so we get architectural diversity cheaply:
  gandalf      : GANDALF — gated adaptive network, learnable feature gating.
  tabtransformer: TabTransformer — transformer over categorical tokens (our cats are strong priors).
  dcn          : DCNv2 — explicit cross-network (feature interactions) + deep part.
  node         : NODE — Neural Oblivious Decision Ensembles (differentiable trees, bridges GBDT/NN).
  ftt          : a pytorch_tabular FT-Transformer (different impl than our hand-rolled one).

Each is a different inductive bias -> potential blend decorrelation. NO tuning (Tier-2 defaults).

Run (Kaggle GPU):  python -m models.train_pytorch_tabular --arch gandalf --seed 42
Local smoke:       (skipped — pytorch_tabular not installed locally)
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd

from src.config import N_CLASSES, CAT_COLS
from src.trainer import run_cv
from src.oof import save_oof
from src.data import load_raw, get_y


def _make_fit_fn(arch, epochs, batch, lr):
    from pytorch_tabular import TabularModel
    from pytorch_tabular.config import (DataConfig, TrainerConfig, OptimizerConfig)
    from pytorch_tabular.models import (
        GANDALFConfig, TabTransformerConfig, CategoryEmbeddingModelConfig,
        FTTransformerConfig, NodeConfig)
    try:
        from pytorch_tabular.models import DCNConfig  # name varies across versions
    except Exception:
        DCNConfig = None

    def model_config():
        common = dict(task="classification", learning_rate=lr)
        if arch == "gandalf":
            return GANDALFConfig(**common, gflu_stages=4)
        if arch == "tabtransformer":
            return TabTransformerConfig(**common)
        if arch == "ftt":
            return FTTransformerConfig(**common)
        if arch == "node":
            return NodeConfig(**common, num_layers=2, num_trees=256)
        if arch == "dcn" and DCNConfig is not None:
            return DCNConfig(**common)
        # fallback: a plain category-embedding MLP (still useful diversity)
        return CategoryEmbeddingModelConfig(**common, layers="256-128-64")

    def fit_predict(X_tr, y_tr, X_va, X_te, seed, sample_weight=None):
        # ⚠️ sample_weight NOT wired (unlike train_mlp/tabm/cnn1d/ftt). pytorch_tabular needs a
        # weighted sampler / custom loss via its config — library-specific, not the hand-rolled
        # one-liner. Low priority. See LEARNINGS.md net loss-weighting note.
        # pytorch_tabular wants a single dataframe with the target column + named features.
        # NOTE: with use_target_encoding=True the harness has ALREADY target-encoded every extra
        # category col (e.g. rawsky2's artifact floor-bins + sky_cell) into numeric te_* columns
        # and dropped the raw strings — so here only the 2 base CAT_COLS remain as categoricals
        # (passed native to the library) and everything else (incl. te_*) is continuous. That's
        # what we want: the net consumes the TE'd artifact signal as numerics, not as raw
        # high-cardinality embeddings (art_alpha1 alone has ~274 levels — useless as a raw token).
        feat_cols = [c for c in X_tr.columns]
        cat_cols = [c for c in CAT_COLS if c in feat_cols]
        cont_cols = [c for c in feat_cols if c not in cat_cols]

        def with_target(X, y=None):
            d = X.copy()
            for c in cat_cols:
                d[c] = d[c].astype(str)
            if y is not None:
                d["class"] = y
            return d

        data_cfg = DataConfig(target=["class"], continuous_cols=cont_cols,
                              categorical_cols=cat_cols)
        trainer_cfg = TrainerConfig(max_epochs=epochs, batch_size=batch, accelerator="auto",
                                    devices=1, early_stopping=None, checkpoints=None,
                                    progress_bar="none", seed=seed)
        opt_cfg = OptimizerConfig()
        tm = TabularModel(data_config=data_cfg, model_config=model_config(),
                          optimizer_config=opt_cfg, trainer_config=trainer_cfg, verbose=False)
        tm.fit(train=with_target(X_tr, y_tr))

        def proba(X):
            pred = tm.predict(with_target(X))
            prob_cols = [c for c in pred.columns if c.endswith("_probability")]
            P = pred[sorted(prob_cols)].to_numpy()
            return P / P.sum(1, keepdims=True)
        return proba(X_va), proba(X_te)
    return fit_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True,
                    choices=["gandalf", "tabtransformer", "ftt", "node", "dcn"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--features", default="full",
                    help="feature_set passed to build_features (e.g. rawsky2)")
    ap.add_argument("--suffix", default="", help="name suffix to keep variant OOFs distinct")
    args = ap.parse_args()

    name = f"{args.arch}{('_'+args.suffix) if args.suffix else ''}_s{args.seed}"
    fit_fn = _make_fit_fn(args.arch, args.epochs, args.batch, args.lr)
    # use_target_encoding=True so the harness TEs any EXTRA category cols (artifact bins, sky_cell)
    # into numeric te_* cols the net consumes; the 2 base CAT_COLS still pass native to the library.
    use_te = args.features != "full"
    print(f"[run] full 5-fold OOF for {name} (features={args.features}, te={use_te})", flush=True)
    oof, test_pred, cv_acc, info = run_cv(fit_fn, seed=args.seed, sample=args.sample,
                                          feature_set=args.features,
                                          use_target_encoding=use_te)
    if args.sample is None:
        train, _ = load_raw(); y = get_y(train)
        save_oof(name, oof, test_pred, y, cv_acc=cv_acc,
                 meta={"family": f"pt_tabular_{args.arch}", "features": args.features,
                       "macro_f1": info["macro_f1"]})
    else:
        print("[run] sample mode — OOF NOT saved")


if __name__ == "__main__":
    main()
