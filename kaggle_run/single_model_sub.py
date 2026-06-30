"""Write a submission CSV from ONE model's saved test predictions (argmax → class labels).
Used for the 'is the blend overengineered?' diagnostic — submit a strong single and compare LB.

  python kaggle_run/single_model_sub.py --name lgbm_rawsky_bag --out subs/single_lgbm_rawsky_bag.csv
"""
import sys, os, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import pandas as pd
from src.config import CLASSES, SAMPLE_SUB_CSV
from src.oof import load_oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="model name (oof_<name>.npy / test_<name>.npy)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    _, test = load_oof(args.name)             # (N_TEST, N_CLASSES) probabilities
    pred_idx = test.argmax(1)
    sub = pd.read_csv(SAMPLE_SUB_CSV)
    sub["class"] = [CLASSES[i] for i in pred_idx]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    sub.to_csv(args.out, index=False)
    # quick distribution sanity print
    vc = pd.Series(sub["class"]).value_counts(normalize=True).round(4).to_dict()
    print(f"[single] wrote {args.out}  ({len(sub)} rows)  class dist={vc}", flush=True)


if __name__ == "__main__":
    main()
