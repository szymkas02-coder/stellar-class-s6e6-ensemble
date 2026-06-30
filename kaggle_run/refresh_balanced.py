"""Balanced-accuracy leaderboard + retrain-progress tracker (the CORRECTED metric, 2026-06-25).

Scores every local OOF on BALANCED accuracy (the real competition metric) and SPLITS the table into:
  - ✅ WEIGHTED (corrected)  — trained with balanced sample_weight  (sidecar `weighted: true`, or `w` suffix)
  - ⏳ UNWEIGHTED (pending)   — the old plain-acc-trained OOF, still to be retrained

so we can see at a glance which models have been retrained on the right metric. Writes/prints a markdown
table you can paste into local_leaderboard_balanced.md. Does NOT touch the old plain-acc leaderboard.

  python kaggle_run/refresh_balanced.py            # print the balanced board (markdown)
  python kaggle_run/refresh_balanced.py --write    # also overwrite local_leaderboard_balanced.md body
"""
from __future__ import annotations
import argparse, glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OOF_DIR = os.path.join(ROOT, "oof")
BOARD = os.path.join(ROOT, "local_leaderboard_balanced.md")


def is_weighted(name: str, sidecar: dict) -> bool:
    """A model is 'corrected' if trained with balanced sample_weight. Detected by the explicit
    sidecar flag `weighted: true` (written by the corrected GBDT trainers), OR by our retrain
    naming convention where the feature-suffix token ENDS IN 'w' AND its features value also ends
    in '2coarsew'/'skyw'/etc. We must NOT match the literal word 'raw' (ends in 'w' but is a
    feature name, not a weight marker) — so require the sidecar flag for anything ambiguous."""
    if sidecar.get("weighted") is True:
        return True
    # fallback for sidecars lacking the flag: a suffix token like 'rawsky2coarsew' / 'rawskyw'
    # (ends in 'w' but is NOT exactly 'raw'); explicit and excludes the bare 'raw' feature.
    parts = name.split("_")
    for p in parts[1:-1]:
        if p.endswith("w") and p not in ("raw",) and len(p) > 3:
            return True
    return False


def collect():
    from sklearn.metrics import (balanced_accuracy_score, accuracy_score, recall_score,
                                 f1_score)
    from src.data import load_raw, get_y
    from src.oof import load_oof
    train, _ = load_raw(); y = get_y(train)
    rows = []
    for jf in glob.glob(os.path.join(OOF_DIR, "_*.json")):
        d = json.load(open(jf)); name = d["name"]
        try:
            p = load_oof(name)[0].argmax(1)
            if len(p) != len(y):
                continue
        except Exception:
            continue
        rows.append(dict(
            name=name, fam=d.get("family", "?"), feats=d.get("features", "?"),
            bacc=balanced_accuracy_score(y, p), acc=accuracy_score(y, p),
            mf1=f1_score(y, p, average="macro"),
            star=recall_score(y, p, average=None)[2],   # STAR is class index 2
            weighted=is_weighted(name, d),
            tune=d.get("tune"),
        ))
    rows.sort(key=lambda r: -r["bacc"])
    return rows


def _main_table(rows, weighted_only):
    """Richer than the old plain-acc board (best of both layouts the user liked):
    rank | model | family | feats | BAL-acc | plain | macroF1 | STARrec | note.
    BAL-acc is the REAL metric (headline, ranked on it); `plain` is shown to compare against the old
    history; `note` auto-shows the Δ vs the unweighted twin for retrained models."""
    sub = [r for r in rows if r["weighted"] == weighted_only]
    by_name = {r["name"]: r for r in rows}
    out = ["| rank | model | family | feats | BAL-acc | plain | macroF1 | STARrec | note |",
           "|------|-------|--------|-------|---------|-------|---------|---------|------|"]
    if not sub:
        out.append("| — | _(none retrained yet)_ | | | | | | | |")
        return out
    for i, r in enumerate(sub, 1):
        note = ""
        # for a weighted model, show the gain over its unweighted twin (strip trailing 'w' from the suffix)
        if weighted_only:
            twin = r["name"].replace("w_s", "_s", 1)
            if twin in by_name and twin != r["name"]:
                note = f"**+{r['bacc']-by_name[twin]['bacc']:.5f}** vs unweighted twin"
        b = "**" if weighted_only else ""
        out.append(f"| {i} | {b}{r['name']}{b} | {r['fam']} | {r['feats']} | "
                   f"{b}{r['bacc']:.5f}{b} | {r['acc']:.5f} | {r['mf1']:.4f} | {r['star']:.4f} | {note} |")
    return out


def _optuna_table(rows):
    """Auto-generated from each sidecar's `tune` (trials/tune_sample/topk). Only models that carry it."""
    out = ["| model | family | trials | tune-sample | topk | weighted | notes |",
           "|-------|--------|--------|-------------|------|----------|-------|"]
    tuned = [r for r in rows if r["tune"]]
    tuned.sort(key=lambda r: (not r["weighted"], -r["bacc"]))
    for r in tuned:
        t = r["tune"]
        ts = t.get("tune_sample", "?")
        tss = f"{ts//1000}k" if isinstance(ts, int) else str(ts)
        wmark = "✅ yes" if r["weighted"] else "—"
        out.append(f"| {r['name']} | {r['fam']} | {t.get('trials','?')} | {tss} | "
                   f"{t.get('topk','?')} | {wmark} | balanced-acc objective |")
    if len(tuned) <= 0:
        out.append("| — | _(no tuned sidecars yet)_ | | | | | |")
    out.append("")
    out.append("> Models without a `tune` sidecar (nets/classical/linear) are NOT Optuna-tuned — fixed configs")
    out.append("> (Tier-2 diversity / sane defaults). Winning hyperparams live in each `oof/_<name>.json`.")
    return out


# Balanced-accuracy blend history — APPEND a row each session (mirrors the old plain-acc table).
BLEND_HISTORY = [
    ("2026-06-25", "old-27 re-scored (unweighted OOF, balanced blender)", "0.96777", "—"),
    ("2026-06-25", "+ cat_rawsky2 (28)", "0.96861", "subs/submission.csv — **LB 0.96944** (gap -0.0008)"),
    ("2026-06-25", "28 + 6 weighted appended (34)", "0.96869", "+0.00008 (weighted twins ~0.99 corr → flat)"),
    ("2026-06-25", "weighted-SWAP: twins replaced (30)", "0.96873", "subs/submission.csv (new best CV; LB TBD)"),
]


def render(rows) -> str:
    w = [r for r in rows if r["weighted"]]
    u = [r for r in rows if not r["weighted"]]
    out = []
    out.append("## ✅ WEIGHTED — corrected models (trained with balanced sample_weight)\n")
    out += _main_table(rows, weighted_only=True)
    out.append(f"\n_{len(w)} weighted models retrained so far. ★ these are the ones to BLEND._\n")
    out.append("## ⏳ UNWEIGHTED — pending retrain (old plain-acc OOF, balanced score shown)\n")
    out += _main_table(rows, weighted_only=False)
    out.append(f"\n_{len(u)} models still on unweighted OOF — retrain (weighted) to promote them above._\n")
    out.append("## Optuna / tuning settings per model")
    out.append("Auto-generated from each `oof/_<name>.json` sidecar `tune` field. `trials` = Optuna trials;")
    out.append("`tune-sample` = rows per single-split trial; `topk` = top-K re-ranked on the full fold-0 split.")
    out.append("Every tuned model now optimises **balanced accuracy** on a balanced-weighted split.\n")
    out += _optuna_table(rows)
    out.append("")
    out.append("## Blend history — BALANCED accuracy")
    out.append("| date | members | BAL-CV | sub / LB |")
    out.append("|------|---------|--------|----------|")
    for d, m, cv, sub in BLEND_HISTORY:
        out.append(f"| {d} | {m} | {cv} | {sub} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="also write the body into local_leaderboard_balanced.md")
    args = ap.parse_args()
    rows = collect()
    body = render(rows)
    # Windows consoles (cp1250) choke on emoji; print an ASCII-safe view, file stays utf-8
    sys.stdout.reconfigure(errors="replace")
    print(body.encode("ascii", "replace").decode())
    if args.write:
        header = ("# Local Leaderboard — BALANCED accuracy (the REAL competition metric)\n\n"
                  "Auto-generated by `python kaggle_run/refresh_balanced.py --write`. Single models ranked by\n"
                  "frozen-fold (5×Strat, seed 42) CV **balanced accuracy** = mean per-class recall. This board\n"
                  "tracks the METRIC CORRECTION (2026-06-25): the WEIGHTED section is models retrained with\n"
                  "balanced `sample_weight`; the UNWEIGHTED section is the old plain-acc OOF awaiting retrain.\n"
                  "The historical plain-acc table lives in `local_leaderboard.md` (kept, not deleted).\n\n"
                  "> 🎯 **STANDING PRIORITY (next sessions): SYSTEMATICALLY RETRAIN ALL/MOST MODELS WEIGHTED,\n"
                  "> BEST-FIRST.** The approach is validated (a blend of WRONG-metric models still hit LB 0.96944;\n"
                  "> one weighted retrain gained +0.0056 balanced). No new method needed — just re-run every\n"
                  "> model with the now-default balanced `sample_weight` and re-blend. **Order = the UNWEIGHTED\n"
                  "> table below, top-down** (highest balanced-acc unweighted models are the most promising to\n"
                  "> retrain first): rawsky2/rawsky GBDTs → rich/raw/full GBDTs → histgb → nets (need loss\n"
                  "> weighting first) → classical/linear. Each retrain PROMOTES a model from ⏳ to ✅ here; keep\n"
                  "> any whose weighted twin raises the balanced-CV blend. Goal: the whole blend on weighted OOF.\n\n"
                  "> ⏳⏳ **FETCH FIRST (left running 2026-06-25):** 7 weighted jobs were in-flight at session\n"
                  "> close — pull, refresh, then re-blend (weighted-SWAP). See the LEARNINGS top-of-log note:\n"
                  "> `collect.py --pull w-cat-rawsky2 w-lgbm-rawskyfine w-xgb-rawsky2 w-lgbm-rawsky2fine "
                  "w-lgbm-rawskycoarse w-ftt-rawsky2 w-cnn1d-rawsky2`\n\n")
        open(BOARD, "w", encoding="utf-8").write(header + body + "\n")
        print(f"\n[wrote] {BOARD}")


if __name__ == "__main__":
    main()
