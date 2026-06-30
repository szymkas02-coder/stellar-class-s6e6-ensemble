"""The ONE frozen cross-validation scheme. Every model imports get_folds() from here.

This is the linchpin of the whole methodology: identical fold indices across all models
make their OOF predictions alignable row-for-row, which is what makes the blend honest.
DO NOT change N_SPLITS or CV_SEED — doing so invalidates every saved OOF file.
"""
from __future__ import annotations
import numpy as np
from sklearn.model_selection import StratifiedKFold

from .config import N_SPLITS, CV_SEED


def get_skf() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=CV_SEED)


def get_folds(y) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the frozen list of (train_idx, val_idx) for the given target array.

    `y` must be the full training target in original row order. The split depends only
    on len(y) and the class labels, so it is identical for every caller.
    """
    y = np.asarray(y)
    skf = get_skf()
    return list(skf.split(np.zeros(len(y)), y))


def fold_id_array(y) -> np.ndarray:
    """Per-row fold id (0..N_SPLITS-1) = the fold in which each row is the VALIDATION row.

    Handy as a sanity fingerprint: two OOF files built on the same folds must produce the
    same fold_id_array. Saved alongside OOF by oof.save_oof for alignment checks.
    """
    y = np.asarray(y)
    fids = np.full(len(y), -1, dtype=np.int8)
    for k, (_, val_idx) in enumerate(get_folds(y)):
        fids[val_idx] = k
    assert (fids >= 0).all(), "every row must be a validation row in exactly one fold"
    return fids
