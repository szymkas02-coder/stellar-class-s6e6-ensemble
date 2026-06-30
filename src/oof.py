"""Save / load OOF + test prediction matrices, with loud alignment checks.

Contract for every model:
  - oof  : (N_TRAIN, N_CLASSES) probabilities, rows in original train order
  - test : (N_TEST,  N_CLASSES) probabilities, rows in original test order
A model with no OOF file cannot enter the blend. A misaligned file must fail loudly,
never silently poison the ensemble.
"""
from __future__ import annotations
import json
import os
import glob
import numpy as np

from .config import OOF_DIR, OOF_INPUT_DIRS, N_TRAIN, N_TEST, N_CLASSES
from .cv import fold_id_array


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_oof(name: str, oof: np.ndarray, test: np.ndarray, y, cv_acc: float | None = None,
             meta: dict | None = None) -> None:
    """Persist oof_<name>.npy, test_<name>.npy and a small _<name>.json sidecar."""
    oof = np.asarray(oof, dtype=np.float32)
    test = np.asarray(test, dtype=np.float32)
    assert oof.shape == (N_TRAIN, N_CLASSES), f"oof shape {oof.shape} != {(N_TRAIN, N_CLASSES)}"
    assert test.shape == (N_TEST, N_CLASSES), f"test shape {test.shape} != {(N_TEST, N_CLASSES)}"
    # probabilities should roughly sum to 1 per row
    s = oof.sum(axis=1)
    assert np.allclose(s, 1.0, atol=1e-3), f"oof rows must sum to 1 (got mean {s.mean():.4f})"

    _ensure_dir(OOF_DIR)
    np.save(os.path.join(OOF_DIR, f"oof_{name}.npy"), oof)
    np.save(os.path.join(OOF_DIR, f"test_{name}.npy"), test)
    sidecar = {
        "name": name,
        "cv_acc": cv_acc,
        "fold_fingerprint": int(fold_id_array(y).sum()),  # cheap folds-identity check
        "n_train": N_TRAIN, "n_test": N_TEST, "n_classes": N_CLASSES,
    }
    if meta:
        sidecar.update(meta)
    with open(os.path.join(OOF_DIR, f"_{name}.json"), "w") as f:
        json.dump(sidecar, f, indent=2)
    print(f"[oof] saved {name}  cv_acc={cv_acc}")


def _find(fname: str) -> str | None:
    for d in OOF_INPUT_DIRS:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    return None


def load_oof(name: str) -> tuple[np.ndarray, np.ndarray]:
    oof_p = _find(f"oof_{name}.npy")
    test_p = _find(f"test_{name}.npy")
    if oof_p is None or test_p is None:
        raise FileNotFoundError(f"OOF for '{name}' not found in {OOF_INPUT_DIRS}")
    oof = np.load(oof_p)
    test = np.load(test_p)
    assert oof.shape == (N_TRAIN, N_CLASSES), f"{name}: bad oof shape {oof.shape}"
    assert test.shape == (N_TEST, N_CLASSES), f"{name}: bad test shape {test.shape}"
    return oof, test


def list_oof_names() -> list[str]:
    """Names of all available OOF files across input dirs (deduplicated, sorted)."""
    names = set()
    for d in OOF_INPUT_DIRS:
        for p in glob.glob(os.path.join(d, "oof_*.npy")):
            names.add(os.path.basename(p)[len("oof_"):-len(".npy")])
    return sorted(names)
