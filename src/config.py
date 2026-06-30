"""Project-wide constants. Import from here; never hardcode these elsewhere."""
from __future__ import annotations
import os

# --- The frozen CV scheme (THE linchpin — never change these) -----------------
N_SPLITS = 5
CV_SEED = 42

# --- Target ------------------------------------------------------------------
TARGET = "class"
CLASSES = ["GALAXY", "QSO", "STAR"]          # fixed column order for all prob matrices
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
N_CLASSES = len(CLASSES)

# --- Raw columns -------------------------------------------------------------
ID_COL = "id"
MAG_COLS = ["u", "g", "r", "i", "z"]         # SDSS magnitudes, smaller = brighter
COORD_COLS = ["alpha", "delta"]              # RA / Dec
CAT_COLS = ["spectral_type", "galaxy_population"]

# --- Paths: auto-detect local vs Kaggle --------------------------------------
# On Kaggle, competition data is mounted read-only and our code/OOF live in a dataset.
# Kaggle's exact mount paths vary (e.g. /kaggle/input/<slug> vs /kaggle/input/datasets/...),
# so we DISCOVER train.csv rather than hardcode it.
_ON_KAGGLE = os.path.exists("/kaggle/input")


def _discover_data_dir() -> str:
    import glob
    hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    # prefer the competition file (has 'class' column / lives near test.csv + sample_submission)
    for h in hits:
        d = os.path.dirname(h)
        if os.path.exists(os.path.join(d, "test.csv")) and \
           os.path.exists(os.path.join(d, "sample_submission.csv")):
            return d
    if hits:
        return os.path.dirname(hits[0])
    raise FileNotFoundError("could not locate train.csv under /kaggle/input")


def _discover_oof_input_dirs() -> list[str]:
    import glob
    dirs = ["/kaggle/working/oof"]
    # any oof/ folder inside an attached dataset (the workspace hub), wherever it mounts
    for p in glob.glob("/kaggle/input/**/oof", recursive=True):
        if os.path.isdir(p):
            dirs.append(p)
    # the OOF dataset stages files FLAT (no oof/ subdir): also accept any input dir that
    # directly contains oof_*.npy files (e.g. /kaggle/input/stellar-s6e6-oof/).
    seen = set(dirs)
    for p in glob.glob("/kaggle/input/**/oof_*.npy", recursive=True):
        d = os.path.dirname(p)
        if d not in seen:
            seen.add(d); dirs.append(d)
    return dirs


if _ON_KAGGLE:
    DATA_DIR = _discover_data_dir()
    # Each kernel writes its OOF to its own working dir, then we collect into the dataset.
    OOF_DIR = "/kaggle/working/oof"
    # Previously-saved OOF (the workspace dataset) is read from here when blending.
    OOF_INPUT_DIRS = _discover_oof_input_dirs()
else:
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(_ROOT, "data", "playground-series-s6e6")
    OOF_DIR = os.path.join(_ROOT, "oof")
    OOF_INPUT_DIRS = [OOF_DIR]

TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
TEST_CSV = os.path.join(DATA_DIR, "test.csv")
SAMPLE_SUB_CSV = os.path.join(DATA_DIR, "sample_submission.csv")

N_TRAIN = 577_347
N_TEST = 247_435


def find_original_csv() -> str | None:
    """Locate the ORIGINAL SDSS dataset (fedesoriano/stellar-classification-dataset-sdss17,
    `star_classification.csv`) — the REAL-labelled data the S6E6 generator was built from. Used
    for original-prior features (TE cats against real labels = a 2nd, decorrelated prior). Returns
    None if absent (callers degrade gracefully). On Kaggle: attach that dataset to the kernel."""
    import glob
    cands = []
    if _ON_KAGGLE:
        cands += glob.glob("/kaggle/input/**/star_classification.csv", recursive=True)
    else:
        cands += [os.path.join(DATA_DIR, "star_classification.csv"),
                  os.path.join(os.path.dirname(DATA_DIR), "star_classification.csv")]
    for p in cands:
        if os.path.exists(p):
            return p
    return None


ORIGINAL_CSV = find_original_csv()
