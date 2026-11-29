"""Dataset utilities for LIMEN.

Loads the real UNSW-NB15 partitioned CSVs shipped in ``data/UNSW_NB15``
(``UNSW_NB15_training-set.csv`` / ``UNSW_NB15_testing-set.csv``), preprocesses
them deterministically (categorical one-hot with a train-fitted vocabulary,
signed log1p + standardization for numeric features) and returns numeric
DataFrames ready for tensor conversion.

Two targets are supported:
* ``label``      – binary normal/attack (the dataset's 0/1 column)
* ``attack_cat`` – 10-class attack category (Normal + 9 attack families)

Processed arrays are cached under ``data/UNSW_NB15/cache`` keyed by the
SHA-256 of both source CSVs, the target and the preprocessing version.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

DATA_ROOT = Path(r"D:\M TECH FINAL PROJECT\limen_app\data")
UNSW_DIR = DATA_ROOT / "UNSW_NB15"
TRAIN_CSV = UNSW_DIR / "UNSW_NB15_training-set.csv"
TEST_CSV = UNSW_DIR / "UNSW_NB15_testing-set.csv"
CACHE_DIR = UNSW_DIR / "cache"

PREPROC_VERSION = "limen-app-preproc-v1"
CATEGORICAL = ["proto", "service", "state"]
DROP_COLS = ["id", "attack_cat", "label"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_categories(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().replace({"": "none", "-": "none"})


def _featurize(df: pd.DataFrame, vocab: dict, numeric_cols: list,
               stats: Optional[dict]) -> Tuple[np.ndarray, dict]:
    num = df[numeric_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    num = np.sign(num) * np.log1p(np.abs(num))
    if stats is None:
        med = np.nanmedian(num, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        num = np.where(np.isfinite(num), num, med)
        mean = num.mean(axis=0)
        std = num.std(axis=0)
        std = np.where(std > 1e-12, std, 1.0)
        stats = {"median": med.tolist(), "mean": mean.tolist(), "std": std.tolist()}
    else:
        med = np.asarray(stats["median"])
        num = np.where(np.isfinite(num), num, med)
        mean = np.asarray(stats["mean"])
        std = np.asarray(stats["std"])
    num = ((num - mean) / std).astype(np.float32)

    blocks = [num]
    for col in CATEGORICAL:
        cats = vocab[col]
        index = {c: i for i, c in enumerate(cats)}
        other = index["__other__"]
        vals = _normalize_categories(df[col])
        idx = vals.map(lambda v: index.get(v, other)).to_numpy(dtype=np.int64)
        oh = np.zeros((len(df), len(cats)), dtype=np.float32)
        oh[np.arange(len(df)), idx] = 1.0
        blocks.append(oh)
    return np.concatenate(blocks, axis=1), stats


def preprocess_frames(train_df: pd.DataFrame, test_df: pd.DataFrame,
                      target: str = "label") -> dict:
    """Pure preprocessing on raw frames; returns arrays + metadata.

    The returned label arrays are integer-encoded; ``class_names`` maps codes
    to names. Feature columns exclude id/attack_cat/label.
    """
    if target not in ("label", "attack_cat"):
        raise ValueError(f"unknown target: {target}")
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df.columns = [c.strip().lstrip("\ufeff") for c in train_df.columns]
    test_df.columns = [c.strip().lstrip("\ufeff") for c in test_df.columns]

    if target == "label":
        class_names = ["normal", "attack"]
        y_train = train_df["label"].astype(int).to_numpy(dtype=np.int64)
        y_test = test_df["label"].astype(int).to_numpy(dtype=np.int64)
    else:
        cats_train = train_df["attack_cat"].astype(str).str.strip()
        cats_test = test_df["attack_cat"].astype(str).str.strip()
        class_names = sorted(cats_train.unique().tolist())
        index = {c: i for i, c in enumerate(class_names)}
        unknown = sorted(set(cats_test) - set(index))
        if unknown:
            raise ValueError(f"unknown attack_cat values in test set: {unknown}")
        y_train = cats_train.map(index).to_numpy(dtype=np.int64)
        y_test = cats_test.map(index).to_numpy(dtype=np.int64)

    vocab = {col: sorted(_normalize_categories(train_df[col]).unique().tolist()) + ["__other__"]
             for col in CATEGORICAL}
    numeric_cols = [c for c in train_df.columns
                    if c not in DROP_COLS and c not in CATEGORICAL]
    X_train, stats = _featurize(train_df, vocab, numeric_cols, None)
    X_test, _ = _featurize(test_df, vocab, numeric_cols, stats)
    return {"X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test,
            "class_names": class_names, "feature_dim": int(X_train.shape[1])}


def get_arrays(target: str = "label") -> dict:
    """Load (or build) the cached processed arrays for the given target."""
    if not TRAIN_CSV.is_file() or not TEST_CSV.is_file():
        raise FileNotFoundError(f"UNSW-NB15 CSVs not found under {UNSW_DIR}")
    fp = {"train_sha256": _sha256_file(TRAIN_CSV), "test_sha256": _sha256_file(TEST_CSV),
          "target": target, "preproc_version": PREPROC_VERSION}
    key = hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:24]
    cache_npz = CACHE_DIR / f"unsw_{target}_{key}.npz"
    cache_meta = CACHE_DIR / f"unsw_{target}_{key}.json"
    if cache_npz.is_file() and cache_meta.is_file():
        with np.load(cache_npz) as z:
            arrays = {k: z[k] for k in ("X_train", "y_train", "X_test", "y_test")}
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
    else:
        train_df = pd.read_csv(TRAIN_CSV, low_memory=False)
        test_df = pd.read_csv(TEST_CSV, low_memory=False)
        processed = preprocess_frames(train_df, test_df, target)
        arrays = {k: processed[k] for k in ("X_train", "y_train", "X_test", "y_test")}
        meta = {"class_names": processed["class_names"],
                "feature_dim": processed["feature_dim"], "fingerprint": fp}
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(cache_npz, **arrays)
        cache_meta.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        del train_df, test_df, processed
    return {**arrays, "class_names": meta["class_names"],
            "feature_dim": meta["feature_dim"]}


def _arrays_to_df(X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["label"] = y
    return df


def load_full_dataset(
    include_ground_truth: bool = True,
    train_test_split: bool = False,
    test_size: float = 0.3,
    random_state: int = 42,
    target: str = "label",
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Load the processed UNSW-NB15 training set (and official test set).

    Kept API-compatible with the earlier signature. ``train_test_split=True``
    returns the official testing partition (``test_size``/``random_state`` are
    accepted for compatibility but the official split is fixed). Labels are
    always returned in a column named ``label`` (integer-encoded).
    """
    arrays = get_arrays(target)
    train_df = _arrays_to_df(arrays["X_train"], arrays["y_train"])
    if train_test_split:
        test_df = _arrays_to_df(arrays["X_test"], arrays["y_test"])
        return train_df, test_df
    return train_df, None


def dataset_summary(df: pd.DataFrame) -> dict:
    rows, cols = df.shape
    summary = {"rows": int(rows), "columns": int(cols)}
    label_cols = [c for c in ["label", "class"] if c in df.columns]
    if label_cols:
        counts = df[label_cols[0]].value_counts().to_dict()
        summary["label_counts"] = {str(k): int(v) for k, v in counts.items()}
    return summary