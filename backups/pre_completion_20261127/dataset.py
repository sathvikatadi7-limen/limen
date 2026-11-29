"""Dataset utilities for LIMEN.

This module provides functions to load the UNSW‑NB15 dataset from the local ``data``
folder.  The dataset consists of several CSV files (UNSW_NB15_1.csv …
UNSW_NB15_4.csv) and auxiliary tables.  The primary function ``load_full_dataset``
returns a single :class:`pandas.DataFrame` containing all feature columns and a
``label`` column with the ground‑truth class.

If the optional ``train_test_split`` flag is ``True`` the function also returns a
tuple ``(train_df, test_df)`` using a stratified split.
"""

from pathlib import Path
from typing import Tuple, List, Optional
import pandas as pd

DATA_ROOT = Path(r"D:\M TECH FINAL PROJECT\limen_app\data")

# Expected CSV filenames (adjust if your files have different names)
FEATURE_FILES = [
    "UNSW_NB15_1.csv",
    "UNSW_NB15_2.csv",
    "UNSW_NB15_3.csv",
    "UNSW_NB15_4.csv",
]
GROUND_TRUTH_FILE = "UNSW_NB15_GT.csv"  # contains a column named 'label' or 'class'

def _load_csv(name: str) -> pd.DataFrame:
    """Load a CSV file from the data directory.

    Parameters
    ----------
    name: str
        Name of the CSV file (must exist in ``DATA_ROOT``).

    Returns
    -------
    pandas.DataFrame
    """
    path = DATA_ROOT / name
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    return pd.read_csv(path, low_memory=False)

def load_feature_parts() -> List[pd.DataFrame]:
    """Load each of the feature CSV parts and return them as a list.

    Returns
    -------
    list of pandas.DataFrame
        One DataFrame per feature file, in the order defined in ``FEATURE_FILES``.
    """
    parts = []
    for file in FEATURE_FILES:
        parts.append(_load_csv(file))
    return parts

def load_ground_truth() -> pd.DataFrame:
    """Load the ground‑truth CSV containing the label column.

    Returns
    -------
    pandas.DataFrame
    """
    return _load_csv(GROUND_TRUTH_FILE)

def load_full_dataset(
    include_ground_truth: bool = True,
    train_test_split: bool = False,
    test_size: float = 0.3,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Load and optionally split the entire UNSW‑NB15 dataset.

    Parameters
    ----------
    include_ground_truth: bool, default True
        If ``True`` the returned DataFrame will have a ``label`` column merged
        from the ground‑truth file.
    train_test_split: bool, default False
        If ``True`` a stratified train‑test split is performed and the function
        returns ``(train_df, test_df)``.  When ``False`` only ``train_df`` (the
        full dataset) is returned and the second element is ``None``.
    test_size: float, default 0.3
        Proportion of the data to allocate to the test set when splitting.
    random_state: int, default 42
        Random seed for reproducibility.

    Returns
    -------
    tuple
        ``(df, test_df)`` where ``df`` is the full (or training) DataFrame and
        ``test_df`` is ``None`` unless ``train_test_split`` is ``True``.
    """
    # Load all feature parts and concatenate them vertically
    parts = load_feature_parts()
    full_features = pd.concat(parts, ignore_index=True)

    if include_ground_truth:
        gt = load_ground_truth()
        # Assume the ground‑truth file has the same row order as the concatenated
        # feature tables.  If the column is named differently we try both.
        label_col = "label" if "label" in gt.columns else "class" if "class" in gt.columns else None
        if label_col is None:
            raise KeyError("Ground‑truth file does not contain a 'label' or 'class' column.")
        full_features[label_col] = gt[label_col].values

    if train_test_split:
        from sklearn.model_selection import train_test_split as sk_split
        # stratify on the label column if present
        stratify = full_features[label_col] if include_ground_truth else None
        train_df, test_df = sk_split(
            full_features,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )
        return train_df, test_df
    else:
        return full_features, None

# Simple sanity‑check helper used by the API endpoint
def dataset_summary(df: pd.DataFrame) -> dict:
    """Return a concise summary of a DataFrame.

    Parameters
    ----------
    df: pandas.DataFrame
        The dataset to summarise.

    Returns
    -------
    dict
        ``{"rows": int, "columns": int, "label_counts": dict}``
    """
    rows, cols = df.shape
    summary = {"rows": rows, "columns": cols}
    # If a label column exists, include class distribution
    label_cols = [c for c in ["label", "class"] if c in df.columns]
    if label_cols:
        counts = df[label_cols[0]].value_counts().to_dict()
        summary["label_counts"] = counts
    return summary
