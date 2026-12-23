"""Dataset loading, schema validation, deduplication, and leak-free splitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from fraud_detection.config import (
    DEFAULT_DATA_PATH,
    RANDOM_STATE,
    RAW_FEATURE_COLS,
    TARGET_COL,
)


def validate_schema(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate that required feature columns (and optional target) are present."""
    required = list(RAW_FEATURE_COLS)
    if require_target:
        required.append(TARGET_COL)

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df.empty:
        raise ValueError("Input dataframe is empty.")


def load_dataset(
    path: Path | str = DEFAULT_DATA_PATH,
    require_target: bool = True,
) -> pd.DataFrame:
    """Load credit card transactions from Parquet or CSV and validate schema."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(file_path)
    elif suffix == ".csv":
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Use .parquet or .csv.")

    validate_schema(df, require_target=require_target)
    return df


def deduplicate_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove exact duplicate rows to prevent exact-match leakage across splits."""
    original_rows = len(df)
    dup_mask = df.duplicated(keep="first")
    duplicates_removed = int(dup_mask.sum())

    fraud_duplicates_removed = 0
    non_fraud_duplicates_removed = 0
    if TARGET_COL in df.columns and duplicates_removed > 0:
        fraud_duplicates_removed = int((df.loc[dup_mask, TARGET_COL] == 1).sum())
        non_fraud_duplicates_removed = int((df.loc[dup_mask, TARGET_COL] == 0).sum())

    dedup_df = df.loc[~dup_mask].reset_index(drop=True).copy()
    stats = {
        "original_rows": original_rows,
        "deduplicated_rows": len(dedup_df),
        "duplicates_removed": duplicates_removed,
        "fraud_duplicates_removed": fraud_duplicates_removed,
        "non_fraud_duplicates_removed": non_fraud_duplicates_removed,
    }
    return dedup_df, stats


def stratified_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified train/test split using raw transaction features."""
    validate_schema(df, require_target=True)
    X = df[RAW_FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(int).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def temporal_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a chronological train/test split ordered by transaction Time."""
    validate_schema(df, require_target=True)
    ordered = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    split_idx = int(len(ordered) * (1.0 - test_size))
    train_df = ordered.iloc[:split_idx]
    test_df = ordered.iloc[split_idx:]

    return (
        train_df[RAW_FEATURE_COLS].reset_index(drop=True),
        test_df[RAW_FEATURE_COLS].reset_index(drop=True),
        train_df[TARGET_COL].astype(int).reset_index(drop=True),
        test_df[TARGET_COL].astype(int).reset_index(drop=True),
    )
