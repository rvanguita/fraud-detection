"""Tests for data loading, schema validation, deduplication, splits, and FeatureEngineer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from fraud_detection.config import RAW_FEATURE_COLS, TARGET_COL
from fraud_detection.data import (
    deduplicate_dataset,
    load_dataset,
    stratified_split,
    temporal_split,
    validate_schema,
)
from fraud_detection.features import FeatureEngineer, build_preprocessor


def test_validate_schema_rejects_missing_columns(synthetic_transactions):
    bad_df = synthetic_transactions.drop(columns=["V14", "Amount"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_schema(bad_df, require_target=True)


def test_deduplicate_dataset_removes_exact_duplicates(synthetic_transactions):
    dedup_df, stats = deduplicate_dataset(synthetic_transactions)
    assert stats["original_rows"] == 605
    assert stats["deduplicated_rows"] == 600
    assert stats["duplicates_removed"] == 5
    assert stats["fraud_duplicates_removed"] == 2
    assert stats["non_fraud_duplicates_removed"] == 3
    assert dedup_df.duplicated().sum() == 0


def test_stratified_split_preserves_prevalence_without_leakage(synthetic_transactions):
    dedup_df, _ = deduplicate_dataset(synthetic_transactions)
    X_train, X_test, y_train, y_test = stratified_split(dedup_df, test_size=0.2, random_state=42)

    assert list(X_train.columns) == RAW_FEATURE_COLS
    assert list(X_test.columns) == RAW_FEATURE_COLS
    assert len(X_train) == 480
    assert len(X_test) == 120
    assert y_train.sum() == 24
    assert y_test.sum() == 6

    # Ensure zero exact overlap between train and test rows
    merged = pd.merge(X_train, X_test, on=RAW_FEATURE_COLS, how="inner")
    assert len(merged) == 0


def test_temporal_split_enforces_chronological_order(synthetic_transactions):
    dedup_df, _ = deduplicate_dataset(synthetic_transactions)
    X_train, X_test, y_train, y_test = temporal_split(dedup_df, test_size=0.2)

    assert len(X_train) + len(X_test) == len(dedup_df)
    assert X_train["Time"].max() <= X_test["Time"].min()
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)


def test_load_dataset_parquet_and_csv_roundtrip(synthetic_transactions, tmp_path):
    pq_path = tmp_path / "sample.parquet"
    csv_path = tmp_path / "sample.csv"
    synthetic_transactions.to_parquet(pq_path, index=False)
    synthetic_transactions.drop(columns=[TARGET_COL]).to_csv(csv_path, index=False)

    df_pq = load_dataset(pq_path, require_target=True)
    df_csv = load_dataset(csv_path, require_target=False)
    assert len(df_pq) == len(synthetic_transactions)
    assert TARGET_COL not in df_csv.columns


def test_feature_engineer_output_shape_bounds_and_clone(synthetic_transactions):
    X = synthetic_transactions[RAW_FEATURE_COLS].copy()
    X.loc[0, "Amount"] = -5.0  # negative amount should be safely clipped before log1p

    fe = FeatureEngineer(drop_raw_time_amount=True)
    transformed = fe.fit_transform(X)

    assert isinstance(transformed, pd.DataFrame)
    assert transformed.shape == (len(X), 31)
    assert "Time" not in transformed.columns
    assert "Amount" not in transformed.columns
    assert {"Amount_log", "Hour_sin", "Hour_cos"}.issubset(transformed.columns)
    assert np.isfinite(transformed.to_numpy()).all()
    assert transformed["Amount_log"].iloc[0] == pytest.approx(0.0)
    assert transformed["Hour_sin"].between(-1.0, 1.0).all()
    assert transformed["Hour_cos"].between(-1.0, 1.0).all()
    assert list(fe.get_feature_names_out()) == list(transformed.columns)

    # Confirm sklearn clone compatibility and preprocessor pandas output
    pre = clone(build_preprocessor(scale_numeric=True, include_poly=True))
    out = pre.fit_transform(X)
    assert isinstance(out, pd.DataFrame)
    assert out.shape[0] == len(X)
    assert out.shape[1] > 31
