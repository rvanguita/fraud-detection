"""Leak-free scikit-learn feature engineering and preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, RobustScaler

from fraud_detection.config import (
    PCA_FEATURE_COLS,
    RAW_FEATURE_COLS,
    TOP_CORRELATED_FEATURES,
)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless, leak-free domain feature transformer for raw transactions.

    Transforms raw ``Time`` and ``Amount`` alongside anonymized PCA features
    ``V1``..``V28`` into:
      - ``Amount_log`` = ``log1p(clip(Amount, 0, inf))``
      - ``Hour_sin``, ``Hour_cos`` = cyclic 24-hour encodings derived from ``Time``
    """

    def __init__(self, drop_raw_time_amount: bool = True):
        self.drop_raw_time_amount = drop_raw_time_amount

    def _to_dataframe(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            missing = [col for col in RAW_FEATURE_COLS if col not in X.columns]
            if missing:
                raise ValueError(f"FeatureEngineer missing required columns: {missing}")
            return X[RAW_FEATURE_COLS].copy()

        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != len(RAW_FEATURE_COLS):
            raise ValueError(
                f"Expected 2D input with {len(RAW_FEATURE_COLS)} columns, got shape {arr.shape}."
            )
        return pd.DataFrame(arr, columns=RAW_FEATURE_COLS)

    def fit(self, X: pd.DataFrame | np.ndarray, y=None) -> FeatureEngineer:
        df = self._to_dataframe(X)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        if self.drop_raw_time_amount:
            self._output_features_ = [*PCA_FEATURE_COLS, "Amount_log", "Hour_sin", "Hour_cos"]
        else:
            self._output_features_ = [
                "Time",
                *PCA_FEATURE_COLS,
                "Amount",
                "Amount_log",
                "Hour_sin",
                "Hour_cos",
            ]
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        df = self._to_dataframe(X)
        amount = np.clip(df["Amount"].to_numpy(dtype=float), 0.0, None)
        hour = (df["Time"].to_numpy(dtype=float) / 3600.0) % 24.0
        angle = 2.0 * np.pi * hour / 24.0

        data: dict[str, np.ndarray] = {}
        if not self.drop_raw_time_amount:
            data["Time"] = df["Time"].to_numpy(dtype=float)
        for col in PCA_FEATURE_COLS:
            data[col] = df[col].to_numpy(dtype=float)
        if not self.drop_raw_time_amount:
            data["Amount"] = df["Amount"].to_numpy(dtype=float)

        data["Amount_log"] = np.log1p(amount)
        data["Hour_sin"] = np.sin(angle)
        data["Hour_cos"] = np.cos(angle)

        return pd.DataFrame(data, index=df.index)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if hasattr(self, "_output_features_"):
            return np.asarray(self._output_features_, dtype=object)
        if self.drop_raw_time_amount:
            cols = [*PCA_FEATURE_COLS, "Amount_log", "Hour_sin", "Hour_cos"]
        else:
            cols = ["Time", *PCA_FEATURE_COLS, "Amount", "Amount_log", "Hour_sin", "Hour_cos"]
        return np.asarray(cols, dtype=object)


def build_preprocessing_steps(
    scale_numeric: bool = False,
    include_poly: bool = False,
    poly_features: list[str] | None = None,
    drop_raw_time_amount: bool = True,
) -> list[tuple[str, object]]:
    """Build flat leak-free preprocessing steps compatible with sklearn and imblearn pipelines."""
    steps: list[tuple[str, object]] = [
        ("features", FeatureEngineer(drop_raw_time_amount=drop_raw_time_amount)),
    ]

    if include_poly:
        selected = list(poly_features or TOP_CORRELATED_FEATURES)
        poly_ct = ColumnTransformer(
            transformers=[
                (
                    "poly",
                    PolynomialFeatures(degree=2, include_bias=False),
                    selected,
                )
            ],
            remainder="passthrough",
            verbose_feature_names_out=False,
        )
        poly_ct.set_output(transform="pandas")
        steps.append(("poly_interactions", poly_ct))

    if scale_numeric:
        scaler = RobustScaler()
        scaler.set_output(transform="pandas")
        steps.append(("scaler", scaler))

    return steps


def build_preprocessor(
    scale_numeric: bool = False,
    include_poly: bool = False,
    poly_features: list[str] | None = None,
    drop_raw_time_amount: bool = True,
) -> Pipeline:
    """Build a leak-free sklearn preprocessing pipeline preserving DataFrame outputs."""
    steps = build_preprocessing_steps(
        scale_numeric=scale_numeric,
        include_poly=include_poly,
        poly_features=poly_features,
        drop_raw_time_amount=drop_raw_time_amount,
    )
    preprocessor = Pipeline(steps)
    preprocessor.set_output(transform="pandas")
    return preprocessor
