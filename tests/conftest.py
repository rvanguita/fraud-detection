"""Shared synthetic dataset fixtures matching the Credit Card Fraud schema."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import PCA_FEATURE_COLS, TARGET_COL


@pytest.fixture
def synthetic_transactions() -> pd.DataFrame:
    """Create a realistic 600-row imbalanced transaction dataset with signal + exact duplicates."""
    rng = np.random.default_rng(42)
    n_non_fraud = 570
    n_fraud = 30
    n_total = n_non_fraud + n_fraud

    y = np.concatenate([np.zeros(n_non_fraud, dtype=int), np.ones(n_fraud, dtype=int)])
    order = rng.permutation(n_total)
    y = y[order]

    data: dict[str, np.ndarray] = {
        "Time": np.sort(rng.uniform(0.0, 172_792.0, size=n_total)),
    }
    for col in PCA_FEATURE_COLS:
        data[col] = rng.normal(0.0, 1.0, size=n_total)

    # Inject clear fraud signal into key PCA components matching real dataset behavior
    data["V14"] = data["V14"] - 3.2 * y
    data["V17"] = data["V17"] - 3.5 * y
    data["V12"] = data["V12"] - 2.6 * y
    data["V4"] = data["V4"] + 2.2 * y
    data["Amount"] = np.exp(rng.normal(3.0, 1.1, size=n_total))
    data[TARGET_COL] = y

    df = pd.DataFrame(data)
    # Append 5 exact duplicates (3 non-fraud, 2 fraud)
    dup_non_fraud = df[df[TARGET_COL] == 0].iloc[:3]
    dup_fraud = df[df[TARGET_COL] == 1].iloc[:2]
    return pd.concat([df, dup_non_fraud, dup_fraud], ignore_index=True)
