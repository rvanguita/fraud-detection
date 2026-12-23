"""Tests for imbalanced binary evaluation metrics, CV cloning, and threshold tuning."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraud_detection.data import deduplicate_dataset, stratified_split
from fraud_detection.evaluation import ClassificationEvaluator
from fraud_detection.features import build_preprocessor


def test_binary_metrics_report_fraud_class_not_weighted_average():
    # 998 non-fraud, 2 fraud; all-zero predictor must have Fraud Precision/Recall/F1 == 0.0
    y_true = np.array([0] * 998 + [1, 1])
    y_pred = np.zeros_like(y_true)
    y_proba = np.full(len(y_true), 0.002, dtype=float)

    metrics = ClassificationEvaluator.calculate_metrics(y_true, y_pred, y_proba)

    assert metrics["Precision"] == 0.0
    assert metrics["Recall"] == 0.0
    assert metrics["F1 Score"] == 0.0
    assert 0.0 < metrics["Log Loss"] < 0.1  # Must NOT be multiplied by 100
    assert "PR AUC" in metrics
    assert "Brier Score" in metrics


def test_optimal_threshold_improves_f1_over_misaligned_threshold():
    y_true = np.array([0] * 90 + [1] * 10)
    # Fraud probabilities cluster around 0.25..0.40, non-fraud around 0.01..0.10
    y_proba = np.concatenate(
        [
            np.linspace(0.01, 0.10, 90),
            np.linspace(0.25, 0.40, 10),
        ]
    )

    default_metrics = ClassificationEvaluator.evaluate_predictions(y_true, y_proba, threshold=0.5)
    assert default_metrics["Recall"] == 0.0
    assert default_metrics["F1 Score"] == 0.0

    opt = ClassificationEvaluator.find_optimal_threshold(y_true, y_proba, metric="f1")
    assert 0.10 < opt["threshold"] <= 0.25
    assert opt["f1"] == pytest.approx(1.0)
    assert opt["recall"] == pytest.approx(1.0)
    assert opt["precision"] == pytest.approx(1.0)


def test_cross_validate_clones_model_and_produces_aligned_oof(synthetic_transactions):
    dedup_df, _ = deduplicate_dataset(synthetic_transactions)
    X_train, X_test, y_train, y_test = stratified_split(dedup_df, test_size=0.2, random_state=42)

    pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)),
        ]
    )
    evaluator = ClassificationEvaluator(pipe)
    cv_res = evaluator.cross_validate(X_train, y_train, n_splits=3)

    assert len(cv_res.oof_proba) == len(y_train)
    assert len(cv_res.fold_metrics_df) == 3
    assert cv_res.fold_mean_metrics["PR AUC"] > 0.7
    # Original pipeline must remain unfitted because folds use clone()
    assert not hasattr(pipe.named_steps["model"], "coef_")

    # Holdout evaluation after explicit fit
    pipe.fit(X_train, y_train)
    holdout_metrics, preds, proba = evaluator.evaluate_holdout(X_test, y_test, threshold=0.5)
    assert len(preds) == len(y_test)
    assert len(proba) == len(y_test)
    assert holdout_metrics["PR AUC"] > 0.7

    tradeoffs = ClassificationEvaluator.threshold_tradeoff_table(y_train, cv_res.oof_proba)
    assert len(tradeoffs) >= 2
    assert "Operating Point" in tradeoffs.columns
