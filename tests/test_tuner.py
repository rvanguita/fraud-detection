"""Tests for leak-free Optuna hyperparameter tuning across XGBoost, LightGBM, and CatBoost."""

from __future__ import annotations

import pytest

from fraud_detection.data import deduplicate_dataset, stratified_split
from fraud_detection.features import build_preprocessor
from fraud_detection.tuner import ClassificationHyperTuner


@pytest.mark.parametrize("model_name", ["xgb", "lgb", "cat"])
def test_tuner_smoke_all_gbdt_families(synthetic_transactions, model_name):
    dedup_df, _ = deduplicate_dataset(synthetic_transactions)
    X_train, X_test, y_train, _ = stratified_split(dedup_df, test_size=0.2, random_state=42)

    tuner = ClassificationHyperTuner(
        X_train=X_train,
        y_train=y_train,
        model_name=model_name,
        n_trials=2,
        cv_splits=2,
        scoring="average_precision",
        preprocessor=build_preprocessor(scale_numeric=False),
        use_smote=False,
        random_state=42,
    )
    result = tuner.run_optimization()

    assert result.model_name == model_name
    assert 0.0 < result.best_score <= 1.0
    assert result.best_pipeline is not None
    proba = result.best_pipeline.predict_proba(X_test)[:, 1]
    assert proba.shape == (len(X_test),)
    assert (proba >= 0.0).all() and (proba <= 1.0).all()


def test_tuner_supports_smote_inside_cv_pipeline(synthetic_transactions):
    dedup_df, _ = deduplicate_dataset(synthetic_transactions)
    X_train, X_test, y_train, _ = stratified_split(dedup_df, test_size=0.2, random_state=42)

    tuner = ClassificationHyperTuner(
        X_train=X_train,
        y_train=y_train,
        model_name="xgb",
        n_trials=2,
        cv_splits=2,
        preprocessor=build_preprocessor(scale_numeric=False),
        use_smote=True,
        smote_sampling_strategy=0.2,
        random_state=42,
    )
    result = tuner.run_optimization()

    assert "smote" in result.best_pipeline.named_steps
    proba = result.best_pipeline.predict_proba(X_test)[:, 1]
    assert proba.shape == (len(X_test),)


def test_tuner_rejects_unknown_model(synthetic_transactions):
    dedup_df, _ = deduplicate_dataset(synthetic_transactions)
    X_train, _, y_train, _ = stratified_split(dedup_df, test_size=0.2, random_state=42)

    with pytest.raises(ValueError, match="Unsupported model"):
        ClassificationHyperTuner(X_train=X_train, y_train=y_train, model_name="invalid")
