"""Integration tests for end-to-end training, SHAP explainability, export, and CLI."""

from __future__ import annotations

import json

import matplotlib
import pandas as pd

from fraud_detection.cli import main as cli_main
from fraud_detection.config import METADATA_FILENAME, MODEL_FILENAME, RAW_FEATURE_COLS
from fraud_detection.explainability import ShapPlot
from fraud_detection.pipeline import (
    load_model_bundle,
    predict_transactions,
    train_pipeline,
)

matplotlib.use("Agg")


def test_end_to_end_pipeline_shap_and_cli_roundtrip(synthetic_transactions, tmp_path):
    data_path = tmp_path / "transactions.parquet"
    models_dir = tmp_path / "models"
    figures_dir = tmp_path / "figures"
    preds_path = tmp_path / "predictions.parquet"

    synthetic_transactions.to_parquet(data_path, index=False)

    metadata = train_pipeline(
        data_path=data_path,
        models_dir=models_dir,
        figures_dir=figures_dir,
        n_trials=0,
        cv_splits=2,
        skip_tuning=True,
        random_state=42,
        show_plots=False,
    )

    model_file = models_dir / MODEL_FILENAME
    metadata_file = models_dir / METADATA_FILENAME
    assert model_file.exists()
    assert metadata_file.exists()

    # Verify all generated figures exist and are non-empty
    for fig_path_str in metadata["artifacts"]["figures"].values():
        fig_file = tmp_path / "figures" / fig_path_str.split("/")[-1]
        assert fig_file.exists()
        assert fig_file.stat().st_size > 1000

    # Verify metadata JSON loads cleanly
    loaded_meta = json.loads(metadata_file.read_text(encoding="utf-8"))
    assert loaded_meta["dataset"]["duplicates_removed"] == 5
    assert loaded_meta["holdout_metrics"]["optimal_threshold"]["PR AUC"] > 0.7
    assert len(loaded_meta["top_shap_features"]) == 10

    # Verify load & predict on raw 30-column transactions without Class column
    raw_sample = synthetic_transactions[RAW_FEATURE_COLS].iloc[:25].copy()
    scored = predict_transactions(
        raw_sample,
        model_path=model_file,
        metadata_path=metadata_file,
    )
    assert {"fraud_probability", "fraud_prediction", "decision_threshold"}.issubset(scored.columns)
    assert len(scored) == 25
    assert scored["fraud_probability"].between(0.0, 1.0).all()

    # Verify ShapPlot unwrapping works directly on loaded artifact
    model, _ = load_model_bundle(model_path=model_file, metadata_path=metadata_file)
    shap_plot = ShapPlot(model=model, X_sample=raw_sample)
    top_df = shap_plot.top_features(top_n=5)
    assert len(top_df) == 5
    assert (top_df["mean_abs_shap"] >= 0.0).all()

    # Verify CLI predict and evaluate subcommands
    raw_input_path = tmp_path / "raw_input.csv"
    raw_sample.to_csv(raw_input_path, index=False)
    cli_main(
        [
            "predict",
            "--input",
            str(raw_input_path),
            "--output",
            str(preds_path),
            "--model",
            str(model_file),
            "--metadata",
            str(metadata_file),
        ]
    )
    assert preds_path.exists()
    out_df = pd.read_parquet(preds_path)
    assert len(out_df) == 25
    assert "fraud_prediction" in out_df.columns

    cli_main(
        [
            "evaluate",
            "--model",
            str(model_file),
            "--metadata",
            str(metadata_file),
            "--data",
            str(data_path),
        ]
    )
