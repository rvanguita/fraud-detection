"""Command-line interface for training, evaluating, and scoring fraud detection models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

from fraud_detection.config import (
    DEFAULT_DATA_PATH,
    DEFAULT_FIGURES_DIR,
    DEFAULT_MODELS_DIR,
    METADATA_FILENAME,
    MODEL_FILENAME,
    RANDOM_STATE,
)


def _cmd_train(args: argparse.Namespace) -> None:
    matplotlib.use("Agg")
    from fraud_detection.pipeline import train_pipeline

    metadata = train_pipeline(
        data_path=args.data,
        models_dir=args.output_dir,
        figures_dir=args.figures_dir,
        n_trials=args.n_trials,
        cv_splits=args.cv_splits,
        tuning_cv_splits=args.tuning_cv_splits,
        skip_tuning=args.skip_tuning,
        random_state=args.random_state,
        show_plots=False,
    )
    summary = {
        "selected_model": metadata["selected_model"]["name"],
        "used_smote": metadata["selected_model"]["used_smote"],
        "calibration_method": metadata["selected_model"]["calibration_method"],
        "optimal_threshold": metadata["selected_model"]["optimal_threshold"],
        "holdout_optimal": metadata["holdout_metrics"]["optimal_threshold"],
        "temporal_optimal": metadata["temporal_metrics"]["optimal_threshold"],
    }
    print("\n=== Training Summary ===")
    print(json.dumps(summary, indent=2))


def _cmd_evaluate(args: argparse.Namespace) -> None:
    from fraud_detection.data import deduplicate_dataset, load_dataset, stratified_split
    from fraud_detection.evaluation import ClassificationEvaluator
    from fraud_detection.pipeline import load_model_bundle

    model, metadata = load_model_bundle(model_path=args.model, metadata_path=args.metadata)
    df = load_dataset(args.data, require_target=True)
    df_dedup, _ = deduplicate_dataset(df)

    if args.full_dataset:
        X_eval = df_dedup.drop(columns=["Class"])
        y_eval = df_dedup["Class"]
        split_label = "full deduplicated dataset"
    else:
        _, X_eval, _, y_eval = stratified_split(df_dedup, test_size=0.2, random_state=RANDOM_STATE)
        split_label = "stratified 20% holdout split"

    opt_thr = (
        float(args.threshold)
        if args.threshold is not None
        else float(metadata.get("selected_model", {}).get("optimal_threshold", 0.5))
    )
    evaluator = ClassificationEvaluator(model)
    default_metrics, _, _ = evaluator.evaluate_holdout(X_eval, y_eval, threshold=0.5)
    opt_metrics, _, _ = evaluator.evaluate_holdout(X_eval, y_eval, threshold=opt_thr)

    print(f"=== Evaluation on {split_label} ({len(X_eval):,} rows, {int(y_eval.sum())} frauds) ===")
    print(
        json.dumps(
            {
                "default_threshold_0_5": default_metrics,
                f"selected_threshold_{opt_thr:.4f}": opt_metrics,
            },
            indent=2,
        )
    )


def _cmd_predict(args: argparse.Namespace) -> None:
    from fraud_detection.data import load_dataset
    from fraud_detection.pipeline import predict_transactions

    df_in = load_dataset(args.input, require_target=False)
    df_out = predict_transactions(
        df_in,
        model_path=args.model,
        metadata_path=args.metadata,
        threshold=args.threshold,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".parquet":
        df_out.to_parquet(out_path, index=False)
    elif out_path.suffix.lower() == ".csv":
        df_out.to_csv(out_path, index=False)
    else:
        raise ValueError("Output path must end with .parquet or .csv")

    flagged = int(df_out["fraud_prediction"].sum())
    rate = float(df_out["fraud_prediction"].mean()) * 100.0
    print(
        f"Scored {len(df_out):,} transactions -> {flagged:,} flagged as fraud ({rate:.3f}%). "
        f"Saved predictions to {out_path}."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fraud-detection",
        description="Credit Card Fraud Detection training, evaluation, and inference CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Run full benchmark, Optuna tuning, and model export.")
    p_train.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    p_train.add_argument("--output-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p_train.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    p_train.add_argument("--n-trials", type=int, default=20)
    p_train.add_argument("--cv-splits", type=int, default=5)
    p_train.add_argument("--tuning-cv-splits", type=int, default=3)
    p_train.add_argument("--skip-tuning", action="store_true")
    p_train.add_argument("--random-state", type=int, default=RANDOM_STATE)
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate a saved model artifact.")
    p_eval.add_argument("--model", type=Path, default=DEFAULT_MODELS_DIR / MODEL_FILENAME)
    p_eval.add_argument("--metadata", type=Path, default=DEFAULT_MODELS_DIR / METADATA_FILENAME)
    p_eval.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    p_eval.add_argument("--threshold", type=float, default=None)
    p_eval.add_argument("--full-dataset", action="store_true")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_pred = sub.add_parser("predict", help="Score raw transactions using the saved model.")
    p_pred.add_argument("--input", type=Path, required=True)
    p_pred.add_argument("--output", type=Path, required=True)
    p_pred.add_argument("--model", type=Path, default=DEFAULT_MODELS_DIR / MODEL_FILENAME)
    p_pred.add_argument("--metadata", type=Path, default=DEFAULT_MODELS_DIR / METADATA_FILENAME)
    p_pred.add_argument("--threshold", type=float, default=None)
    p_pred.set_defaults(func=_cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
