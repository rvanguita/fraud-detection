"""End-to-end training, benchmarking, calibration, export, and inference pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import catboost as cb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraud_detection.config import (
    CLASS_LABELS,
    CUSTOM_PALETTE,
    DEFAULT_DATA_PATH,
    DEFAULT_FIGURES_DIR,
    DEFAULT_MODELS_DIR,
    METADATA_FILENAME,
    MODEL_FILENAME,
    RANDOM_STATE,
    RAW_FEATURE_COLS,
    TARGET_COL,
    TOP_CORRELATED_FEATURES,
)
from fraud_detection.data import (
    deduplicate_dataset,
    load_dataset,
    stratified_split,
    temporal_split,
    validate_schema,
)
from fraud_detection.evaluation import (
    ClassificationEvaluator,
    ClassificationPlotter,
    _predict_positive_proba,
)
from fraud_detection.explainability import ShapPlot
from fraud_detection.features import build_preprocessing_steps, build_preprocessor
from fraud_detection.tuner import ClassificationHyperTuner
from fraud_detection.visualization import DataVisualizer, plot_model_comparison


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if np.isnan(val) else val
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    return obj


def _build_baseline_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [
                *build_preprocessing_steps(scale_numeric=True),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                *build_preprocessing_steps(scale_numeric=False),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=16,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "XGBoost (Default)": Pipeline(
            [
                *build_preprocessing_steps(scale_numeric=False),
                (
                    "model",
                    xgb.XGBClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=6,
                        tree_method="hist",
                        eval_metric="aucpr",
                        n_jobs=-1,
                        random_state=random_state,
                        verbosity=0,
                    ),
                ),
            ]
        ),
        "LightGBM (Default)": Pipeline(
            [
                *build_preprocessing_steps(scale_numeric=False),
                (
                    "model",
                    lgb.LGBMClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        objective="binary",
                        n_jobs=-1,
                        random_state=random_state,
                        verbose=-1,
                    ),
                ),
            ]
        ),
        "CatBoost (Default)": Pipeline(
            [
                *build_preprocessing_steps(scale_numeric=False),
                (
                    "model",
                    cb.CatBoostClassifier(
                        iterations=500,
                        learning_rate=0.05,
                        depth=6,
                        loss_function="Logloss",
                        eval_metric="PRAUC",
                        thread_count=-1,
                        random_seed=random_state,
                        verbose=0,
                        allow_writing_files=False,
                    ),
                ),
            ]
        ),
    }


def generate_eda_figures(
    df_dedup: pd.DataFrame,
    figures_dir: Path,
    show: bool = False,
) -> dict[str, str]:
    """Generate and save core EDA figures for README and reporting."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    df_eda = df_dedup.copy()
    df_eda["Class_label"] = df_eda[TARGET_COL].map(CLASS_LABELS)
    df_eda["Amount_log"] = np.log1p(np.clip(df_eda["Amount"], 0.0, None))
    df_eda["Hour"] = (df_eda["Time"] / 3600.0) % 24.0

    class_path = figures_dir / "class_distribution.png"
    DataVisualizer(
        dataframe=df_eda,
        figsize=(6.5, 4.8),
        title="Credit Card Transaction Class Distribution (Deduplicated)",
    ).plot_categorical_distribution(
        category_col="Class_label",
        palette=CUSTOM_PALETTE,
        save_path=class_path,
        show=show,
    )

    time_amount_path = figures_dir / "time_amount_distribution.png"
    DataVisualizer(
        dataframe=df_eda,
        figsize=(12.5, 4.6),
        title="Transaction Hour & Log-Amount Density by Class",
    ).plot_feature_histograms(
        feature_cols=["Hour", "Amount_log"],
        group_col="Class_label",
        palette=CUSTOM_PALETTE,
        kde=True,
        stat="density",
        common_norm=False,
        max_cols=2,
        save_path=time_amount_path,
        show=show,
    )

    top_feat_path = figures_dir / "top_features_distribution.png"
    DataVisualizer(
        dataframe=df_eda,
        figsize=(14, 9.5),
        title="Top Class-Correlated PCA Features (Fraud vs. Non-Fraud)",
    ).plot_feature_boxplots(
        feature_cols=TOP_CORRELATED_FEATURES,
        group_col="Class_label",
        palette=CUSTOM_PALETTE,
        max_cols=3,
        save_path=top_feat_path,
        show=show,
    )

    return {
        "class_distribution": str(class_path),
        "time_amount_distribution": str(time_amount_path),
        "top_features_distribution": str(top_feat_path),
    }


def train_pipeline(
    data_path: Path | str = DEFAULT_DATA_PATH,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    n_trials: int = 20,
    cv_splits: int = 5,
    tuning_cv_splits: int = 3,
    skip_tuning: bool = False,
    random_state: int = RANDOM_STATE,
    show_plots: bool = False,
) -> dict[str, Any]:
    """Run the full leak-free training, benchmarking, tuning, and export pipeline."""
    models_path = Path(models_dir)
    figures_path = Path(figures_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    print(f"[1/8] Loading & deduplicating dataset from {data_path}...")
    df_raw = load_dataset(data_path, require_target=True)
    df_dedup, dedup_stats = deduplicate_dataset(df_raw)
    print(
        f"      Rows: {dedup_stats['original_rows']:,} -> {dedup_stats['deduplicated_rows']:,} "
        f"(removed {dedup_stats['duplicates_removed']:,} exact duplicates, "
        f"including {dedup_stats['fraud_duplicates_removed']} fraud duplicates)"
    )

    print("[2/8] Generating EDA visuals and creating Stratified & Temporal splits...")
    eda_figures = generate_eda_figures(df_dedup, figures_path, show=show_plots)
    X_train, X_test, y_train, y_test = stratified_split(
        df_dedup, test_size=0.2, random_state=random_state
    )
    X_temp_train, X_temp_test, y_temp_train, y_temp_test = temporal_split(
        df_dedup, test_size=0.2
    )

    print(f"[3/8] Benchmarking baseline models ({cv_splits}-fold Stratified CV)...")
    benchmark_rows: list[dict[str, Any]] = []
    candidate_pipelines: dict[str, Pipeline | ImbPipeline] = {}
    candidate_cv_results: dict[str, Any] = {}

    for name, pipe in _build_baseline_models(random_state=random_state).items():
        cv_res = ClassificationEvaluator(pipe).cross_validate(
            X_train, y_train, n_splits=cv_splits, random_state=random_state
        )
        benchmark_rows.append({"Model": name, **cv_res.fold_mean_metrics})
        candidate_pipelines[name] = pipe
        candidate_cv_results[name] = cv_res
        print(
            f"      {name:<22} | PR-AUC={cv_res.fold_mean_metrics['PR AUC']:.4f} "
            f"| ROC-AUC={cv_res.fold_mean_metrics['ROC AUC']:.4f} "
            f"| F1={cv_res.fold_mean_metrics['F1 Score']:.4f}"
        )

    tuning_summaries: dict[str, dict[str, Any]] = {}
    if not skip_tuning and n_trials > 0:
        print(
            f"[4/8] Running Optuna PR-AUC hyperparameter tuning "
            f"({n_trials} trials x {tuning_cv_splits}-fold CV per GBDT)..."
        )
        gbdt_labels = {
            "xgb": "XGBoost (Tuned)",
            "lgb": "LightGBM (Tuned)",
            "cat": "CatBoost (Tuned)",
        }
        for key, label in gbdt_labels.items():
            tuner = ClassificationHyperTuner(
                X_train=X_train,
                y_train=y_train,
                model_name=key,
                n_trials=n_trials,
                cv_splits=tuning_cv_splits,
                scoring="average_precision",
                preprocessor=build_preprocessor(scale_numeric=False),
                use_smote=False,
                random_state=random_state,
            )
            result = tuner.run_optimization()
            tuned_pipe = tuner.build_pipeline(result.study.best_params)
            cv_res = ClassificationEvaluator(tuned_pipe).cross_validate(
                X_train, y_train, n_splits=cv_splits, random_state=random_state
            )
            benchmark_rows.append({"Model": label, **cv_res.fold_mean_metrics})
            candidate_pipelines[label] = tuned_pipe
            candidate_cv_results[label] = cv_res
            tuning_summaries[label] = {
                "optuna_inner_cv_pr_auc": round(result.best_score, 4),
                "outer_5fold_cv_pr_auc": cv_res.fold_mean_metrics["PR AUC"],
                "best_params": result.best_params,
            }
            print(
                f"      {label:<22} | PR-AUC={cv_res.fold_mean_metrics['PR AUC']:.4f} "
                f"| ROC-AUC={cv_res.fold_mean_metrics['ROC AUC']:.4f} "
                f"| F1={cv_res.fold_mean_metrics['F1 Score']:.4f}"
            )
    else:
        print("[4/8] Skipping Optuna tuning (--skip-tuning set).")

    benchmark_df = (
        pd.DataFrame(benchmark_rows)
        .sort_values("PR AUC", ascending=False)
        .reset_index(drop=True)
    )
    best_model_name = str(benchmark_df.iloc[0]["Model"])
    best_base_pipeline = candidate_pipelines[best_model_name]
    best_cv_result = candidate_cv_results[best_model_name]

    model_comp_path = figures_path / "model_comparison.png"
    plot_model_comparison(benchmark_df, save_path=model_comp_path, show=show_plots)

    print(f"[5/8] Comparing SMOTE vs. cost-sensitive learning on '{best_model_name}'...")
    smote_steps = [
        *[(name, clone(step)) for name, step in best_base_pipeline.steps[:-1]],
        ("smote", SMOTE(sampling_strategy=0.1, random_state=random_state)),
        ("model", clone(best_base_pipeline.steps[-1][1])),
    ]
    smote_pipeline = ImbPipeline(smote_steps)
    smote_cv = ClassificationEvaluator(smote_pipeline).cross_validate(
        X_train, y_train, n_splits=cv_splits, random_state=random_state
    )
    smote_comparison = {
        "without_smote": best_cv_result.fold_mean_metrics,
        "with_smote_0_1": smote_cv.fold_mean_metrics,
    }
    if smote_cv.fold_mean_metrics["PR AUC"] > best_cv_result.fold_mean_metrics["PR AUC"] + 0.002:
        selected_pipeline = smote_pipeline
        selected_cv = smote_cv
        used_smote = True
    else:
        selected_pipeline = best_base_pipeline
        selected_cv = best_cv_result
        used_smote = False
    print(
        f"      Without SMOTE PR-AUC={best_cv_result.fold_mean_metrics['PR AUC']:.4f} vs "
        f"With SMOTE PR-AUC={smote_cv.fold_mean_metrics['PR AUC']:.4f} "
        f"-> selected {'SMOTE' if used_smote else 'cost-sensitive (no SMOTE)'}"
    )

    print("[6/8] Evaluating probability calibration (Uncalibrated vs. Sigmoid vs. Isotonic)...")
    calibration_results: dict[str, dict[str, float]] = {
        "uncalibrated": selected_cv.oof_metrics,
    }
    final_pipeline = clone(selected_pipeline)
    final_cv = selected_cv
    calibration_method = "none"

    for method in ("sigmoid", "isotonic"):
        cal_steps = [(name, clone(step)) for name, step in selected_pipeline.steps[:-1]]
        base_est = clone(selected_pipeline.steps[-1][1])
        cal_est = CalibratedClassifierCV(estimator=base_est, method=method, cv=3)
        cal_steps.append(("model", cal_est))
        cal_pipe = ImbPipeline(cal_steps) if used_smote else Pipeline(cal_steps)
        cal_cv = ClassificationEvaluator(cal_pipe).cross_validate(
            X_train, y_train, n_splits=cv_splits, random_state=random_state
        )
        calibration_results[method] = cal_cv.oof_metrics
        print(
            f"      Calibration={method:<10} | PR-AUC={cal_cv.oof_metrics['PR AUC']:.4f} "
            f"| LogLoss={cal_cv.oof_metrics['Log Loss']:.4f} "
            f"| Brier={cal_cv.oof_metrics['Brier Score']:.4f}"
        )

        # Adopt calibration only if it improves Brier Score & Log Loss without materially hurting PR-AUC
        if (
            cal_cv.oof_metrics["Brier Score"] < final_cv.oof_metrics["Brier Score"]
            and cal_cv.oof_metrics["Log Loss"] < final_cv.oof_metrics["Log Loss"]
            and cal_cv.oof_metrics["PR AUC"] >= selected_cv.oof_metrics["PR AUC"] - 0.005
        ):
            final_pipeline = cal_pipe
            final_cv = cal_cv
            calibration_method = method

    print(f"      Selected calibration: {calibration_method}")

    print("[7/8] Optimizing threshold on OOF predictions & evaluating Holdout + Temporal splits...")
    opt_threshold_info = ClassificationEvaluator.find_optimal_threshold(
        final_cv.y_true, final_cv.oof_proba, metric="f1"
    )
    optimal_threshold = float(opt_threshold_info["threshold"])
    oof_tradeoff_df = ClassificationEvaluator.threshold_tradeoff_table(
        final_cv.y_true, final_cv.oof_proba
    )

    # Fit final pipeline on full stratified X_train and evaluate untouched X_test
    final_pipeline.fit(X_train, y_train)
    evaluator = ClassificationEvaluator(final_pipeline)
    holdout_default_metrics, _, holdout_proba = evaluator.evaluate_holdout(
        X_test, y_test, threshold=0.5
    )
    holdout_opt_metrics, holdout_pred_opt, _ = evaluator.evaluate_holdout(
        X_test, y_test, threshold=optimal_threshold
    )
    holdout_tradeoff_df = ClassificationEvaluator.threshold_tradeoff_table(
        y_test, holdout_proba
    )

    # Temporal validation: train a fresh clone strictly on the first 80% in time, evaluate on last 20%
    temporal_model = clone(final_pipeline)
    temporal_model.fit(X_temp_train, y_temp_train)
    temporal_proba = _predict_positive_proba(temporal_model, X_temp_test)
    temporal_default_metrics = ClassificationEvaluator.evaluate_predictions(
        y_temp_test, temporal_proba, threshold=0.5
    )
    temporal_opt_metrics = ClassificationEvaluator.evaluate_predictions(
        y_temp_test, temporal_proba, threshold=optimal_threshold
    )

    print(
        f"      Holdout (thr={optimal_threshold:.4f}) | PR-AUC={holdout_opt_metrics['PR AUC']:.4f} "
        f"| ROC-AUC={holdout_opt_metrics['ROC AUC']:.4f} "
        f"| Precision={holdout_opt_metrics['Precision']:.4f} "
        f"| Recall={holdout_opt_metrics['Recall']:.4f} "
        f"| F1={holdout_opt_metrics['F1 Score']:.4f}"
    )
    print(
        f"      Temporal (thr={optimal_threshold:.4f}) | PR-AUC={temporal_opt_metrics['PR AUC']:.4f} "
        f"| ROC-AUC={temporal_opt_metrics['ROC AUC']:.4f} "
        f"| Precision={temporal_opt_metrics['Precision']:.4f} "
        f"| Recall={temporal_opt_metrics['Recall']:.4f} "
        f"| F1={temporal_opt_metrics['F1 Score']:.4f}"
    )

    print("[8/8] Generating evaluation & SHAP charts and exporting production artifacts...")
    eval_dashboard_path = figures_path / "evaluation_dashboard.png"
    plotter = ClassificationPlotter(
        true_labels=y_test,
        predicted_labels=holdout_pred_opt,
        predicted_probabilities=holdout_proba,
        threshold=optimal_threshold,
    )
    plotter.plot_selected_charts(
        charts=[
            "confusion_matrix",
            "roc_curve",
            "precision_recall_curve",
            "probability_distribution",
            "calibration_curve",
        ],
        save_path=eval_dashboard_path,
        show=show_plots,
    )

    threshold_curve_path = figures_path / "threshold_optimization.png"
    plotter.plot_threshold_optimization(save_path=threshold_curve_path, show=show_plots)

    shap_path = figures_path / "shap_summary.png"
    shap_helper = ShapPlot(
        model=final_pipeline,
        X_sample=X_test,
        y_sample=y_test,
        max_non_fraud=1000,
        random_state=random_state,
    )
    shap_helper.plot_summary(max_display=15, save_path=shap_path, show=show_plots)
    top_shap_df = shap_helper.top_features(top_n=10)

    model_file = models_path / MODEL_FILENAME
    metadata_file = models_path / METADATA_FILENAME
    joblib.dump(final_pipeline, model_file, compress=3)

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(data_path),
            **dedup_stats,
            "dedup_fraud_count": int(df_dedup[TARGET_COL].sum()),
            "dedup_fraud_rate": round(float(df_dedup[TARGET_COL].mean()), 6),
            "stratified_train_rows": len(X_train),
            "stratified_test_rows": len(X_test),
            "stratified_test_frauds": int(y_test.sum()),
            "temporal_train_rows": len(X_temp_train),
            "temporal_test_rows": len(X_temp_test),
            "temporal_test_frauds": int(y_temp_test.sum()),
        },
        "selected_model": {
            "name": best_model_name,
            "used_smote": used_smote,
            "calibration_method": calibration_method,
            "optimal_threshold": optimal_threshold,
            "oof_threshold_selection": opt_threshold_info,
            "raw_input_features": RAW_FEATURE_COLS,
            "engineered_features": shap_helper.feature_names,
            "params": tuning_summaries.get(best_model_name, {}).get("best_params", {}),
        },
        "cv_benchmark": benchmark_df.to_dict(orient="records"),
        "tuning_summaries": tuning_summaries,
        "smote_comparison": smote_comparison,
        "calibration_comparison": calibration_results,
        "holdout_metrics": {
            "default_threshold_0_5": holdout_default_metrics,
            "optimal_threshold": holdout_opt_metrics,
        },
        "temporal_metrics": {
            "default_threshold_0_5": temporal_default_metrics,
            "optimal_threshold": temporal_opt_metrics,
        },
        "oof_threshold_tradeoffs": oof_tradeoff_df.to_dict(orient="records"),
        "holdout_threshold_tradeoffs": holdout_tradeoff_df.to_dict(orient="records"),
        "top_shap_features": top_shap_df.to_dict(orient="records"),
        "artifacts": {
            "model_path": str(model_file),
            "metadata_path": str(metadata_file),
            "figures": {
                **eda_figures,
                "model_comparison": str(model_comp_path),
                "evaluation_dashboard": str(eval_dashboard_path),
                "threshold_optimization": str(threshold_curve_path),
                "shap_summary": str(shap_path),
            },
        },
    }

    metadata_file.write_text(json.dumps(_to_json_safe(metadata), indent=2), encoding="utf-8")
    print(f"Done! Model saved to {model_file} and metadata to {metadata_file}.")
    return metadata


def load_model_bundle(
    model_path: Path | str = DEFAULT_MODELS_DIR / MODEL_FILENAME,
    metadata_path: Path | str = DEFAULT_MODELS_DIR / METADATA_FILENAME,
) -> tuple[Any, dict[str, Any]]:
    """Load the serialized sklearn/imblearn pipeline and accompanying metadata JSON."""
    m_path = Path(model_path)
    meta_path = Path(metadata_path)
    if not m_path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {m_path}")
    model = joblib.load(m_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return model, metadata


def predict_transactions(
    df: pd.DataFrame,
    model_path: Path | str = DEFAULT_MODELS_DIR / MODEL_FILENAME,
    metadata_path: Path | str = DEFAULT_MODELS_DIR / METADATA_FILENAME,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Score raw credit card transactions and return probabilities + binary alerts."""
    validate_schema(df, require_target=False)
    model, metadata = load_model_bundle(model_path=model_path, metadata_path=metadata_path)
    active_threshold = (
        float(threshold)
        if threshold is not None
        else float(metadata.get("selected_model", {}).get("optimal_threshold", 0.5))
    )
    proba = _predict_positive_proba(model, df[RAW_FEATURE_COLS])
    preds = (proba >= active_threshold).astype(int)

    out = df.copy()
    out["fraud_probability"] = proba
    out["fraud_prediction"] = preds
    out["decision_threshold"] = active_threshold
    return out
