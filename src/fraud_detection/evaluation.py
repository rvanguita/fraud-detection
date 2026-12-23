"""Imbalanced classification metrics, CV evaluation, threshold tuning, and plots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

from fraud_detection.config import CUSTOM_PALETTE, RANDOM_STATE
from fraud_detection.visualization import _finalize_figure


@dataclass
class CVEvaluationResult:
    """Container for out-of-fold and fold-averaged cross-validation results."""

    oof_metrics: dict[str, float]
    fold_mean_metrics: dict[str, float]
    fold_std_metrics: dict[str, float]
    fold_metrics_df: pd.DataFrame
    summary_df: pd.DataFrame
    y_true: np.ndarray
    oof_proba: np.ndarray
    oof_pred: np.ndarray


def _predict_positive_proba(model, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Extract positive-class probability scores from an estimator or pipeline."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] == 2:
            return np.asarray(proba[:, 1], dtype=float)
        return np.asarray(proba, dtype=float)
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-np.clip(scores, -500.0, 500.0)))
    raise ValueError("Model must implement 'predict_proba' or 'decision_function'.")


class ClassificationEvaluator:
    """Evaluator tailored for highly imbalanced binary fraud classification.

    Reports binary positive-class (Fraud = 1) Precision, Recall, and F1 alongside
    PR-AUC (Average Precision), ROC-AUC, MCC, Cohen Kappa, Log Loss, and Brier Score.
    """

    METRIC_KEYS: tuple[str, ...] = (
        "PR AUC",
        "ROC AUC",
        "Precision",
        "Recall",
        "F1 Score",
        "MCC",
        "Cohen Kappa",
        "Log Loss",
        "Brier Score",
    )

    def __init__(self, model=None):
        self.model = model

    @staticmethod
    def _validate_inputs(
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y).ravel().astype(int)
        return X_df, y_arr

    @staticmethod
    def calculate_metrics(
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
    ) -> dict[str, float]:
        """Compute imbalanced-safe binary classification metrics (Fraud = 1)."""
        y_true_arr = np.asarray(y_true).ravel().astype(int)
        y_pred_arr = np.asarray(y_pred).ravel().astype(int)
        y_proba_arr = np.clip(np.asarray(y_proba, dtype=float).ravel(), 1e-15, 1.0 - 1e-15)

        if len(np.unique(y_true_arr)) <= 2:
            pr_auc = average_precision_score(y_true_arr, y_proba_arr)
            roc_auc = roc_auc_score(y_true_arr, y_proba_arr)
            precision = precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)
            recall = recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)
            f1 = f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)
            logloss = log_loss(y_true_arr, y_proba_arr, labels=[0, 1])
            brier = brier_score_loss(y_true_arr, y_proba_arr)
        else:
            pr_auc = float("nan")
            roc_auc = roc_auc_score(y_true_arr, y_proba_arr, multi_class="ovr")
            precision = precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
            recall = recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
            f1 = f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
            logloss = log_loss(y_true_arr, y_proba_arr)
            brier = float("nan")

        raw = {
            "PR AUC": float(pr_auc),
            "ROC AUC": float(roc_auc),
            "Precision": float(precision),
            "Recall": float(recall),
            "F1 Score": float(f1),
            "MCC": float(matthews_corrcoef(y_true_arr, y_pred_arr)),
            "Cohen Kappa": float(cohen_kappa_score(y_true_arr, y_pred_arr)),
            "Log Loss": float(logloss),
            "Brier Score": float(brier),
        }
        return {k: round(v, 4) for k, v in raw.items()}

    @classmethod
    def evaluate_predictions(
        cls,
        y_true: np.ndarray | pd.Series,
        y_proba: np.ndarray,
        threshold: float = 0.5,
    ) -> dict[str, float]:
        """Evaluate probability predictions at a given classification threshold."""
        y_proba_arr = np.asarray(y_proba, dtype=float).ravel()
        y_pred = (y_proba_arr >= threshold).astype(int)
        metrics = cls.calculate_metrics(y_true, y_pred, y_proba_arr)
        metrics["Threshold"] = round(float(threshold), 4)
        metrics["Alert Rate"] = round(float(y_pred.mean()), 6)
        return metrics

    def cross_validate(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        n_splits: int = 5,
        threshold: float = 0.5,
        random_state: int = RANDOM_STATE,
    ) -> CVEvaluationResult:
        """Run leak-free Stratified K-Fold CV, cloning the model per fold."""
        if self.model is None:
            raise ValueError("An estimator or pipeline must be provided to cross_validate.")

        X_df, y_arr = self._validate_inputs(X, y)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

        oof_proba = np.zeros(len(y_arr), dtype=float)
        fold_records: list[dict[str, float]] = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_df, y_arr), start=1):
            X_tr, X_val = X_df.iloc[train_idx], X_df.iloc[val_idx]
            y_tr, y_val = y_arr[train_idx], y_arr[val_idx]

            fold_model = clone(self.model)
            fold_model.fit(X_tr, y_tr)
            val_proba = _predict_positive_proba(fold_model, X_val)
            val_pred = (val_proba >= threshold).astype(int)

            oof_proba[val_idx] = val_proba
            fold_metrics = self.calculate_metrics(y_val, val_pred, val_proba)
            fold_metrics["Fold"] = fold_idx
            fold_records.append(fold_metrics)

        oof_pred = (oof_proba >= threshold).astype(int)
        oof_metrics = self.calculate_metrics(y_arr, oof_pred, oof_proba)
        fold_df = pd.DataFrame(fold_records)

        fold_mean = {k: round(float(fold_df[k].mean()), 4) for k in self.METRIC_KEYS}
        fold_std = {k: round(float(fold_df[k].std(ddof=1)), 4) for k in self.METRIC_KEYS}
        summary_df = pd.DataFrame([fold_mean])

        return CVEvaluationResult(
            oof_metrics=oof_metrics,
            fold_mean_metrics=fold_mean,
            fold_std_metrics=fold_std,
            fold_metrics_df=fold_df,
            summary_df=summary_df,
            y_true=y_arr,
            oof_proba=oof_proba,
            oof_pred=oof_pred,
        )

    def evaluate_holdout(
        self,
        X_test: pd.DataFrame | np.ndarray,
        y_test: pd.Series | np.ndarray,
        threshold: float = 0.5,
    ) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
        """Evaluate a fitted model on an untouched holdout set."""
        if self.model is None:
            raise ValueError("A fitted estimator or pipeline must be provided.")
        X_df, y_arr = self._validate_inputs(X_test, y_test)
        y_proba = _predict_positive_proba(self.model, X_df)
        y_pred = (y_proba >= threshold).astype(int)
        metrics = self.evaluate_predictions(y_arr, y_proba, threshold=threshold)
        return metrics, y_pred, y_proba

    @staticmethod
    def find_optimal_threshold(
        y_true: np.ndarray | pd.Series,
        y_proba: np.ndarray,
        metric: str = "f1",
        min_recall: float | None = None,
    ) -> dict[str, float]:
        """Select optimal decision threshold strictly from precision-recall curve."""
        y_arr = np.asarray(y_true).ravel().astype(int)
        proba_arr = np.asarray(y_proba, dtype=float).ravel()

        precision, recall, thresholds = precision_recall_curve(y_arr, proba_arr)
        p = precision[:-1]
        r = recall[:-1]
        t = thresholds

        if len(t) == 0:
            return {
                "threshold": 0.5,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "alert_rate": float((proba_arr >= 0.5).mean()),
            }

        f1 = np.where((p + r) > 0, 2.0 * p * r / (p + r), 0.0)

        mask = np.ones(len(t), dtype=bool)
        if min_recall is not None:
            feasible = r >= min_recall
            if np.any(feasible):
                mask = feasible

        candidate_indices = np.where(mask)[0]
        if metric == "f1":
            best_local = candidate_indices[int(np.argmax(f1[candidate_indices]))]
        elif metric == "precision":
            best_local = candidate_indices[int(np.argmax(p[candidate_indices]))]
        else:
            raise ValueError(f"Unsupported metric '{metric}'. Choose 'f1' or 'precision'.")

        best_t = float(t[best_local])
        preds = (proba_arr >= best_t).astype(int)
        return {
            "threshold": round(best_t, 6),
            "precision": round(float(precision_score(y_arr, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_arr, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_arr, preds, zero_division=0)), 4),
            "alert_rate": round(float(preds.mean()), 6),
        }

    @classmethod
    def threshold_tradeoff_table(
        cls,
        y_true: np.ndarray | pd.Series,
        y_proba: np.ndarray,
        recall_targets: tuple[float, ...] = (0.75, 0.80, 0.85, 0.90, 0.95),
    ) -> pd.DataFrame:
        """Build an operational threshold table across recall targets and optimal F1."""
        rows: list[dict[str, object]] = []
        opt_f1 = cls.find_optimal_threshold(y_true, y_proba, metric="f1")
        rows.append({"Operating Point": "Max F1 (Balanced)", **opt_f1})

        for target in recall_targets:
            row = cls.find_optimal_threshold(
                y_true,
                y_proba,
                metric="precision",
                min_recall=target,
            )
            rows.append({"Operating Point": f"Recall >= {target:.0%}", **row})

        return pd.DataFrame(rows)


class ClassificationPlotter:
    """Diagnostic visualization dashboard for binary fraud classifiers."""

    def __init__(
        self,
        true_labels: np.ndarray | pd.Series,
        predicted_labels: np.ndarray,
        predicted_probabilities: np.ndarray,
        threshold: float = 0.5,
        figsize: tuple[float, float] = (6.5, 5.0),
    ):
        self.true_labels = np.asarray(true_labels).ravel().astype(int)
        self.predicted_labels = np.asarray(predicted_labels).ravel().astype(int)
        self.predicted_probabilities = np.asarray(predicted_probabilities, dtype=float).ravel()
        self.threshold = float(threshold)
        self.figsize = figsize

    def plot_confusion_matrix(self, ax: plt.Axes) -> None:
        cm_norm = confusion_matrix(self.true_labels, self.predicted_labels, normalize="true")
        cm_raw = confusion_matrix(self.true_labels, self.predicted_labels)
        labels = np.array(
            [f"{pct:.1%}\n({raw:,})" for raw, pct in zip(cm_raw.flatten(), cm_norm.flatten())]
        ).reshape(cm_norm.shape)

        cmap = sns.light_palette(CUSTOM_PALETTE["Non-Fraud"], as_cmap=True)
        sns.heatmap(
            cm_norm,
            annot=labels,
            fmt="",
            ax=ax,
            cmap=cmap,
            cbar=True,
            vmin=0.0,
            vmax=1.0,
            linewidths=0.8,
            linecolor="white",
            xticklabels=["Non-Fraud", "Fraud"],
            yticklabels=["Non-Fraud", "Fraud"],
        )
        ax.set_title(
            f"Confusion Matrix (Threshold = {self.threshold:.3f})",
            fontsize=13,
            weight="bold",
            pad=10,
        )
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")

    def plot_roc_curve(self, ax: plt.Axes) -> None:
        fpr, tpr, _ = roc_curve(self.true_labels, self.predicted_probabilities)
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            color=CUSTOM_PALETTE["Fraud"],
            lw=2.5,
            label=f"Model (ROC-AUC = {roc_auc:.4f})",
        )
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.2, label="Random (0.5000)")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve", fontsize=13, weight="bold", pad=10)
        ax.legend(loc="lower right", frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(linestyle="--", alpha=0.25)

    def plot_precision_recall_curve(self, ax: plt.Axes) -> None:
        precision, recall, _ = precision_recall_curve(self.true_labels, self.predicted_probabilities)
        ap = average_precision_score(self.true_labels, self.predicted_probabilities)
        prevalence = float(self.true_labels.mean())

        ax.plot(
            recall,
            precision,
            color=CUSTOM_PALETTE["Fraud"],
            lw=2.5,
            label=f"Model (PR-AUC = {ap:.4f})",
        )
        ax.axhline(
            prevalence,
            color="gray",
            linestyle="--",
            lw=1.2,
            label=f"Baseline Prevalence ({prevalence:.4f})",
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("Recall (Fraud)")
        ax.set_ylabel("Precision (Fraud)")
        ax.set_title("Precision-Recall Curve", fontsize=13, weight="bold", pad=10)
        ax.legend(loc="lower left", frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(linestyle="--", alpha=0.25)

    def plot_probability_distribution(self, ax: plt.Axes) -> None:
        non_fraud = self.predicted_probabilities[self.true_labels == 0]
        fraud = self.predicted_probabilities[self.true_labels == 1]

        bins = np.linspace(0.0, 1.0, 41)
        ax.hist(
            non_fraud,
            bins=bins,
            density=True,
            alpha=0.55,
            color=CUSTOM_PALETTE["Non-Fraud"],
            label="Non-Fraud",
        )
        ax.hist(
            fraud,
            bins=bins,
            density=True,
            alpha=0.65,
            color=CUSTOM_PALETTE["Fraud"],
            label="Fraud",
        )
        ax.axvline(
            self.threshold,
            color="#222222",
            linestyle="--",
            lw=1.8,
            label=f"Threshold = {self.threshold:.3f}",
        )
        ax.set_yscale("log")
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Predicted Fraud Probability")
        ax.set_ylabel("Density (log scale)")
        ax.set_title("Predicted Probability Separation", fontsize=13, weight="bold", pad=10)
        ax.legend(loc="upper center", frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.25)

    def plot_calibration_curve(self, ax: plt.Axes, n_bins: int = 10) -> None:
        prob_true, prob_pred = calibration_curve(
            self.true_labels,
            self.predicted_probabilities,
            n_bins=n_bins,
            strategy="uniform",
        )
        brier = brier_score_loss(self.true_labels, self.predicted_probabilities)
        ax.plot(
            prob_pred,
            prob_true,
            marker="o",
            lw=2.2,
            color=CUSTOM_PALETTE["Non-Fraud"],
            label=f"Model (Brier = {brier:.5f})",
        )
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Perfectly Calibrated")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Fraud Fraction")
        ax.set_title("Calibration Curve (Reliability Diagram)", fontsize=13, weight="bold", pad=10)
        ax.legend(loc="upper left", frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(linestyle="--", alpha=0.25)

    def plot_threshold_optimization(
        self,
        ax: plt.Axes | None = None,
        save_path: Path | str | None = None,
        show: bool = True,
    ) -> plt.Figure | None:
        created_fig = ax is None
        fig = None
        if created_fig:
            fig, ax = plt.subplots(figsize=(8.5, 5.0))

        precision, recall, thresholds = precision_recall_curve(
            self.true_labels, self.predicted_probabilities
        )
        p = precision[:-1]
        r = recall[:-1]
        f1 = np.where((p + r) > 0, 2.0 * p * r / (p + r), 0.0)

        ax.plot(thresholds, p, label="Precision (Fraud)", color=CUSTOM_PALETTE["Non-Fraud"], lw=2.0)
        ax.plot(thresholds, r, label="Recall (Fraud)", color="#2e7d6b", lw=2.0)
        ax.plot(thresholds, f1, label="F1 Score (Fraud)", color=CUSTOM_PALETTE["Fraud"], lw=2.5)
        ax.axvline(
            self.threshold,
            color="#222222",
            linestyle="--",
            lw=1.8,
            label=f"Selected Threshold = {self.threshold:.3f}",
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.03)
        ax.set_xlabel("Decision Threshold")
        ax.set_ylabel("Score")
        ax.set_title("Precision, Recall & F1 vs. Decision Threshold", fontsize=13, weight="bold", pad=10)
        ax.legend(loc="lower center", frameon=True, ncol=2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(linestyle="--", alpha=0.25)

        if created_fig and fig is not None:
            fig.tight_layout()
            return _finalize_figure(fig, save_path=save_path, show=show)
        return None

    def plot_selected_charts(
        self,
        charts: list[str],
        save_path: Path | str | None = None,
        show: bool = True,
    ) -> plt.Figure:
        chart_methods = {
            "confusion_matrix": self.plot_confusion_matrix,
            "roc_curve": self.plot_roc_curve,
            "precision_recall_curve": self.plot_precision_recall_curve,
            "probability_distribution": self.plot_probability_distribution,
            "calibration_curve": self.plot_calibration_curve,
            "threshold_optimization": self.plot_threshold_optimization,
        }
        wide_charts = {"calibration_curve", "threshold_optimization"}
        selected = [c for c in charts if c in chart_methods]
        if not selected:
            raise ValueError(f"No valid chart names in {charts}.")

        cols = 2
        slots = 0
        positions: list[tuple[int, int, int, str]] = []
        for chart in selected:
            span = 2 if chart in wide_charts else 1
            if slots % cols + span > cols:
                slots += cols - (slots % cols)
            row, col = divmod(slots, cols)
            positions.append((row, col, span, chart))
            slots += span
        rows = (slots + cols - 1) // cols

        fig = plt.figure(figsize=(cols * self.figsize[0], rows * self.figsize[1]))
        gs = gridspec.GridSpec(rows, cols, figure=fig, hspace=0.35, wspace=0.25)

        for row, col, span, chart in positions:
            ax = fig.add_subplot(gs[row, :]) if span == 2 else fig.add_subplot(gs[row, col])
            chart_methods[chart](ax)

        return _finalize_figure(fig, save_path=save_path, show=show)
