"""Pipeline-aware SHAP explainability utilities for tree and calibrated models."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV

from fraud_detection.config import CUSTOM_PALETTE, RANDOM_STATE
from fraud_detection.visualization import _finalize_figure


def _extract_positive_shap(
    shap_values,
    expected_value,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP output across XGBoost, LightGBM, CatBoost, and RF to 2D positive class."""
    if isinstance(shap_values, list):
        values = np.asarray(shap_values[1], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)
        values = arr[:, :, 1] if arr.ndim == 3 else arr

    if isinstance(expected_value, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(expected_value, dtype=float).ravel()
        base_val = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    else:
        base_val = float(expected_value)

    return values, base_val


class ShapPlot:
    """Pipeline- and CalibratedClassifierCV-aware SHAP explanation helper."""

    def __init__(
        self,
        model,
        X_sample: pd.DataFrame,
        y_sample: pd.Series | np.ndarray | None = None,
        max_non_fraud: int = 1000,
        random_state: int = RANDOM_STATE,
    ):
        self.raw_model = model
        self.X_raw = self._stratified_sample(
            X_sample,
            y_sample=y_sample,
            max_non_fraud=max_non_fraud,
            random_state=random_state,
        )
        self.X_transformed, self.estimator, self.feature_names = self._unwrap_pipeline(
            model, self.X_raw
        )
        self._explanation_cache: shap.Explanation | None = None

    @staticmethod
    def _stratified_sample(
        X: pd.DataFrame,
        y_sample: pd.Series | np.ndarray | None,
        max_non_fraud: int,
        random_state: int,
    ) -> pd.DataFrame:
        X_df = X.reset_index(drop=True)
        if y_sample is None:
            if len(X_df) <= max_non_fraud:
                return X_df
            return X_df.sample(n=max_non_fraud, random_state=random_state).reset_index(drop=True)

        y_arr = np.asarray(y_sample).ravel().astype(int)
        fraud_idx = np.where(y_arr == 1)[0]
        non_fraud_idx = np.where(y_arr == 0)[0]

        rng = np.random.default_rng(random_state)
        if len(non_fraud_idx) > max_non_fraud:
            non_fraud_idx = rng.choice(non_fraud_idx, size=max_non_fraud, replace=False)

        keep_idx = np.concatenate([fraud_idx, non_fraud_idx])
        return X_df.iloc[keep_idx].reset_index(drop=True)

    @staticmethod
    def _unwrap_pipeline(model, X: pd.DataFrame) -> tuple[pd.DataFrame, object, list[str]]:
        if hasattr(model, "steps"):
            X_cur = X.copy()
            last_transformer = None
            for _, step in model.steps[:-1]:
                if step == "passthrough" or hasattr(step, "fit_resample"):
                    continue
                X_cur = step.transform(X_cur)
                last_transformer = step
            estimator = model.steps[-1][1]
        else:
            X_cur = X.copy()
            last_transformer = None
            estimator = model

        if isinstance(X_cur, pd.DataFrame):
            feature_names = [str(c) for c in X_cur.columns]
            X_df = X_cur.reset_index(drop=True)
        else:
            if last_transformer is not None and hasattr(last_transformer, "get_feature_names_out"):
                feature_names = [str(c) for c in last_transformer.get_feature_names_out()]
            else:
                feature_names = [f"feature_{i}" for i in range(X_cur.shape[1])]
            X_df = pd.DataFrame(X_cur, columns=feature_names)

        return X_df, estimator, feature_names

    def explain(self) -> shap.Explanation:
        """Compute (and cache) SHAP Explanation for the transformed sample."""
        if self._explanation_cache is not None:
            return self._explanation_cache

        if isinstance(self.estimator, CalibratedClassifierCV):
            vals_list = []
            base_list = []
            for cal_clf in self.estimator.calibrated_classifiers_:
                base_est = cal_clf.estimator
                try:
                    explainer = shap.TreeExplainer(base_est)
                    raw_vals = explainer.shap_values(self.X_transformed)
                    v, b = _extract_positive_shap(raw_vals, explainer.expected_value)
                except Exception:
                    explainer = shap.Explainer(base_est, self.X_transformed)
                    exp = explainer(self.X_transformed)
                    v, b = _extract_positive_shap(exp.values, exp.base_values)
                vals_list.append(v)
                base_list.append(b)
            values = np.mean(vals_list, axis=0)
            base_value = float(np.mean(base_list))
        else:
            try:
                explainer = shap.TreeExplainer(self.estimator)
                raw_vals = explainer.shap_values(self.X_transformed)
                values, base_value = _extract_positive_shap(raw_vals, explainer.expected_value)
            except Exception:
                explainer = shap.Explainer(self.estimator, self.X_transformed)
                exp = explainer(self.X_transformed)
                values, base_value = _extract_positive_shap(exp.values, exp.base_values)

        self._explanation_cache = shap.Explanation(
            values=values,
            base_values=np.full(len(self.X_transformed), base_value, dtype=float),
            data=self.X_transformed.to_numpy(dtype=float),
            feature_names=self.feature_names,
        )
        return self._explanation_cache

    def top_features(self, top_n: int = 10) -> pd.DataFrame:
        """Return top features ranked by mean absolute SHAP value."""
        exp = self.explain()
        mean_abs = np.abs(exp.values).mean(axis=0)
        df = pd.DataFrame(
            {"feature": self.feature_names, "mean_abs_shap": np.round(mean_abs, 5)}
        )
        return df.sort_values("mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)

    def plot_summary(
        self,
        max_display: int = 15,
        save_path: Path | str | None = None,
        show: bool = True,
    ) -> plt.Figure:
        """Render a clean side-by-side SHAP beeswarm and mean |SHAP| bar summary."""
        exp = self.explain()
        top_df = self.top_features(top_n=max_display).iloc[::-1]

        fig = plt.figure(figsize=(16, 6.8))
        ax_left = fig.add_subplot(1, 2, 1)
        plt.sca(ax_left)
        shap.plots.beeswarm(exp, max_display=max_display, show=False, plot_size=None)
        ax_left.set_title("SHAP Value Impact Distribution (Beeswarm)", fontweight="bold", fontsize=12, pad=10)

        ax_right = fig.add_subplot(1, 2, 2)
        bars = ax_right.barh(
            top_df["feature"],
            top_df["mean_abs_shap"],
            color=CUSTOM_PALETTE["Fraud"],
            alpha=0.88,
            height=0.65,
        )
        ax_right.set_title(
            f"Top {len(top_df)} Features by Mean |SHAP Value|",
            fontweight="bold",
            fontsize=12,
            pad=10,
        )
        ax_right.set_xlabel("Mean |SHAP value| (log-odds impact)")
        ax_right.spines["top"].set_visible(False)
        ax_right.spines["right"].set_visible(False)
        ax_right.grid(axis="x", linestyle="--", alpha=0.25)
        max_val = float(top_df["mean_abs_shap"].max()) if len(top_df) else 1.0
        ax_right.set_xlim(0, max_val * 1.18)
        for bar in bars:
            w = bar.get_width()
            ax_right.annotate(
                f"{w:.3f}",
                (w, bar.get_y() + bar.get_height() / 2.0),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=9,
            )

        fig.suptitle("SHAP Global Model Explainability", fontweight="bold", fontsize=14, y=1.01)
        fig.tight_layout()
        return _finalize_figure(fig, save_path=save_path, show=show)

    def plot_waterfall(
        self,
        sample_idx: int = 0,
        max_display: int = 12,
        save_path: Path | str | None = None,
        show: bool = True,
    ) -> plt.Figure:
        """Render a single-transaction SHAP waterfall explanation."""
        exp = self.explain()
        fig = plt.figure(figsize=(10, 5.5))
        shap.plots.waterfall(exp[sample_idx], max_display=max_display, show=False)
        fig.tight_layout()
        return _finalize_figure(fig, save_path=save_path, show=show)
