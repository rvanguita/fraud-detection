"""Reusable exploratory data analysis and benchmark visualization utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from fraud_detection.config import CUSTOM_PALETTE


def _finalize_figure(
    fig: plt.Figure,
    save_path: Path | str | None = None,
    show: bool = True,
    dpi: int = 150,
) -> plt.Figure:
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


class DataVisualizer:
    """Standardized EDA visual helper for tabular classification datasets."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        color: str = "#394b70",
        figsize: tuple[float, float] = (12, 6),
        title: str = "",
    ):
        self.dataframe = dataframe
        self.color = color
        self.figsize = figsize
        self.title = title

    @staticmethod
    def _hide_all_spines(ax: plt.Axes) -> None:
        for spine in ax.spines.values():
            spine.set_visible(False)

    @staticmethod
    def _get_subplot_grid_shape(total_items: int, max_cols: int = 3) -> tuple[int, int]:
        cols = min(max_cols, max(1, total_items))
        rows = (total_items + cols - 1) // cols
        return rows, cols

    @staticmethod
    def _remove_extra_axes(axes: list[plt.Axes], used_count: int) -> None:
        for idx in range(used_count, len(axes)):
            axes[idx].set_visible(False)

    def get_category_distribution(self, category: str) -> pd.DataFrame:
        counts = self.dataframe[category].value_counts().reset_index(name="count")
        counts.columns = [category, "count"]
        counts["percentage"] = counts["count"] / len(self.dataframe) * 100.0
        return counts

    def plot_categorical_distribution(
        self,
        category_col: str,
        palette: dict[str, str] | None = None,
        sort: bool = True,
        show_pct: bool = True,
        show_count: bool = True,
        save_path: Path | str | None = None,
        show: bool = True,
    ) -> plt.Figure:
        stats = self.get_category_distribution(category_col)
        if sort:
            stats = stats.sort_values("percentage", ascending=False).reset_index(drop=True)

        fig, ax = plt.subplots(figsize=self.figsize)
        order = list(stats[category_col])
        sns.barplot(
            data=stats,
            x=category_col,
            y="percentage",
            hue=category_col,
            palette=palette or CUSTOM_PALETTE,
            order=order,
            legend=False,
            ax=ax,
        )

        ax.set_title(
            self.title or f"{category_col} Distribution",
            fontweight="bold",
            fontsize=13,
            pad=16,
        )
        ax.set_xlabel("")
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, max(112.0, stats["percentage"].max() * 1.18))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

        for bar, (_, row) in zip(ax.patches, stats.iterrows()):
            parts = []
            if show_pct:
                parts.append(f"{row['percentage']:.2f}%")
            if show_count:
                parts.append(f"({int(row['count']):,})")
            label = "\n".join(parts)
            ax.annotate(
                label,
                (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                ha="center",
                va="bottom",
                xytext=(0, 5),
                textcoords="offset points",
                fontsize=10,
                fontweight="bold",
            )

        fig.tight_layout()
        return _finalize_figure(fig, save_path=save_path, show=show)

    def plot_feature_histograms(
        self,
        feature_cols: list[str],
        group_col: str | None = None,
        palette: dict[str, str] | None = None,
        kde: bool = True,
        stat: str = "density",
        common_norm: bool = False,
        max_cols: int = 3,
        save_path: Path | str | None = None,
        show: bool = True,
    ) -> plt.Figure:
        rows, cols = self._get_subplot_grid_shape(len(feature_cols), max_cols=max_cols)
        fig, axes = plt.subplots(rows, cols, figsize=self.figsize)
        axes_list = list(np.ravel(axes)) if isinstance(axes, np.ndarray) else [axes]

        for idx, feature in enumerate(feature_cols):
            ax = axes_list[idx]
            sns.histplot(
                data=self.dataframe,
                x=feature,
                hue=group_col,
                palette=palette or (CUSTOM_PALETTE if group_col else None),
                kde=kde,
                ax=ax,
                stat=stat,
                common_norm=common_norm,
                bins=40,
                alpha=0.45,
            )
            ax.set_title(feature, fontweight="bold", fontsize=12)
            ax.set_xlabel("")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", linestyle="--", alpha=0.25)

        self._remove_extra_axes(axes_list, len(feature_cols))
        if self.title:
            fig.suptitle(self.title, fontweight="bold", fontsize=14, y=1.02)
        fig.tight_layout()
        return _finalize_figure(fig, save_path=save_path, show=show)

    def plot_feature_boxplots(
        self,
        feature_cols: list[str],
        group_col: str | None = None,
        palette: dict[str, str] | None = None,
        max_cols: int = 3,
        save_path: Path | str | None = None,
        show: bool = True,
    ) -> plt.Figure:
        rows, cols = self._get_subplot_grid_shape(len(feature_cols), max_cols=max_cols)
        fig, axes = plt.subplots(rows, cols, figsize=self.figsize)
        axes_list = list(np.ravel(axes)) if isinstance(axes, np.ndarray) else [axes]

        for idx, feature in enumerate(feature_cols):
            ax = axes_list[idx]
            if group_col:
                sns.boxplot(
                    data=self.dataframe,
                    x=feature,
                    y=group_col,
                    hue=group_col,
                    palette=palette or CUSTOM_PALETTE,
                    orient="h",
                    legend=False,
                    showfliers=False,
                    ax=ax,
                )
                ax.set_ylabel("")
            else:
                sns.boxplot(
                    data=self.dataframe,
                    x=feature,
                    color=self.color,
                    orient="h",
                    showfliers=False,
                    ax=ax,
                )
                ax.yaxis.set_visible(False)

            ax.set_title(feature, fontweight="bold", fontsize=12)
            ax.set_xlabel("")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="x", linestyle="--", alpha=0.25)

        self._remove_extra_axes(axes_list, len(feature_cols))
        if self.title:
            fig.suptitle(self.title, fontweight="bold", fontsize=14, y=1.02)
        fig.tight_layout()
        return _finalize_figure(fig, save_path=save_path, show=show)


def plot_model_comparison(
    results_df: pd.DataFrame,
    metrics: tuple[str, ...] = ("PR AUC", "ROC AUC", "F1 Score"),
    save_path: Path | str | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot horizontal side-by-side comparison of cross-validated models."""
    df = results_df.sort_values("PR AUC", ascending=True).reset_index(drop=True)
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5.2 * n_metrics, max(4.2, 0.75 * len(df) + 1.5)))
    if n_metrics == 1:
        axes = [axes]

    colors = ["#c53b53", "#394b70", "#2e7d6b"]
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        bar_color = colors[idx % len(colors)]
        bars = ax.barh(df["Model"], df[metric], color=bar_color, alpha=0.88, height=0.6)
        ax.set_title(f"5-Fold CV {metric}", fontweight="bold", fontsize=12, pad=10)
        ax.set_xlim(0.0, 1.08)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx > 0:
            ax.set_yticklabels([])
        for bar in bars:
            val = bar.get_width()
            ax.annotate(
                f"{val:.4f}",
                (val, bar.get_y() + bar.get_height() / 2.0),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.suptitle("Cross-Validated Model Benchmark (Stratified 5-Fold)", fontweight="bold", fontsize=14, y=1.02)
    fig.tight_layout()
    return _finalize_figure(fig, save_path=save_path, show=show)
