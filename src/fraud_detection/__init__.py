"""Credit Card Fraud Detection package."""

from fraud_detection.config import (
    CLASS_LABELS,
    CUSTOM_PALETTE,
    DEFAULT_DATA_PATH,
    DEFAULT_FIGURES_DIR,
    DEFAULT_MODELS_DIR,
    PCA_FEATURE_COLS,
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
    CVEvaluationResult,
    ClassificationEvaluator,
    ClassificationPlotter,
)
from fraud_detection.explainability import ShapPlot
from fraud_detection.features import FeatureEngineer, build_preprocessor
from fraud_detection.pipeline import (
    generate_eda_figures,
    load_model_bundle,
    predict_transactions,
    train_pipeline,
)
from fraud_detection.tuner import ClassificationHyperTuner, TuningResult
from fraud_detection.visualization import DataVisualizer, plot_model_comparison

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CLASS_LABELS",
    "CUSTOM_PALETTE",
    "DEFAULT_DATA_PATH",
    "DEFAULT_FIGURES_DIR",
    "DEFAULT_MODELS_DIR",
    "PCA_FEATURE_COLS",
    "RANDOM_STATE",
    "RAW_FEATURE_COLS",
    "TARGET_COL",
    "TOP_CORRELATED_FEATURES",
    "CVEvaluationResult",
    "ClassificationEvaluator",
    "ClassificationHyperTuner",
    "ClassificationPlotter",
    "DataVisualizer",
    "FeatureEngineer",
    "ShapPlot",
    "TuningResult",
    "build_preprocessor",
    "deduplicate_dataset",
    "generate_eda_figures",
    "load_dataset",
    "load_model_bundle",
    "plot_model_comparison",
    "predict_transactions",
    "stratified_split",
    "temporal_split",
    "train_pipeline",
    "validate_schema",
]
