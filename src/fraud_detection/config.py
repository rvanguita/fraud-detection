"""Project-wide paths, constants, schema definitions, and visual defaults."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "creditcard.parquet"
DEFAULT_MODELS_DIR = ROOT_DIR / "models"
DEFAULT_FIGURES_DIR = ROOT_DIR / "assets" / "img"

MODEL_FILENAME = "fraud_detector.joblib"
METADATA_FILENAME = "model_metadata.json"

RANDOM_STATE = 42
TARGET_COL = "Class"

PCA_FEATURE_COLS: list[str] = [f"V{i}" for i in range(1, 29)]
RAW_FEATURE_COLS: list[str] = ["Time", *PCA_FEATURE_COLS, "Amount"]
TOP_CORRELATED_FEATURES: list[str] = [
    "V3",
    "V4",
    "V7",
    "V10",
    "V11",
    "V12",
    "V14",
    "V16",
    "V17",
]

CLASS_LABELS: dict[int, str] = {0: "Non-Fraud", 1: "Fraud"}
CUSTOM_PALETTE: dict[str, str] = {
    "Fraud": "#c53b53",
    "Non-Fraud": "#394b70",
}
