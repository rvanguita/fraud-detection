# Credit Card Fraud Detection

![Credit Card Fraud Detection Banner](assets/img/wallpaper.png)

## Overview

Credit card fraud detection is a classic **extreme class-imbalance** machine learning problem: fraudulent transactions represent less than **0.17%** of all payment activity, yet each missed fraud carries direct financial loss while excessive false alarms create friction for legitimate cardholders.

This repository delivers an **end-to-end, leak-free, production-ready** fraud detection system built with Python 3.13 and `uv`, including:

- An installable Python package (`src/fraud_detection/`) with a CLI (`fraud-detection train | evaluate | predict`).
- Rigorous **data quality & leakage controls** (exact-duplicate removal prior to splitting, in-pipeline feature engineering, out-of-fold threshold tuning).
- Multi-family **5-fold Stratified Cross-Validation** benchmarking (Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost) with **Optuna PR-AUC optimization**, **SMOTE vs. cost-sensitive** comparison, and **probability calibration** checks.
- Dual validation on an **untouched 20% Stratified Holdout** and a **forward-in-time 20% Temporal Split**.
- Global and per-transaction **SHAP explainability**, a reproducible executed notebook ([main.ipynb](main.ipynb)), a serialized production model (`models/fraud_detector.joblib`), and an automated `pytest` test suite.

---

## Dataset & Data Quality Findings

The dataset comes from the [ULB Machine Learning Group Credit Card Fraud benchmark on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), containing two days (48 hours) of anonymized European cardholder transactions stored in `data/creditcard.parquet`:

- **Features**: `Time` (seconds since the first transaction), `V1`–`V28` (PCA-anonymized components), and `Amount` (transaction value).
- **Target**: `Class` (`1` = Fraud, `0` = Non-Fraud).
- **Missing Values**: `0` across all 31 columns.
- **Exact Duplicate Discovery**: Careful inspection revealed **1,081 bit-for-bit identical rows** (including **19 duplicated fraud cases**, e.g., rows 32–33 and 34–35). Removing exact duplicates before splitting reduces the dataset from **284,807** to **283,726** unique transactions (**473 frauds = 0.1667%**) and prevents exact-match memorization leakage across train and test folds.

![Class Distribution](assets/img/class_distribution.png)

### Exploratory Data Analysis

Fraudulent activity displays distinctive temporal and monetary signatures — notably elevated relative density around **02:00 AM** and small card-testing amounts (`log1p(Amount) ≈ 0.7`, roughly `$1`) — along with sharp distributional separation in PCA components `V14`, `V17`, `V12`, `V10`, `V4`, and `V11`.

![Transaction Hour and Log-Amount Density](assets/img/time_amount_distribution.png)

![Top Class-Correlated PCA Features](assets/img/top_features_distribution.png)

---

## Methodology

### 1. Why PR-AUC & Positive-Class Metrics Matter
On a **0.17%** positive-rate problem, accuracy (~99.83%) and weighted averages completely mask minority-class failure — even a trivial all-zero classifier scores >99.8% accuracy. Every model in this project is evaluated on:

- **PR-AUC (Average Precision)** — primary ranking metric under extreme imbalance.
- **Fraud-Class (`pos_label=1`) Precision, Recall, and F1 Score**, alongside **ROC-AUC**, **Matthews Correlation Coefficient (MCC)**, **Cohen's Kappa**, **Log Loss**, and **Brier Score**.

### 2. Leak-Free Feature Engineering (`FeatureEngineer`)
All feature transformations live inside the scikit-learn pipeline and consume raw 30-column transactions (`Time`, `V1`–`V28`, `Amount`):

- `Amount_log = log1p(clip(Amount, 0, inf))` to stabilize heavy right-tail transaction values.
- `Hour_sin` and `Hour_cos` cyclic 24-hour encodings derived from `Time` to preserve midnight wrap-around continuity.
- `RobustScaler` is applied only for linear baselines; tree models consume the 31 engineered numeric features directly without leakage across CV folds.

### 3. Why Tabular GBDTs Replaced the Earlier LSTM Prototype
An earlier experimental notebook branch explored a 300-step sliding-window LSTM (`best_model.h5`). That architecture was retired because rows in the ULB dataset represent anonymized transactions across thousands of distinct cardholders rather than per-account time series; consecutive rows do not belong to the same user, and the prototype achieved `val_roc_auc = 0.5000` (`val_recall = 0.0000`). Gradient Boosted Decision Trees natively capture non-linear tabular interactions across PCA components and domain features.

### 4. Tuning, Imbalance Strategy & Threshold Selection
1. **5-Fold Stratified CV Benchmark** on `X_train` (226,980 transactions) across 5 model families.
2. **Optuna PR-AUC Tuning** (20 trials × 3-fold inner Stratified CV strictly within `X_train`, zero test-set access) for **XGBoost**, **LightGBM**, and **CatBoost**, followed by 5-fold CV comparison.
3. **SMOTE vs. Cost-Sensitive Learning**: Evaluated `SMOTE(sampling_strategy=0.1)` inside `imblearn.pipeline.Pipeline` against tuned `scale_pos_weight`.
4. **Probability Calibration Check**: Compared uncalibrated probabilities against Platt (`sigmoid`) and `isotonic` calibration on OOF PR-AUC, Log Loss, and Brier Score.
5. **Out-of-Fold Threshold Optimization**: Decision threshold selected strictly from OOF `X_train` predictions (maximizing Fraud F1) — never tuned on the holdout test set.

---

## Results

### 5-Fold Stratified Cross-Validation Benchmark (`X_train`)

| Model | PR-AUC | ROC-AUC | Precision (Fraud) | Recall (Fraud) | F1 Score (Fraud) | MCC | Log Loss | Brier Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (Tuned)** | **0.8523** | 0.9845 | 0.9141 | **0.8280** | **0.8680** | 0.8693 | 0.0025 | 0.0004 |
| LightGBM (Tuned) | 0.8518 | **0.9846** | 0.9216 | 0.8122 | 0.8618 | 0.8641 | 0.0024 | 0.0004 |
| CatBoost (Default) | 0.8502 | 0.9810 | **0.9510** | 0.7962 | 0.8655 | **0.8694** | 0.0024 | 0.0004 |
| CatBoost (Tuned) | 0.8487 | 0.9815 | 0.9422 | 0.7936 | 0.8599 | 0.8637 | 0.0025 | 0.0004 |
| XGBoost (Default) | 0.8447 | 0.9801 | 0.9366 | 0.7989 | 0.8611 | 0.8642 | 0.0028 | 0.0004 |
| Random Forest | 0.8311 | 0.9577 | 0.9195 | 0.7699 | 0.8354 | 0.8398 | 0.0063 | 0.0004 |
| Logistic Regression | 0.7405 | 0.9794 | 0.0574 | 0.9073 | 0.1079 | 0.2244 | 0.1038 | 0.0227 |
| LightGBM (Default) | 0.4373 | 0.8542 | 0.3787 | 0.6981 | 0.4538 | 0.4920 | 0.0696 | 0.0033 |

> **Key Takeaways**:
> - **Logistic Regression** illustrates why ROC-AUC alone misleads: despite `0.9794` ROC-AUC, its Fraud Precision is just `5.74%` (`F1 = 0.1079`).
> - **Optuna PR-AUC Tuning** stabilized LightGBM dramatically (`0.4373 → 0.8518` PR-AUC) and lifted XGBoost to the top overall spot (`0.8523` PR-AUC, `0.8680` F1).
> - **Cost-Sensitive vs. SMOTE**: Tuned `scale_pos_weight = 11.03` outperformed `SMOTE(0.1)` on the winning XGBoost model (`PR-AUC 0.8523` vs `0.8486`, `Precision 91.41%` vs `80.79%`, `Log Loss 0.0025` vs `0.0033`).
> - **Calibration**: Uncalibrated XGBoost already achieved `Brier Score = 0.0004` and higher OOF PR-AUC (`0.8508`) than Sigmoid (`0.8487`) and Isotonic (`0.8367`), so uncalibrated probabilities were retained.

![Cross-Validated Model Benchmark](assets/img/model_comparison.png)

### Final Holdout & Forward-Time Temporal Evaluation (`XGBoost Tuned`)

| Evaluation Split & Decision Policy | PR-AUC | ROC-AUC | Precision (Fraud) | Recall (Fraud) | F1 Score (Fraud) | MCC | Log Loss | Brier Score | Alert Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stratified Holdout** (56,746 txns, 95 frauds) — `thr = 0.500` | 0.8205 | 0.9756 | 0.9600 | 0.7579 | 0.8471 | 0.8528 | 0.0029 | 0.0004 | 0.132% |
| **Stratified Holdout** (56,746 txns, 95 frauds) — **OOF `thr = 0.588`** | **0.8205** | **0.9756** | **0.9726** | **0.7474** | **0.8452** | **0.8524** | **0.0029** | **0.0004** | **0.129%** |
| **Temporal Holdout** (last 20% in time, 74 frauds) — `thr = 0.500` | 0.8057 | 0.9886 | 0.8871 | 0.7432 | 0.8088 | 0.8118 | 0.0024 | 0.0004 | 0.109% |
| **Temporal Holdout** (last 20% in time, 74 frauds) — **OOF `thr = 0.588`** | **0.8057** | **0.9886** | **0.9000** | **0.7297** | **0.8060** | **0.8102** | **0.0024** | **0.0004** | **0.106%** |

At the OOF-selected threshold (`0.588`), the model detects **71 out of 95** holdout frauds while generating **only 2 false alarms across 56,651 legitimate transactions** (`97.26%` precision, `0.129%` alert rate), and maintains `0.8057` PR-AUC / `0.9886` ROC-AUC when trained strictly on earlier transactions and evaluated forward in time.

![Evaluation Dashboard](assets/img/evaluation_dashboard.png)

### Operational Threshold Trade-offs (Out-of-Fold Selection)

Fraud operations teams can adjust `--threshold` at inference time based on investigation capacity and loss tolerance:

| Operating Point | Threshold | Precision (Fraud) | Recall (Fraud) | F1 Score | Alert Rate |
|---|---:|---:|---:|---:|---:|
| **Max F1 (Balanced — Default)** | `0.5880` | 92.33% | 82.80% | 0.8731 | 0.149% |
| Recall ≥ 75% | `0.9009` | 95.62% | 75.13% | 0.8415 | 0.131% |
| Recall ≥ 80% | `0.6856` | 93.27% | 80.69% | 0.8652 | 0.144% |
| Recall ≥ 85% | `0.0584` | 73.85% | 85.19% | 0.7912 | 0.192% |
| Recall ≥ 90% | `0.0014` | 8.21% | 90.21% | 0.1506 | 1.829% |

![Precision Recall and F1 vs Decision Threshold](assets/img/threshold_optimization.png)

---

## Model Explainability (SHAP)

TreeSHAP explanations confirm that predictions are anchored in the strongest fraud-separating PCA components (`V14`, `V4`, `V12`, `V10`, `V11`, `V8`, `V17`) while validating our domain feature engineering: both **`Amount_log`** (#11, `mean |SHAP| = 0.171`) and **`Hour_sin`** (#14, `mean |SHAP| = 0.137`) rank inside the Top 15 model drivers.

![SHAP Global Model Explainability](assets/img/shap_summary.png)

---

## Repository Structure

```text
fraud-detection/
├── assets/
│   └── img/                         # Cover image + reproducible EDA, benchmark, evaluation & SHAP plots
├── data/
│   └── creditcard.parquet           # ULB Credit Card Fraud dataset (284,807 rows)
├── models/
│   ├── fraud_detector.joblib        # Serialized production pipeline (FeatureEngineer + Tuned XGBoost)
│   └── model_metadata.json          # Full CV/holdout/temporal metrics, hyperparams, thresholds & SHAP drivers
├── src/
│   └── fraud_detection/
│       ├── __init__.py              # Public package API
│       ├── config.py                # Paths, schema constants, palette
│       ├── data.py                  # Loading, schema validation, deduplication, stratified & temporal splits
│       ├── features.py              # Leak-free FeatureEngineer & flat pipeline preprocessor builders
│       ├── evaluation.py            # Binary Fraud metrics (PR-AUC, F1, MCC, Brier), CV, thresholds & plots
│       ├── tuner.py                 # Leak-free Optuna PR-AUC hyperparameter tuner (XGB, LGB, CatBoost, RF, DT)
│       ├── explainability.py        # Pipeline & CalibratedClassifierCV-aware SHAP utilities
│       ├── visualization.py         # EDA & model comparison visualizers
│       ├── pipeline.py              # End-to-end training, benchmarking, calibration, export & inference
│       └── cli.py                   # CLI entrypoint (`fraud-detection`)
├── tests/                           # Automated unit & integration test suite (pytest)
├── main.ipynb                       # Clean, fully executed end-to-end analysis & SHAP notebook
├── LICENSE                          # MIT License
├── pyproject.toml                   # Project metadata, dependencies & CLI entrypoint
└── uv.lock                          # Locked reproducible environment
```

---

## Quickstart & CLI Usage

### 1. Environment Setup
Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --dev
```

### 2. Run the Automated Test Suite

```bash
uv run pytest -v
```

### 3. Evaluate the Pre-Trained Production Model

```bash
uv run fraud-detection evaluate
```

### 4. Score New Transactions (Batch Inference)
Input files (`.parquet` or `.csv`) require only the 30 raw columns (`Time`, `V1`–`V28`, `Amount`):

```bash
uv run fraud-detection predict \
  --input data/creditcard.parquet \
  --output predictions.parquet
```

Override the operating threshold for higher-recall screening (e.g., Recall ≥ 85%):

```bash
uv run fraud-detection predict \
  --input data/creditcard.parquet \
  --output predictions_high_recall.csv \
  --threshold 0.0584
```

### 5. Re-Run Full Training & Optuna Tuning

```bash
uv run fraud-detection train --n-trials 20
```

### 6. Explore the Analytical Notebook

```bash
uv run jupyter lab main.ipynb
```

---

## License

This project is licensed under the [MIT License](LICENSE).
