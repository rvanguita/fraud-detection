"""Leak-free Optuna hyperparameter tuning optimizing PR-AUC via Stratified K-Fold CV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import catboost as cb
import lightgbm as lgb
import optuna
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from fraud_detection.config import RANDOM_STATE


@dataclass
class TuningResult:
    """Result returned by ClassificationHyperTuner.run_optimization()."""

    model_name: str
    best_params: dict[str, Any]
    best_score: float
    best_pipeline: Pipeline | ImbPipeline
    study: optuna.Study


class ClassificationHyperTuner:
    """Leak-free Optuna tuner optimizing Stratified K-Fold CV PR-AUC on X_train only."""

    def __init__(
        self,
        X_train,
        y_train,
        model_name: str,
        n_trials: int = 20,
        cv_splits: int = 3,
        scoring: str = "average_precision",
        preprocessor=None,
        use_smote: bool = False,
        smote_sampling_strategy: float = 0.1,
        random_state: int = RANDOM_STATE,
        timeout: int | None = None,
    ):
        self.X_train = X_train
        self.y_train = y_train
        self.model_name = model_name
        self.n_trials = n_trials
        self.cv_splits = cv_splits
        self.scoring = scoring
        self.preprocessor = preprocessor
        self.use_smote = use_smote
        self.smote_sampling_strategy = smote_sampling_strategy
        self.random_state = random_state
        self.timeout = timeout

        self.model_map = {
            "lgb": (self.boost_lgb, lgb.LGBMClassifier),
            "xgb": (self.boost_xgb, xgb.XGBClassifier),
            "cat": (self.boost_cat, cb.CatBoostClassifier),
            "tree_dt": (self.boost_tree_dt, DecisionTreeClassifier),
            "rf": (self.boost_rf, RandomForestClassifier),
        }
        if self.model_name not in self.model_map:
            raise ValueError(
                f"Unsupported model '{self.model_name}'. Choose from {list(self.model_map)}."
            )

    def _fixed_params(self) -> dict[str, Any]:
        if self.model_name == "xgb":
            return {
                "objective": "binary:logistic",
                "eval_metric": "aucpr",
                "tree_method": "hist",
                "random_state": self.random_state,
                "n_jobs": -1,
                "verbosity": 0,
            }
        if self.model_name == "lgb":
            return {
                "objective": "binary",
                "metric": "average_precision",
                "subsample_freq": 1,
                "random_state": self.random_state,
                "n_jobs": -1,
                "verbose": -1,
            }
        if self.model_name == "cat":
            return {
                "loss_function": "Logloss",
                "eval_metric": "PRAUC",
                "random_seed": self.random_state,
                "thread_count": -1,
                "verbose": 0,
                "allow_writing_files": False,
            }
        if self.model_name == "rf":
            return {
                "random_state": self.random_state,
                "n_jobs": -1,
            }
        return {"random_state": self.random_state}

    def build_pipeline(self, tuned_params: dict[str, Any]) -> Pipeline | ImbPipeline:
        """Assemble full preprocessing + optional SMOTE + classifier pipeline."""
        _, model_class = self.model_map[self.model_name]
        merged_params = {**self._fixed_params(), **tuned_params}
        clf = model_class(**merged_params)

        steps: list[tuple[str, Any]] = []
        if self.preprocessor is not None:
            if isinstance(self.preprocessor, Pipeline):
                steps.extend((name, clone(step)) for name, step in self.preprocessor.steps)
            else:
                steps.append(("preprocessor", clone(self.preprocessor)))
        if self.use_smote:
            steps.append(
                (
                    "smote",
                    SMOTE(
                        sampling_strategy=self.smote_sampling_strategy,
                        random_state=self.random_state,
                    ),
                )
            )
        steps.append(("model", clf))

        return ImbPipeline(steps) if self.use_smote else Pipeline(steps)

    def objective(self, trial: optuna.Trial) -> float:
        param_func, _ = self.model_map[self.model_name]
        tuned_params = param_func(trial)
        pipeline = self.build_pipeline(tuned_params)

        cv = StratifiedKFold(
            n_splits=self.cv_splits,
            shuffle=True,
            random_state=self.random_state,
        )
        scores = cross_val_score(
            pipeline,
            self.X_train,
            self.y_train,
            cv=cv,
            scoring=self.scoring,
            n_jobs=1,
            error_score="raise",
        )
        return float(scores.mean())

    def run_optimization(self) -> TuningResult:
        """Run Optuna search on X_train CV and fit the winning pipeline on full X_train."""
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(self.objective, n_trials=self.n_trials, timeout=self.timeout)

        best_params = dict(study.best_params)
        best_pipeline = self.build_pipeline(best_params)
        best_pipeline.fit(self.X_train, self.y_train)

        return TuningResult(
            model_name=self.model_name,
            best_params={**self._fixed_params(), **best_params},
            best_score=float(study.best_value),
            best_pipeline=best_pipeline,
            study=study,
        )

    def boost_cat(self, trial: optuna.Trial) -> dict[str, Any]:
        bootstrap_type = trial.suggest_categorical(
            "bootstrap_type", ["Bayesian", "Bernoulli", "MVS"]
        )
        params: dict[str, Any] = {
            "iterations": trial.suggest_int("iterations", 300, 900),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 60),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 30.0, log=True),
            "bootstrap_type": bootstrap_type,
        }
        if bootstrap_type == "Bayesian":
            params["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0.0, 5.0)
        else:
            params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
        return params

    def boost_xgb(self, trial: optuna.Trial) -> dict[str, Any]:
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 250, 850),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 3.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 30.0, log=True),
        }

    def boost_lgb(self, trial: optuna.Trial) -> dict[str, Any]:
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 250, 850),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 30.0, log=True),
        }

    def boost_tree_dt(self, trial: optuna.Trial) -> dict[str, Any]:
        return {
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
            "max_depth": trial.suggest_int("max_depth", 3, 24),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }

    def boost_rf(self, trial: optuna.Trial) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "max_depth": trial.suggest_int("max_depth", 5, 24),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 15),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced", "balanced_subsample"]
            ),
        }
