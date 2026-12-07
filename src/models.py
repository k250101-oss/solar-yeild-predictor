import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import CLASS_LABELS, PreparedMultisiteDataset


class ClearSkyRatioRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, estimator: Any, anchor_col: str) -> None:
        self.estimator = estimator
        self.anchor_col = anchor_col
        self.fitted_estimator_: Any = None

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "ClearSkyRatioRegressor":
        anchor = np.maximum(X[self.anchor_col].to_numpy(dtype=float), 0.2)
        ratio = np.clip(np.asarray(y, dtype=float) / anchor, 0.0, 1.25)
        self.fitted_estimator_ = clone(self.estimator)
        self.fitted_estimator_.fit(X, ratio)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        anchor = np.maximum(X[self.anchor_col].to_numpy(dtype=float), 0.2)
        pred_ratio = np.clip(self.fitted_estimator_.predict(X), 0.0, 1.25)
        return pred_ratio * anchor


class SolarModelTrainer:
    def __init__(self, random_state: int = 42, n_splits: int = 5) -> None:
        self.random_state = random_state
        self.n_splits = n_splits

    def train_and_evaluate(
        self,
        dataset: PreparedMultisiteDataset,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        tscv = TimeSeriesSplit(n_splits=self.n_splits)

        reg_candidates = {
            "Linear Regression": Pipeline(
                [("scaler", StandardScaler()), ("model", LinearRegression())]
            ),
            "Ridge (alpha=10.0)": Pipeline(
                [("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]
            ),
        }

        reg_models, reg_results, unseen_reg_results = self._eval_regressors(
            candidates=reg_candidates,
            X_train=dataset.X_train,
            y_train=dataset.y_reg_train,
            X_test=dataset.X_test,
            y_test=dataset.y_reg_test,
            X_unseen=dataset.X_unseen,
            y_unseen=dataset.y_reg_unseen,
            tscv=tscv,
        )

        best_hgb_rad, hgb_rad_res, hgb_rad_unseen = self._tune_hgb_clear_sky(
            anchor_col="target_clear_sky_mj",
            X_train=dataset.X_train,
            y_train=dataset.y_reg_train,
            X_test=dataset.X_test,
            y_test=dataset.y_reg_test,
            X_unseen=dataset.X_unseen,
            y_unseen=dataset.y_reg_unseen,
            tscv=tscv,
        )
        reg_models["Gradient Boosting"] = best_hgb_rad
        reg_results["Gradient Boosting"] = hgb_rad_res
        unseen_reg_results["Gradient Boosting"] = hgb_rad_unseen

        yield_candidates = {
            "Linear Regression (Yield)": Pipeline(
                [("scaler", StandardScaler()), ("model", LinearRegression())]
            ),
        }

        yield_models, yield_results, unseen_yield_results = self._eval_regressors(
            candidates=yield_candidates,
            X_train=dataset.X_train,
            y_train=dataset.y_yield_train,
            X_test=dataset.X_test,
            y_test=dataset.y_yield_test,
            X_unseen=dataset.X_unseen,
            y_unseen=dataset.y_yield_unseen,
            tscv=tscv,
        )

        best_hgb_yield, hgb_yield_res, hgb_yield_unseen = self._tune_hgb_clear_sky(
            anchor_col="target_clear_sky_yield",
            X_train=dataset.X_train,
            y_train=dataset.y_yield_train,
            X_test=dataset.X_test,
            y_test=dataset.y_yield_test,
            X_unseen=dataset.X_unseen,
            y_unseen=dataset.y_yield_unseen,
            tscv=tscv,
        )
        yield_models["Gradient Boosting (Yield)"] = best_hgb_yield
        yield_results["Gradient Boosting (Yield)"] = hgb_yield_res
        unseen_yield_results["Gradient Boosting (Yield)"] = hgb_yield_unseen

        best_reg_name = min(reg_results.keys(), key=lambda k: reg_results[k]["mae"])
        best_yield_name = min(yield_results.keys(), key=lambda k: yield_results[k]["mae"])

        best_reg_test_preds = np.clip(reg_models[best_reg_name].predict(dataset.X_test), 0.0, None)
        best_reg_unseen_preds = np.clip(reg_models[best_reg_name].predict(dataset.X_unseen), 0.0, None)

        residuals = self._compute_residual_diagnostics(
            test_meta=dataset.test_meta,
            y_test=dataset.y_reg_test.to_numpy(),
            pred_test=best_reg_test_preds,
            unseen_meta=dataset.unseen_meta,
            y_unseen=dataset.y_reg_unseen.to_numpy(),
            pred_unseen=best_reg_unseen_preds,
        )

        cls_specs: dict[str, list[tuple[str, Any]]] = {
            "KNN": [
                (
                    f"k={k}",
                    Pipeline(
                        [("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=k))]
                    ),
                )
                for k in (5, 11, 21)
            ],
            "Decision Tree": [
                (
                    f"max_depth={d}",
                    DecisionTreeClassifier(max_depth=d, random_state=self.random_state),
                )
                for d in (3, 5, 7)
            ],
            "Logistic Regression": [
                (
                    f"C={c}",
                    Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            (
                                "model",
                                LogisticRegression(C=c, max_iter=1000, random_state=self.random_state),
                            ),
                        ]
                    ),
                )
                for c in (0.1, 1.0, 10.0)
            ],
            "MLP Neural Network": [
                (
                    f"layers={layers}",
                    Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            (
                                "model",
                                MLPClassifier(
                                    hidden_layer_sizes=layers,
                                    alpha=1.0,
                                    max_iter=2000,
                                    tol=1e-3,
                                    random_state=self.random_state,
                                ),
                            ),
                        ]
                    ),
                )
                for layers in ((32,), (64, 32))
            ],
            "Gradient Boosting": [
                (
                    f"depth={d}, leaves={mln}",
                    HistGradientBoostingClassifier(
                        max_depth=d,
                        max_leaf_nodes=mln,
                        min_samples_leaf=30,
                        learning_rate=0.04,
                        max_iter=400,
                        l2_regularization=2.0,
                        early_stopping=True,
                        random_state=self.random_state,
                    ),
                )
                for d, mln in ((3, 15), (4, 31), (5, 31))
            ],
        }

        cls_models: dict[str, Any] = {}
        cls_results: dict[str, Any] = {}
        unseen_cls_results: dict[str, Any] = {}

        for family, variants in cls_specs.items():
            best_variant_label = ""
            best_cv_acc = -1.0
            best_fold_accs: list[float] = []
            best_estimator = None
            tuning_summary: list[dict[str, Any]] = []

            for label, estimator in variants:
                fold_accs: list[float] = []
                for tr_idx, va_idx in tscv.split(dataset.X_train):
                    estimator.fit(dataset.X_train.iloc[tr_idx], dataset.y_cls_train.iloc[tr_idx])
                    va_pred = estimator.predict(dataset.X_train.iloc[va_idx])
                    fold_accs.append(float(accuracy_score(dataset.y_cls_train.iloc[va_idx], va_pred)))

                mean_cv_acc = float(np.mean(fold_accs))
                tuning_summary.append({"param": label, "cv_accuracy": round(mean_cv_acc, 4)})
                if mean_cv_acc > best_cv_acc:
                    best_cv_acc = mean_cv_acc
                    best_variant_label = label
                    best_fold_accs = fold_accs
                    best_estimator = estimator

            assert best_estimator is not None
            calibrated = CalibratedClassifierCV(
                estimator=clone(best_estimator),
                method="sigmoid",
                cv=KFold(n_splits=5, shuffle=False),
            )
            calibrated.fit(dataset.X_train, dataset.y_cls_train)
            test_pred = calibrated.predict(dataset.X_test)
            unseen_pred = calibrated.predict(dataset.X_unseen)

            cm = confusion_matrix(dataset.y_cls_test, test_pred, labels=CLASS_LABELS)
            report = classification_report(
                dataset.y_cls_test,
                test_pred,
                labels=CLASS_LABELS,
                output_dict=True,
                zero_division=0,
            )

            cls_models[family] = calibrated
            cls_results[family] = {
                "best_param": best_variant_label,
                "accuracy": round(float(accuracy_score(dataset.y_cls_test, test_pred)), 4),
                "f1_macro": round(
                    float(f1_score(dataset.y_cls_test, test_pred, average="macro", zero_division=0)),
                    4,
                ),
                "cv_accuracy_folds": [round(v, 4) for v in best_fold_accs],
                "cv_accuracy_mean": round(best_cv_acc, 4),
                "confusion_matrix": cm.tolist(),
                "per_class": {
                    label: {
                        "precision": round(float(report[label]["precision"]), 4),
                        "recall": round(float(report[label]["recall"]), 4),
                        "f1": round(float(report[label]["f1-score"]), 4),
                        "support": int(report[label]["support"]),
                    }
                    for label in CLASS_LABELS
                },
                "tuning": tuning_summary,
            }

            unseen_cls_results[family] = {
                "accuracy": round(float(accuracy_score(dataset.y_cls_unseen, unseen_pred)), 4),
                "f1_macro": round(
                    float(f1_score(dataset.y_cls_unseen, unseen_pred, average="macro", zero_division=0)),
                    4,
                ),
            }

        best_classifier = max(
            cls_results.keys(),
            key=lambda k: (cls_results[k]["accuracy"], cls_results[k]["f1_macro"]),
        )

        karachi_mask = (dataset.test_meta["city"] == "Karachi").to_numpy()
        karachi_dates = dataset.test_meta.loc[karachi_mask, "target_date"]
        karachi_act = dataset.y_reg_test.to_numpy()[karachi_mask]
        karachi_pred = best_reg_test_preds[karachi_mask]
        karachi_cls = dataset.y_cls_test.to_numpy()[karachi_mask]

        test_predictions_sample = [
            {
                "date": pd.Timestamp(dt).strftime("%Y-%m-%d"),
                "actual_radiation": round(float(act), 2),
                "predicted_radiation": round(float(pred), 2),
                "actual_class": str(act_c),
            }
            for dt, act, pred, act_c in zip(karachi_dates, karachi_act, karachi_pred, karachi_cls)
        ]

        artifacts = {
            "feature_columns": dataset.feature_columns,
            "thresholds": dataset.thresholds,
            "doy_means": dataset.doy_means,
            "doy_yield_means": dataset.doy_yield_means,
            "regressors": reg_models,
            "yield_regressors": yield_models,
            "classifiers": cls_models,
            "default_regressor": best_reg_name,
            "best_regressor": best_reg_name,
            "best_yield_regressor": best_yield_name,
            "best_classifier": best_classifier,
            "train_radiation_sorted": np.sort(dataset.y_reg_train.to_numpy()).tolist(),
            "train_doy": dataset.train_doy.tolist(),
            "train_radiation": dataset.y_reg_train.to_numpy().tolist(),
        }

        metrics = {
            "split": {
                "train_samples": int(len(dataset.X_train)),
                "test_samples": int(len(dataset.X_test)),
                "unseen_site_samples": int(len(dataset.X_unseen)),
                "train_sites": sorted(list({"Karachi", "Lahore", "Islamabad", "Quetta"})),
                "unseen_site": "Multan",
                "train_start": dataset.train_dates.min().strftime("%Y-%m-%d"),
                "train_end": dataset.train_dates.max().strftime("%Y-%m-%d"),
                "test_start": dataset.test_dates.min().strftime("%Y-%m-%d"),
                "test_end": dataset.test_dates.max().strftime("%Y-%m-%d"),
                "class_thresholds_ratio": {
                    "poor_max": dataset.thresholds[0],
                    "ok_max": dataset.thresholds[1],
                },
            },
            "baselines": dataset.baselines,
            "unseen_baselines": dataset.unseen_baselines,
            "regression_models": reg_results,
            "unseen_regression_models": unseen_reg_results,
            "yield_models": yield_results,
            "unseen_yield_models": unseen_yield_results,
            "classification_models": cls_results,
            "unseen_classification_models": unseen_cls_results,
            "residuals": residuals,
            "default_regressor": best_reg_name,
            "best_regressor": best_reg_name,
            "best_yield_regressor": best_yield_name,
            "best_classifier": best_classifier,
            "test_predictions": test_predictions_sample,
        }

        return artifacts, metrics

    def _tune_hgb_clear_sky(
        self,
        anchor_col: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        X_unseen: pd.DataFrame,
        y_unseen: pd.Series,
        tscv: TimeSeriesSplit,
    ) -> tuple[ClearSkyRatioRegressor, dict[str, Any], dict[str, Any]]:
        grid = [
            (loss, mln, msl, l2)
            for loss in ("absolute_error", "squared_error")
            for mln in (15, 31)
            for msl in (20, 50)
            for l2 in (1.0, 5.0)
        ]

        best_cv_mae = float("inf")
        best_folds: list[float] = []
        best_params = grid[0]
        tuning_log: list[dict[str, Any]] = []

        for loss, mln, msl, l2 in grid:
            base = HistGradientBoostingRegressor(
                loss=loss,
                max_leaf_nodes=mln,
                min_samples_leaf=msl,
                l2_regularization=l2,
                learning_rate=0.04,
                max_iter=500,
                early_stopping=True,
                random_state=self.random_state,
            )
            model = ClearSkyRatioRegressor(base, anchor_col=anchor_col)
            fold_maes: list[float] = []
            for tr_idx, va_idx in tscv.split(X_train):
                model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
                preds = np.clip(model.predict(X_train.iloc[va_idx]), 0.0, None)
                fold_maes.append(float(mean_absolute_error(y_train.iloc[va_idx], preds)))
            mean_cv_mae = float(np.mean(fold_maes))
            label = f"{loss[:3]} leaves={mln} leaf={msl} l2={l2}"
            tuning_log.append({"param": label, "cv_mae": round(mean_cv_mae, 4)})
            if mean_cv_mae < best_cv_mae:
                best_cv_mae = mean_cv_mae
                best_folds = fold_maes
                best_params = (loss, mln, msl, l2)

        b_loss, b_mln, b_msl, b_l2 = best_params
        best_model = ClearSkyRatioRegressor(
            HistGradientBoostingRegressor(
                loss=b_loss,
                max_leaf_nodes=b_mln,
                min_samples_leaf=b_msl,
                l2_regularization=b_l2,
                learning_rate=0.04,
                max_iter=500,
                early_stopping=True,
                random_state=self.random_state,
            ),
            anchor_col=anchor_col,
        )
        best_model.fit(X_train, y_train)
        test_preds = np.clip(best_model.predict(X_test), 0.0, None)
        unseen_preds = np.clip(best_model.predict(X_unseen), 0.0, None)

        test_metrics = {
            "best_param": f"{b_loss}, leaves={b_mln}, min_leaf={b_msl}, l2={b_l2}",
            "mae": round(float(mean_absolute_error(y_test, test_preds)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, test_preds))), 4),
            "r2": round(float(r2_score(y_test, test_preds)), 4),
            "cv_mae_folds": [round(v, 4) for v in best_folds],
            "cv_mae_mean": round(best_cv_mae, 4),
            "tuning": tuning_log,
        }
        unseen_metrics = {
            "mae": round(float(mean_absolute_error(y_unseen, unseen_preds)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_unseen, unseen_preds))), 4),
            "r2": round(float(r2_score(y_unseen, unseen_preds)), 4),
        }
        return best_model, test_metrics, unseen_metrics

    def _eval_regressors(
        self,
        candidates: dict[str, Any],
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        X_unseen: pd.DataFrame,
        y_unseen: pd.Series,
        tscv: TimeSeriesSplit,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        models: dict[str, Any] = {}
        test_results: dict[str, Any] = {}
        unseen_results: dict[str, Any] = {}

        for name, estimator in candidates.items():
            fold_maes: list[float] = []
            for tr_idx, va_idx in tscv.split(X_train):
                estimator.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
                preds = estimator.predict(X_train.iloc[va_idx])
                fold_maes.append(float(mean_absolute_error(y_train.iloc[va_idx], preds)))

            estimator.fit(X_train, y_train)
            test_preds = np.clip(estimator.predict(X_test), 0.0, None)
            unseen_preds = np.clip(estimator.predict(X_unseen), 0.0, None)

            models[name] = estimator
            test_results[name] = {
                "mae": round(float(mean_absolute_error(y_test, test_preds)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_test, test_preds))), 4),
                "r2": round(float(r2_score(y_test, test_preds)), 4),
                "cv_mae_folds": [round(v, 4) for v in fold_maes],
                "cv_mae_mean": round(float(np.mean(fold_maes)), 4),
            }
            unseen_results[name] = {
                "mae": round(float(mean_absolute_error(y_unseen, unseen_preds)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_unseen, unseen_preds))), 4),
                "r2": round(float(r2_score(y_unseen, unseen_preds)), 4),
            }

        return models, test_results, unseen_results

    @staticmethod
    def _compute_residual_diagnostics(
        test_meta: pd.DataFrame,
        y_test: np.ndarray,
        pred_test: np.ndarray,
        unseen_meta: pd.DataFrame,
        y_unseen: np.ndarray,
        pred_unseen: np.ndarray,
    ) -> dict[str, Any]:
        combined_meta = pd.concat([test_meta, unseen_meta], axis=0).reset_index(drop=True)
        y_all = np.concatenate([y_test, y_unseen])
        p_all = np.concatenate([pred_test, pred_unseen])
        combined_meta["actual"] = y_all
        combined_meta["pred"] = p_all
        combined_meta["error"] = y_all - p_all
        combined_meta["abs_error"] = np.abs(combined_meta["error"])

        months = pd.to_datetime(combined_meta["target_date"]).dt.month
        combined_meta["season"] = np.where(
            months.isin([12, 1, 2]),
            "Winter",
            np.where(
                months.isin([3, 4, 5]),
                "Spring",
                np.where(months.isin([6, 7, 8, 9]), "Monsoon", "Autumn"),
            ),
        )
        combined_meta["sky"] = np.where(
            combined_meta["today_cloud"] < 25.0,
            "Clear (<25%)",
            np.where(combined_meta["today_cloud"] <= 60.0, "Partly Cloudy", "Cloudy (>60%)"),
        )

        def summarize(group_col: str, order: list[str] | None = None) -> list[dict[str, Any]]:
            rows = []
            keys = order or sorted(combined_meta[group_col].unique().tolist())
            for key in keys:
                sub = combined_meta[combined_meta[group_col] == key]
                if len(sub) == 0:
                    continue
                rows.append(
                    {
                        "group": str(key),
                        "count": int(len(sub)),
                        "mae": round(float(sub["abs_error"].mean()), 3),
                        "bias": round(float(sub["error"].mean()), 3),
                        "r2": round(float(r2_score(sub["actual"], sub["pred"])), 3),
                    }
                )
            return rows

        return {
            "by_season": summarize("season", ["Winter", "Spring", "Monsoon", "Autumn"]),
            "by_sky": summarize("sky", ["Clear (<25%)", "Partly Cloudy", "Cloudy (>60%)"]),
            "by_site": summarize("city", ["Karachi", "Lahore", "Islamabad", "Quetta", "Multan"]),
        }

    @staticmethod
    def save_artifacts(
        artifacts: dict[str, Any],
        metrics: dict[str, Any],
        artifacts_path: Path,
        metrics_path: Path,
    ) -> None:
        artifacts_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifacts, artifacts_path)
        with metrics_path.open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)

    @staticmethod
    def load_artifacts(artifacts_path: Path) -> dict[str, Any]:
        return joblib.load(artifacts_path)

    @staticmethod
    def load_metrics(metrics_path: Path) -> dict[str, Any]:
        with metrics_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
