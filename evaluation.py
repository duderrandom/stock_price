"""
Evaluation module.

Runs all available models (LSTM, Random Forest, XGBoost) on the same
train/test split, collects metrics, and produces a comparative summary.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

import joblib
import os

import config
from data_ingestion import fetch_data
from feature_engineering import engineer_features, split_data
from models import lstm_model, rf_model, xgboost_model

ENSEMBLE_PATH = os.path.join(config.OUTPUT_DIR, "ensemble_weights.joblib")


@dataclass
class ModelResult:
    """Container for a single model's evaluation output."""

    name: str
    metrics: dict[str, float]
    train_time: float
    predictions: np.ndarray | None = None
    model: Any = field(default=None, repr=False)


def _evaluate_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
) -> ModelResult:
    train_start = time.perf_counter()

    train_loader, test_loader = lstm_model.create_dataloaders(
        X_train, y_train, X_test, y_test
    )
    model = lstm_model.load_lstm_model(input_dim=len(feature_names))
    if model is None:
        model = lstm_model.LSTMModel(input_dim=len(feature_names))
        model = lstm_model.train_lstm(model, train_loader, test_loader)
        lstm_model.save_lstm_model(model)

    preds = lstm_model.predict(model, test_loader)
    lookback = config.LSTM_LOOKBACK
    y_aligned = y_test[lookback:]

    mae = float(np.mean(np.abs(y_aligned - preds)))
    mse = float(np.mean((y_aligned - preds) ** 2))
    rmse = float(np.sqrt(mse))
    r2 = float(
        1
        - np.sum((y_aligned - preds) ** 2)
        / np.sum((y_aligned - np.mean(y_aligned)) ** 2)
    )
    mape = float(np.mean(np.abs((y_aligned - preds) / y_aligned)) * 100)
    directional_accuracy = float(np.mean(np.sign(y_aligned[1:] - y_aligned[:-1]) == np.sign(preds[1:] - preds[:-1])) * 100)

    train_time = time.perf_counter() - train_start

    return ModelResult(
        name="LSTM",
        metrics={"mae": mae, "mse": mse, "rmse": rmse, "r2": r2, "mape": mape, "directional_accuracy": directional_accuracy},
        train_time=train_time,
        predictions=preds,
        model=model,
    )


def _evaluate_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> ModelResult:
    train_start = time.perf_counter()

    model, scaler = rf_model.load_rf_model()
    if model is None or scaler is None:
        model = rf_model.create_rf_model()
        model, scaler = rf_model.train_rf(model, X_train, y_train)
        rf_model.save_rf_model(model, scaler)

    metrics = rf_model.evaluate_rf(model, scaler, X_test, y_test)
    preds = rf_model.predict_rf(model, scaler, X_test)

    train_time = time.perf_counter() - train_start

    return ModelResult(
        name="RandomForest",
        metrics=metrics,
        train_time=train_time,
        predictions=preds,
        model=model,
    )


def _evaluate_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> ModelResult:
    train_start = time.perf_counter()

    model, scaler = xgboost_model.load_xgb_model()
    if model is None:
        model = xgboost_model.create_xgb_model()
        split_idx = int(len(X_train) * 0.8)
        X_tr, X_val = X_train[:split_idx], X_train[split_idx:]
        y_tr, y_val = y_train[:split_idx], y_train[split_idx:]
        eval_set = [(X_val, y_val)]
        model, scaler = xgboost_model.train_xgb(model, X_tr, y_tr, eval_set=eval_set)
        xgboost_model.save_xgb_model(model, scaler)

    metrics = xgboost_model.evaluate_xgb(model, scaler, X_test, y_test)
    preds = xgboost_model.predict_xgb(model, scaler, X_test)

    train_time = time.perf_counter() - train_start

    return ModelResult(
        name="XGBoost",
        metrics=metrics,
        train_time=train_time,
        predictions=preds,
        model=model,
    )


def run_all_evaluations(
    df: pd.DataFrame | None = None,
    target_col: str = "Close",
    test_size: float = config.TEST_SPLIT,
) -> pd.DataFrame:
    """Run every model on the same dataset and return a comparison DataFrame.

    Args:
        df: Feature-engineered DataFrame. Fetched and processed automatically
            if None.
        target_col: Name of the target column.
        test_size: Fraction of data reserved for testing.

    Returns:
        DataFrame with metrics for each model.
    """
    if df is None:
        print("[evaluation] Fetching and engineering data ...")
        raw = fetch_data()
        df = engineer_features(raw)

    X_train, X_test, y_train, y_test, feature_names = split_data(
        df, target_col=target_col, test_size=test_size
    )

    X_tr = X_train.values
    X_te = X_test.values
    y_tr = y_train.values
    y_te = y_test.values

    results: list[ModelResult] = []

    print("\n[evaluation] Evaluating Random Forest ...")
    results.append(_evaluate_rf(X_tr, y_tr, X_te, y_te))

    print("\n[evaluation] Evaluating XGBoost ...")
    results.append(_evaluate_xgb(X_tr, y_tr, X_te, y_te))

    print("\n[evaluation] Evaluating LSTM ...")
    results.append(_evaluate_lstm(X_tr, y_tr, X_te, y_te, feature_names))

    print("\n[evaluation] Evaluating Ensemble ...")
    results.append(_evaluate_ensemble(X_tr, y_tr, X_te, y_te, feature_names))

    comparison = []
    for res in results:
        row = {
            "model": res.name,
            "mae": res.metrics["mae"],
            "mse": res.metrics["mse"],
            "rmse": res.metrics["rmse"],
            "r2": res.metrics["r2"],
            "mape": res.metrics.get("mape", float("nan")),
            "dir_acc": res.metrics.get("directional_accuracy", float("nan")),
            "train_time_sec": round(res.train_time, 3),
        }
        comparison.append(row)

    comparison_df = pd.DataFrame(comparison).set_index("model")

    print("\n[evaluation] Comparison complete.")
    return comparison_df, results


def _evaluate_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
) -> ModelResult:
    train_start = time.perf_counter()

    results_map = {}
    results_map["RandomForest"] = _evaluate_rf(X_train, y_train, X_test, y_test)
    results_map["XGBoost"] = _evaluate_xgb(X_train, y_train, X_test, y_test)
    results_map["LSTM"] = _evaluate_lstm(X_train, y_train, X_test, y_test, feature_names)

    lookback = config.LSTM_LOOKBACK
    y_aligned = y_test[lookback:]

    weights = None
    if os.path.exists(ENSEMBLE_PATH):
        weights = joblib.load(ENSEMBLE_PATH)
        print(f"[evaluation] Loaded ensemble weights from {ENSEMBLE_PATH}")
    else:
        inv_rmse = {}
        for name, res in results_map.items():
            if res.predictions is not None and len(res.predictions) > 0:
                inv_rmse[name] = 1.0 / (res.metrics["rmse"] + 1e-6)
        total = sum(inv_rmse.values())
        weights = {name: w / total for name, w in inv_rmse.items()}
        os.makedirs(os.path.dirname(ENSEMBLE_PATH), exist_ok=True)
        joblib.dump(weights, ENSEMBLE_PATH)
        print(f"[evaluation] Saved ensemble weights to {ENSEMBLE_PATH}")

    aligned_preds = {}
    target_len = len(y_aligned)
    for name, res in results_map.items():
        if res.predictions is not None and len(res.predictions) > 0:
            preds = res.predictions
            if len(preds) != target_len:
                preds = preds[-target_len:]
            aligned_preds[name] = preds

    ensemble_preds = np.zeros(target_len)
    for name, w in weights.items():
        if name in aligned_preds:
            ensemble_preds += w * aligned_preds[name]

    mae = float(np.mean(np.abs(y_aligned - ensemble_preds)))
    mse = float(np.mean((y_aligned - ensemble_preds) ** 2))
    rmse = float(np.sqrt(mse))
    r2 = float(
        1
        - np.sum((y_aligned - ensemble_preds) ** 2)
        / np.sum((y_aligned - np.mean(y_aligned)) ** 2)
    )
    mape = float(np.mean(np.abs((y_aligned - ensemble_preds) / y_aligned)) * 100)
    directional_accuracy = float(np.mean(np.sign(y_aligned[1:] - y_aligned[:-1]) == np.sign(ensemble_preds[1:] - ensemble_preds[:-1])) * 100)

    train_time = time.perf_counter() - train_start

    return ModelResult(
        name="Ensemble",
        metrics={"mae": mae, "mse": mse, "rmse": rmse, "r2": r2, "mape": mape, "directional_accuracy": directional_accuracy},
        train_time=train_time,
        predictions=ensemble_preds,
        model=None,
    )


def best_model(comparison_df: pd.DataFrame) -> str:
    """Return the name of the best model by RMSE (lower is better).

    Args:
        comparison_df: Output of ``run_all_evaluations``.

    Returns:
        Model name with the lowest RMSE.
    """
    best_idx = comparison_df["rmse"].idxmin()
    return str(best_idx)


if __name__ == "__main__":
    print("[evaluation] Starting model comparison pipeline ...")
    comparison, results = run_all_evaluations()

    print("\n[evaluation] Final results:")
    print(comparison.to_string())

    print(f"\n[evaluation] Best model (lowest RMSE): {best_model(comparison)}")