"""
XGBoost model module.

Builds and trains an XGBoost regressor for time-series forecasting
of the NIFTY 50 Close price using tabular feature vectors.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor, callback

import config
import joblib
import os


MODEL_PATH = os.path.join(config.OUTPUT_DIR, "xgb_model.joblib")
SCALER_PATH = os.path.join(config.OUTPUT_DIR, "xgb_scaler.joblib")


def save_xgb_model(model: XGBRegressor, scaler: StandardScaler, model_path: str = MODEL_PATH) -> None:
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler}, model_path)
    print(f"[xgb_model] Model and scaler saved to {model_path}")


def load_xgb_model(model_path: str = MODEL_PATH) -> tuple[XGBRegressor | None, StandardScaler | None]:
    if os.path.exists(model_path):
        print(f"[xgb_model] Loading model and scaler from {model_path}")
        data = joblib.load(model_path)
        return data["model"], data["scaler"]
    return None, None


def create_xgb_model() -> XGBRegressor:
    """Instantiate an XGBoost regressor using project config.

    Returns:
        Configured (untrained) XGBRegressor.
    """
    model = XGBRegressor(
        n_estimators=config.XGB_N_ESTIMATORS,
        learning_rate=config.XGB_LEARNING_RATE,
        max_depth=config.XGB_MAX_DEPTH,
        random_state=config.XGB_RANDOM_STATE,
        n_jobs=-1,
    )
    print(
        f"[xgb_model] Created XGBRegressor "
        f"(n_estimators={config.XGB_N_ESTIMATORS}, "
        f"learning_rate={config.XGB_LEARNING_RATE}, "
        f"max_depth={config.XGB_MAX_DEPTH}, "
        f"random_state={config.XGB_RANDOM_STATE})"
    )
    return model


def train_xgb(
    model: XGBRegressor,
    X_train: np.ndarray,
    y_train: np.ndarray,
    eval_set: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[XGBRegressor, StandardScaler]:
    """Fit the XGBoost model on training data.

    Args:
        model: XGBRegressor instance from ``create_xgb_model``.
        X_train: Training feature matrix.
        y_train: Training target vector.
        eval_set: Optional validation list for early stopping.

    Returns:
        Trained model and fitted scaler.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    fit_params: dict = {}
    if eval_set is not None:
        fit_params["eval_set"] = [(scaler.transform(X_val), y_val) for X_val, y_val in eval_set]
        fit_params["verbose"] = False

    model.fit(X_train_scaled, y_train, **fit_params)
    print(
        f"[xgb_model] Training complete. "
        f"Best iteration: {model.best_iteration if hasattr(model, 'best_iteration') and model.best_iteration is not None else config.XGB_N_ESTIMATORS}"
    )
    return model, scaler


def predict_xgb(
    model: XGBRegressor,
    scaler: StandardScaler,
    X: np.ndarray,
) -> np.ndarray:
    """Generate predictions from a trained XGBoost model.

    Args:
        model: Trained XGBRegressor.
        scaler: Fitted StandardScaler.
        X: Feature matrix to predict on.

    Returns:
        NumPy array of predicted values.
    """
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)
    print(f"[xgb_model] Generated {len(preds)} predictions.")
    return preds


def evaluate_xgb(
    model: XGBRegressor,
    scaler: StandardScaler,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    """Compute regression metrics on the test set.

    Args:
        model: Trained XGBRegressor.
        scaler: Fitted StandardScaler.
        X_test: Test feature matrix.
        y_test: True test target values.

    Returns:
        Dictionary with keys ``mae``, ``mse``, ``rmse``, ``r2``, ``mape``, ``directional_accuracy``.
    """
    preds = predict_xgb(model, scaler, X_test)

    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, preds)
    mape = float(np.mean(np.abs((y_test - preds) / y_test)) * 100)
    directional_accuracy = float(np.mean(np.sign(y_test[1:] - y_test[:-1]) == np.sign(preds[1:] - preds[:-1])) * 100)

    metrics = {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "mape": mape,
        "directional_accuracy": directional_accuracy,
    }

    print(
        f"[xgb_model] Evaluation -> MAE: {mae:.4f} | "
        f"MSE: {mse:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f} | "
        f"MAPE: {mape:.2f}% | Dir Acc: {directional_accuracy:.2f}%"
    )
    return metrics


if __name__ == "__main__":
    from data_ingestion import fetch_data
    from feature_engineering import engineer_features, split_data

    raw = fetch_data()
    df = engineer_features(raw)
    X_tr, X_te, y_tr, y_te, feat_names = split_data(df)

    model = create_xgb_model()
    model, scaler = train_xgb(model, X_tr.values, y_tr.values)
    save_xgb_model(model, scaler)
    metrics = evaluate_xgb(model, scaler, X_te.values, y_te.values)

    print("\nSample predictions vs actual (first 5):")
    preds = predict_xgb(model, scaler, X_te.values)
    for i in range(5):
        print(
            f"  Predicted: {preds[i]:.2f} | Actual: {y_te.iloc[i]:.2f}"
        )