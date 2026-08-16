"""
Random Forest model module.

Builds and trains a Random Forest regressor for time-series forecasting
of the NIFTY 50 Close price using tabular feature vectors.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

import config
import joblib
import os


MODEL_PATH = os.path.join(config.OUTPUT_DIR, "rf_model.joblib")
SCALER_PATH = os.path.join(config.OUTPUT_DIR, "rf_scaler.joblib")


def save_rf_model(model: RandomForestRegressor, scaler: StandardScaler, model_path: str = MODEL_PATH, scaler_path: str = SCALER_PATH) -> None:
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler}, model_path)
    print(f"[rf_model] Model and scaler saved to {model_path}")


def load_rf_model(model_path: str = MODEL_PATH) -> tuple[RandomForestRegressor | None, StandardScaler | None]:
    if os.path.exists(model_path):
        print(f"[rf_model] Loading model and scaler from {model_path}")
        data = joblib.load(model_path)
        if isinstance(data, dict):
            return data.get("model"), data.get("scaler")
        return data, None
    return None, None


def create_rf_model() -> RandomForestRegressor:
    """Instantiate a Random Forest regressor using project config.

    Returns:
        Configured (untrained) RandomForestRegressor.
    """
    model = RandomForestRegressor(
        n_estimators=config.RF_N_ESTIMATORS,
        random_state=config.RF_RANDOM_STATE,
        n_jobs=-1,
    )
    print(
        f"[rf_model] Created RandomForestRegressor "
        f"(n_estimators={config.RF_N_ESTIMATORS}, "
        f"random_state={config.RF_RANDOM_STATE})"
    )
    return model


def train_rf(
    model: RandomForestRegressor,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[RandomForestRegressor, StandardScaler]:
    """Fit the Random Forest model on training data.

    Args:
        model: RandomForestRegressor instance from ``create_rf_model``.
        X_train: Training feature matrix.
        y_train: Training target vector.

    Returns:
        Trained model and fitted scaler.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    model.fit(X_train_scaled, y_train)
    print(
        f"[rf_model] Training complete. "
        f"Number of trees: {model.n_estimators}"
    )
    return model, scaler


def predict_rf(
    model: RandomForestRegressor,
    scaler: StandardScaler,
    X: np.ndarray,
) -> np.ndarray:
    """Generate predictions from a trained Random Forest model.

    Args:
        model: Trained RandomForestRegressor.
        scaler: Fitted StandardScaler.
        X: Feature matrix to predict on.

    Returns:
        NumPy array of predicted values.
    """
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)
    print(f"[rf_model] Generated {len(preds)} predictions.")
    return preds


def evaluate_rf(
    model: RandomForestRegressor,
    scaler: StandardScaler,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    """Compute regression metrics on the test set.

    Args:
        model: Trained RandomForestRegressor.
        scaler: Fitted StandardScaler.
        X_test: Test feature matrix.
        y_test: True test target values.

    Returns:
        Dictionary with keys ``mae``, ``mse``, ``rmse``, ``r2``, ``mape``, ``directional_accuracy``.
    """
    preds = predict_rf(model, scaler, X_test)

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
        f"[rf_model] Evaluation -> MAE: {mae:.4f} | "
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

    model = create_rf_model()
    model, scaler = train_rf(model, X_tr.values, y_tr.values)
    save_rf_model(model, scaler)
    metrics = evaluate_rf(model, scaler, X_te.values, y_te.values)

    print("\nSample predictions vs actual (first 5):")
    preds = predict_rf(model, scaler, X_te.values)
    for i in range(5):
        print(
            f"  Predicted: {preds[i]:.2f} | Actual: {y_te.iloc[i]:.2f}"
        )