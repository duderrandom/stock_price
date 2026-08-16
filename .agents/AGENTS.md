# Stock Market Prediction Project — Rules

## Project Overview
End-to-end ML pipeline to predict NIFTY 50 closing prices using LSTM, Random Forest, and XGBoost, with an interactive Plotly HTML dashboard.

## Environment
- **Python**: 3.14.2
- **Virtual Environment**: `C:\Users\Ekaksh\stock_predict_venv\`
- **Interpreter**: `C:\Users\Ekaksh\stock_predict_venv\Scripts\python.exe`
- **pip**: `C:\Users\Ekaksh\stock_predict_venv\Scripts\pip.exe`
- **OneDrive Constraint**: Cannot create subdirectories via `os.makedirs` or `mkdir` inside this project path due to OneDrive sync locks. Use `write_to_file` tool for file creation, and place runtime output directories (like `output/`) carefully.

## Coding Standards
- Use type hints on all function signatures.
- Every module must have a module-level docstring.
- Every public function must have a docstring with Args/Returns.
- Keep functions focused — one function, one responsibility.
- No hardcoded values in logic files — all tunables go in `config.py`.
- Use `if __name__ == "__main__"` guards in every module for standalone testing.

## Data Handling
- Fetch data via `yfinance` only; no manual CSV downloads.
- Cache downloaded data to `output/data/` as CSV to avoid repeated API calls.
- Use time-based train/test splits only (no random shuffling for time series).
- Drop NaN rows created by rolling window features; never forward-fill engineered features.

## Model Training
- Scale features with `MinMaxScaler` fitted on training data only — transform test data with the same scaler.
- LSTM input must be reshaped to 3D `(samples, timesteps, features)`.
- Use `EarlyStopping` for LSTM and `early_stopping_rounds` for XGBoost.
- Set `random_state=42` on all stochastic models for reproducibility.

## Evaluation
- Metrics: RMSE, MAE, MAPE, R².
- Always evaluate on the **test set only** (no training set metrics in reports).
- Report predictions in original scale (inverse-transform after prediction).

## Dashboard
- Output a single self-contained `output/dashboard.html` using Plotly.
- Use a dark theme for all charts.
- Dashboard must work offline (no CDN dependencies in the HTML).

## Dependencies
- Pin minimum versions in `requirements.txt`.
- Only use: `yfinance`, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `tensorflow`, `plotly`.
