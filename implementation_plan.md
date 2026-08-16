# Stock Market Trend Prediction — End-to-End ML Project

Predict NIFTY 50 closing prices using historical data fetched via `yfinance`, with three ML models (LSTM, Random Forest, XGBoost) compared side-by-side, and results visualized in an interactive Plotly HTML dashboard.

## Architecture Overview

```mermaid
graph LR
    A["Data Ingestion<br/>(yfinance)"] --> B["EDA & Visualization"]
    B --> C["Feature Engineering<br/>(SMA, EMA, RSI, MACD,<br/>Bollinger Bands, Lag Features)"]
    C --> D["Train/Test Split<br/>(time-based, 80/20)"]
    D --> E1["LSTM"]
    D --> E2["Random Forest"]
    D --> E3["XGBoost"]
    E1 --> F["Evaluation<br/>(RMSE, MAE, MAPE, R²)"]
    E2 --> F
    E3 --> F
    F --> G["Interactive Plotly<br/>HTML Dashboard"]
```

## Project Structure

```
stock_market_predict/
├── main.py                  # Entry point — orchestrates the full pipeline
├── config.py                # All configurable parameters (ticker, dates, hyperparams)
├── data_ingestion.py        # Fetch & cache data via yfinance
├── eda.py                   # Exploratory Data Analysis + Plotly visualizations
├── feature_engineering.py   # Technical indicators & lag features
├── models/
│   ├── __init__.py
│   ├── lstm_model.py        # LSTM (TensorFlow/Keras)
│   ├── rf_model.py          # Random Forest (scikit-learn)
│   └── xgboost_model.py     # XGBoost
├── evaluation.py            # Metrics computation + comparison table
├── dashboard.py             # Interactive Plotly HTML dashboard
├── requirements.txt         # All dependencies
└── output/                  # Generated at runtime
    ├── dashboard.html       # The main interactive dashboard
    └── data/                # Cached CSV data
```

---

## Proposed Changes

### 1. Configuration — `config.py`

> [!NOTE]
> All tunable parameters in one place so the user can easily customize without editing logic.

| Parameter | Default | Purpose |
|---|---|---|
| `TICKER` | `^NSEI` | NIFTY 50 Yahoo Finance symbol |
| `START_DATE` | `2015-01-01` | Training data start |
| `END_DATE` | `2025-12-31` | Training data end |
| `TEST_SPLIT` | `0.2` | 20% most recent data for testing |
| `LSTM_LOOKBACK` | `60` | 60-day sliding window for LSTM |
| `LSTM_EPOCHS` | `50` | Training epochs |
| `LSTM_BATCH_SIZE` | `32` | Batch size |
| `RF_N_ESTIMATORS` | `200` | Random Forest trees |
| `XGB_N_ESTIMATORS` | `200` | XGBoost rounds |
| `XGB_LEARNING_RATE` | `0.05` | XGBoost learning rate |

---

### 2. Data Ingestion — `data_ingestion.py`

#### [NEW] [data_ingestion.py](file:///c:/Users/Ekaksh/OneDrive/Documents/projects/stock_market_predict/data_ingestion.py)

- Fetch NIFTY 50 OHLCV data using `yfinance` with configurable date range
- Cache downloaded data to `output/data/nifty50_raw.csv` to avoid re-downloading
- Handle missing data: forward-fill for holidays, drop remaining NaNs
- Return a clean `pandas.DataFrame` indexed by date

---

### 3. Exploratory Data Analysis — `eda.py`

#### [NEW] [eda.py](file:///c:/Users/Ekaksh/OneDrive/Documents/projects/stock_market_predict/eda.py)

Generate Plotly figures (returned for embedding in the dashboard):

| Chart | What It Shows |
|---|---|
| **Candlestick Chart** | Full OHLC price history |
| **Volume Bar Chart** | Trading volume over time |
| **Distribution Plot** | Histogram of daily returns |
| **Correlation Heatmap** | Correlation between OHLCV columns |
| **Rolling Volatility** | 30-day rolling std of returns |

---

### 4. Feature Engineering — `feature_engineering.py`

#### [NEW] [feature_engineering.py](file:///c:/Users/Ekaksh/OneDrive/Documents/projects/stock_market_predict/feature_engineering.py)

Compute technical indicators and derived features:

| Feature | Formula / Library | Purpose |
|---|---|---|
| **SMA (7, 21, 50)** | `df['Close'].rolling(n).mean()` | Short/mid/long-term trend |
| **EMA (12, 26)** | `df['Close'].ewm(span=n)` | Exponential trend |
| **RSI (14)** | Wilder's formula (manual) | Momentum oscillator |
| **MACD + Signal** | EMA(12) − EMA(26), Signal = EMA(9 of MACD) | Trend reversal |
| **Bollinger Bands** | SMA(20) ± 2×rolling_std(20) | Volatility envelope |
| **Daily Return** | `pct_change()` | Day-over-day change |
| **Lag Features** | Close_{t-1}, Close_{t-3}, Close_{t-7} | Autoregressive context |
| **Volume SMA** | 20-day rolling mean of Volume | Volume trend |

> All indicators computed from scratch (no external TA library) so the user can learn the math.

After feature generation, drop rows with NaN (from rolling windows), then split into **train/test by time** (no shuffle — critical for time series).

---

### 5. Models

#### [NEW] [models/lstm_model.py](file:///c:/Users/Ekaksh/OneDrive/Documents/projects/stock_market_predict/models/lstm_model.py)

- Scale features with `MinMaxScaler` (fitted on train only)
- Create 3D sequences with a sliding window of `LSTM_LOOKBACK` days
- Architecture: `LSTM(128) → Dropout(0.2) → LSTM(64) → Dropout(0.2) → Dense(32) → Dense(1)`
- Compile with `Adam` optimizer, `MSE` loss
- Train with `EarlyStopping(patience=10)` to prevent overfitting
- Inverse-transform predictions for evaluation in original scale

#### [NEW] [models/rf_model.py](file:///c:/Users/Ekaksh/OneDrive/Documents/projects/stock_market_predict/models/rf_model.py)

- Use all engineered features (no sequence reshaping needed)
- `RandomForestRegressor(n_estimators=200, random_state=42)`
- Extract and return `feature_importances_` for the dashboard

#### [NEW] [models/xgboost_model.py](file:///c:/Users/Ekaksh/OneDrive/Documents/projects/stock_market_predict/models/xgboost_model.py)

- `XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6)`
- Use `early_stopping_rounds=20` with eval set
- Extract and return `feature_importances_` for the dashboard

---

### 6. Evaluation — `evaluation.py`

#### [NEW] [evaluation.py](file:///c:/Users/Ekaksh/OneDrive/Documents/projects/stock_market_predict/evaluation.py)

Compute for each model:

| Metric | Formula | Interpretation |
|---|---|---|
| **RMSE** | √(mean(ŷ−y)²) | Penalizes large errors |
| **MAE** | mean(\|ŷ−y\|) | Average absolute error |
| **MAPE** | mean(\|ŷ−y\|/y) × 100 | Percentage error |
| **R²** | 1 − SS_res/SS_tot | Explained variance |

Return a structured dictionary for each model to feed into the dashboard.

---

### 7. Interactive Dashboard — `dashboard.py`

#### [NEW] [dashboard.py](file:///c:/Users/Ekaksh/OneDrive/Documents/projects/stock_market_predict/dashboard.py)

A single self-contained **HTML file** (`output/dashboard.html`) using `plotly` with these tabs/sections:

| Section | Content |
|---|---|
| **📈 EDA** | Candlestick, volume, return distribution, correlation heatmap |
| **🔧 Features** | Overlay of SMA, EMA, Bollinger Bands, RSI, MACD on price |
| **🤖 Predictions** | Actual vs. Predicted for each model on the test set |
| **📊 Model Comparison** | Bar chart of RMSE/MAE/MAPE/R² across all 3 models |
| **🏆 Feature Importance** | Top-15 features for RF and XGBoost (side-by-side) |

The dashboard will use Plotly `make_subplots` and be styled with a dark theme for a premium look.

---

### 8. Entry Point — `main.py`

#### [MODIFY] [main.py](file:///c:/Users/Ekaksh/OneDrive/Documents/projects/stock_market_predict/main.py)

Orchestrate the full pipeline:

```python
# Pseudocode
1. Load config
2. Fetch data (data_ingestion)
3. Run EDA (eda) → collect figures
4. Engineer features (feature_engineering) → get train/test splits
5. Train LSTM, RF, XGBoost → collect predictions
6. Evaluate all models (evaluation) → collect metrics
7. Build dashboard (dashboard) → write output/dashboard.html
8. Print summary & open dashboard
```

---

### 9. Dependencies — `requirements.txt`

#### [NEW] [requirements.txt](file:///c:/Users/Ekaksh/OneDrive/Documents/projects/stock_market_predict/requirements.txt)

```
yfinance>=0.2.31
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
xgboost>=2.0
tensorflow>=2.15
plotly>=5.18
kaleido>=0.2.1
```

---

## Verification Plan

### Automated Tests
```bash
pip install -r requirements.txt
python main.py
```

### Manual Verification
- Confirm `output/dashboard.html` is generated and opens in a browser
- Verify all 6 dashboard sections render correctly (EDA, features, predictions ×3, comparison, importance)
- Check that metrics are printed to the console
- Verify no look-ahead bias in the train/test split (test set is strictly after train set)

> [!IMPORTANT]
> **Disclaimer**: This project is for educational purposes. Stock market prediction models should not be used for actual trading decisions without extensive validation and risk management.
