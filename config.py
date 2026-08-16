"""
Configuration module for the Stock Market Prediction project.

All tunable hyperparameters, date ranges, and file paths are defined here
so that no magic numbers appear in the logic modules.
"""

import os

# ─── Data Ingestion ───────────────────────────────────────────────────────────
TICKER: str = "^NSEI"                  # NIFTY 50 Yahoo Finance symbol
START_DATE: str = "2010-01-01"         # Training data start
END_DATE: str = "2026-08-14"          # Training data end

NIFTY50_TICKERS: list[str] = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS", "LT.NS",
    "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS", "TITAN.NS",
    "BAJFINANCE.NS", "HCLTECH.NS", "ADANIPORTS.NS", "NESTLEIND.NS", "WIPRO.NS",
    "TATAMOTORS.NS", "ITC.NS", "ULTRACEMCO.NS", "POWERGRID.NS", "NTPC.NS",
    "TECHM.NS", "BAJAJFINSV.NS", "ONGC.NS", "M&M.NS", "TATASTEEL.NS",
    "JSWSTEEL.NS", "CIPLA.NS", "DRREDDY.NS", "BPCL.NS", "GRASIM.NS",
    "HDFCLIFE.NS", "SBILIFE.NS", "HEROMOTOCO.NS", "EICHERMOT.NS", "DIVISLAB.NS",
    "BRITANNIA.NS", "COALINDIA.NS", "IOC.NS", "INDUSINDBK.NS", "HINDALCO.NS",
    "ADANIENT.NS", "APOLLOHOSP.NS", "TATACONSUM.NS", "UPL.NS", "LTIM.NS",
]

NIFTY50_COMPANY_NAMES: dict[str, str] = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "HDFCBANK.NS": "HDFC Bank",
    "INFY.NS": "Infosys",
    "ICICIBANK.NS": "ICICI Bank",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "SBIN.NS": "State Bank of India",
    "BHARTIARTL.NS": "Bharti Airtel",
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "LT.NS": "Larsen & Toubro",
    "AXISBANK.NS": "Axis Bank",
    "ASIANPAINT.NS": "Asian Paints",
    "MARUTI.NS": "Maruti Suzuki",
    "SUNPHARMA.NS": "Sun Pharmaceutical",
    "TITAN.NS": "Titan Company",
    "BAJFINANCE.NS": "Bajaj Finance",
    "HCLTECH.NS": "HCL Technologies",
    "ADANIPORTS.NS": "Adani Ports",
    "NESTLEIND.NS": "Nestle India",
    "WIPRO.NS": "Wipro",
    "TATAMOTORS.NS": "Tata Motors",
    "ITC.NS": "ITC Limited",
    "ULTRACEMCO.NS": "UltraTech Cement",
    "POWERGRID.NS": "Power Grid Corporation",
    "NTPC.NS": "NTPC Limited",
    "TECHM.NS": "Tech Mahindra",
    "BAJAJFINSV.NS": "Bajaj Finserv",
    "ONGC.NS": "Oil & Natural Gas Corp",
    "M&M.NS": "Mahindra & Mahindra",
    "TATASTEEL.NS": "Tata Steel",
    "JSWSTEEL.NS": "JSW Steel",
    "CIPLA.NS": "Cipla",
    "DRREDDY.NS": "Dr Reddys Labs",
    "BPCL.NS": "Bharat Petroleum",
    "GRASIM.NS": "Grasim Industries",
    "HDFCLIFE.NS": "HDFC Life Insurance",
    "SBILIFE.NS": "SBI Life Insurance",
    "HEROMOTOCO.NS": "Hero MotoCorp",
    "EICHERMOT.NS": "Eicher Motors",
    "DIVISLAB.NS": "Divis Laboratories",
    "BRITANNIA.NS": "Britannia Industries",
    "COALINDIA.NS": "Coal India",
    "IOC.NS": "Indian Oil Corporation",
    "INDUSINDBK.NS": "IndusInd Bank",
    "HINDALCO.NS": "Hindalco Industries",
    "ADANIENT.NS": "Adani Enterprises",
    "APOLLOHOSP.NS": "Apollo Hospitals",
    "TATACONSUM.NS": "Tata Consumer Products",
    "UPL.NS": "UPL Limited",
    "LTIM.NS": "LTIMindtree",
}

# ─── Train / Test Split ──────────────────────────────────────────────────────
TEST_SPLIT: float = 0.2               # 20 % most-recent data for testing

# ─── Feature Engineering ─────────────────────────────────────────────────────
SMA_WINDOWS: list[int] = [7, 21, 50]          # Simple Moving Average periods
EMA_SPANS: list[int] = [12, 26]               # Exponential Moving Average spans
RSI_PERIOD: int = 14                          # Relative Strength Index lookback
MACD_FAST: int = 12                           # MACD fast EMA span
MACD_SLOW: int = 26                           # MACD slow EMA span
MACD_SIGNAL: int = 9                          # MACD signal line EMA span
BOLLINGER_WINDOW: int = 20                    # Bollinger Bands rolling window
BOLLINGER_STD: int = 2                        # Bollinger Bands std multiplier
LAG_DAYS: list[int] = [1, 3, 7]              # Lag feature offsets
VOLUME_SMA_WINDOW: int = 20                   # Volume SMA rolling window

# ─── LSTM Hyperparameters ─────────────────────────────────────────────────────
LSTM_LOOKBACK: int = 60                # Sliding-window length (days)
LSTM_EPOCHS: int = 50                  # Max training epochs
LSTM_BATCH_SIZE: int = 32              # Mini-batch size
LSTM_UNITS_1: int = 128                # Units in the first LSTM layer
LSTM_UNITS_2: int = 64                 # Units in the second LSTM layer
LSTM_DENSE_UNITS: int = 32             # Units in the Dense hidden layer
LSTM_DROPOUT: float = 0.2             # Dropout rate
LSTM_PATIENCE: int = 10               # EarlyStopping patience

# ─── Random Forest Hyperparameters ────────────────────────────────────────────
RF_N_ESTIMATORS: int = 200             # Number of trees
RF_RANDOM_STATE: int = 42             # Reproducibility seed

# ─── XGBoost Hyperparameters ──────────────────────────────────────────────────
XGB_N_ESTIMATORS: int = 200           # Number of boosting rounds
XGB_LEARNING_RATE: float = 0.05       # Step-size shrinkage
XGB_MAX_DEPTH: int = 6                # Maximum tree depth
XGB_EARLY_STOPPING: int = 20          # Early-stopping rounds
XGB_RANDOM_STATE: int = 42            # Reproducibility seed

# ─── Output Paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT: str = os.path.dirname(os.path.abspath(__file__))
TEMP_ROOT: str = r"C:\Users\Ekaksh\AppData\Local\Temp\kilo"
OUTPUT_DIR: str = os.path.join(TEMP_ROOT, "stock_market_predict_output")
DATA_DIR: str = os.path.join(OUTPUT_DIR, "data")
DASHBOARD_PATH: str = os.path.join(OUTPUT_DIR, "dashboard.html")
RAW_DATA_CSV: str = os.path.join(DATA_DIR, "nifty50_raw.csv")