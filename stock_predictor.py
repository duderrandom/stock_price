"""
Stock predictor module.

Generates individual stock prediction pages with historical data,
model predictions, and forward projections.
"""

from __future__ import annotations

import os
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
from sklearn.preprocessing import StandardScaler

import config
from data_ingestion import fetch_all_nifty50
from feature_engineering import engineer_features
from models import rf_model, xgboost_model
from models.lstm_model import LSTMModel, create_dataloaders, predict as lstm_predict


def _load_stock_data(ticker: str) -> pd.DataFrame | None:
    """Load OHLCV data for a single stock."""
    full_ticker = ticker if ticker.endswith(".NS") else f"{ticker}.NS"
    multi_df = fetch_all_nifty50()
    try:
        stock_df = multi_df.xs(full_ticker, level="Ticker", drop_level=False)
        if stock_df.empty:
            return None
        if isinstance(stock_df.index, pd.MultiIndex):
            stock_df = stock_df.droplevel("Ticker")
        stock_df = stock_df.sort_index()
        if "Ticker" in stock_df.columns:
            stock_df = stock_df.drop(columns=["Ticker"])
        return stock_df
    except KeyError:
        return None


def _predict_future_tabular(model: Any, scaler: StandardScaler, df: pd.DataFrame, days: int = 7) -> np.ndarray:
    """Predict future prices using tabular models (RF/XGBoost).

    Uses the most recent feature vector and updates only the Close price
    for each subsequent prediction.
    """
    feature_cols = [c for c in df.columns if c != "Close"]
    future_preds = []
    current_features = df[feature_cols].iloc[-1:].copy()
    current_close = float(df["Close"].iloc[-1])

    for _ in range(days):
        X_scaled = scaler.transform(current_features.values)
        pred = model.predict(X_scaled)[0]
        future_preds.append(pred)
        current_close = pred

    return np.array(future_preds)


def _predict_future_lstm(model: LSTMModel, df: pd.DataFrame, days: int = 7) -> np.ndarray:
    """Predict future prices using LSTM with recursive forecasting."""
    lookback = config.LSTM_LOOKBACK
    feature_cols = [c for c in df.columns if c != "Close"]
    future_preds = []
    current_df = df.copy().reset_index(drop=True)

    for _ in range(days):
        if len(current_df) < lookback:
            break

        X_seq = current_df[feature_cols].iloc[-lookback:].values
        X_tensor = torch.tensor(X_seq, dtype=torch.float32).unsqueeze(0)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.eval()
        with torch.no_grad():
            pred = model(X_tensor.to(device)).cpu().numpy().flatten()[0]
        future_preds.append(pred)

        new_row = current_df.iloc[-1].copy()
        new_row["Close"] = pred
        new_row["Open"] = pred
        new_row["High"] = pred * 1.01
        new_row["Low"] = pred * 0.99
        new_row["Volume"] = current_df["Volume"].iloc[-20:].mean()
        current_df = pd.concat([current_df, new_row.to_frame().T], ignore_index=True)

    return np.array(future_preds)


def build_stock_page(
    ticker: str,
    company_name: str,
    output_dir: str = config.OUTPUT_DIR,
    future_days: int = 7,
) -> str | None:
    """Build an individual stock prediction HTML page.

    Args:
        ticker: Yahoo Finance ticker symbol.
        company_name: Full company name.
        output_dir: Directory to save the HTML file.
        future_days: Number of days to predict forward.

    Returns:
        Path to the saved HTML file, or None if data unavailable.
    """
    print(f"[stock_predictor] Building page for {ticker} ({company_name}) ...")

    stock_df = _load_stock_data(ticker)
    if stock_df is None or len(stock_df) < 60:
        print(f"[stock_predictor] Skipped {ticker}: insufficient data")
        return None

    featured = engineer_features(stock_df)
    if len(featured) < 60:
        print(f"[stock_predictor] Skipped {ticker}: insufficient data after feature engineering")
        return None

    feature_cols = [c for c in featured.columns if c != "Close"]
    X = featured[feature_cols].values
    y = featured["Close"].values

    split_idx = int(len(featured) * (1 - config.TEST_SPLIT))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    sections = []
    sections.append(
        f'<h1 style="color:#ffffff; text-align:center;">{company_name} ({ticker})</h1>'
    )
    sections.append('<hr style="border-color:#333;">')
    sections.append(
        f'<p style="color:#b0bec5; text-align:center;">Stock Price Prediction & Technical Analysis</p>'
    )
    sections.append(
        f'<p style="text-align:center;"><a href="dashboard.html" style="color:#2979ff;">Back to Ranking</a></p>'
    )

    rf_model_obj, rf_scaler = rf_model.load_rf_model()
    xgb_model_obj, xgb_scaler = xgboost_model.load_xgb_model()
    lstm_model_obj = None
    try:
        lstm_model_obj = LSTMModel(input_dim=len(feature_cols))
        lstm_model_obj = LSTMModel(input_dim=len(feature_cols))
        from models.lstm_model import load_lstm_model as _load_lstm
        lstm_model_obj = _load_lstm(input_dim=len(feature_cols))
    except Exception:
        pass

    if rf_model_obj is None or xgb_model_obj is None or rf_scaler is None or xgb_scaler is None:
        print(f"[stock_predictor] Skipped {ticker}: models not loaded")
        return None

    recent_df = featured.iloc[-120:].copy()
    recent_X = recent_df[feature_cols].values

    rf_preds = rf_model.predict_rf(rf_model_obj, rf_scaler, recent_X)
    xgb_preds = xgboost_model.predict_xgb(xgb_model_obj, xgb_scaler, recent_X)

    lstm_preds = None
    if lstm_model_obj is not None:
        try:
            test_loader = create_dataloaders(X, y, X[-10:], y[-10:], lookback=config.LSTM_LOOKBACK)
            lstm_preds = lstm_predict(lstm_model_obj, test_loader)
        except Exception:
            pass

    rf_future = _predict_future_tabular(rf_model_obj, rf_scaler, featured, future_days)
    xgb_future = _predict_future_tabular(xgb_model_obj, xgb_scaler, featured, future_days)
    lstm_future = None
    if lstm_model_obj is not None:
        try:
            lstm_future = _predict_future_lstm(lstm_model_obj, featured, future_days)
        except Exception:
            pass

    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=("Price & Predictions", "RSI", "MACD"),
        vertical_spacing=0.08,
        row_heights=[0.5, 0.25, 0.25],
    )

    fig.add_trace(
        go.Scatter(x=recent_df.index, y=recent_df["Close"], name="Actual", line=dict(color="#ffffff", width=2)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=recent_df.index, y=rf_preds[-len(recent_df):], name="RF Predicted", line=dict(color="#00e676", width=2, dash="dash")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=recent_df.index, y=xgb_preds[-len(recent_df):], name="XGB Predicted", line=dict(color="#2979ff", width=2, dash="dash")),
        row=1, col=1,
    )
    if lstm_preds is not None and len(lstm_preds) > 0:
        lstm_idx = recent_df.index[-len(lstm_preds):]
        fig.add_trace(
            go.Scatter(x=lstm_idx, y=lstm_preds, name="LSTM Predicted", line=dict(color="#ff6d00", width=2, dash="dash")),
            row=1, col=1,
        )

    future_dates = pd.date_range(
        start=recent_df.index[-1] + timedelta(days=1),
        periods=future_days,
        freq="B",
    )

    fig.add_trace(
        go.Scatter(x=future_dates, y=rf_future, name="RF Future", line=dict(color="#00e676", width=2, dash="dot")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=future_dates, y=xgb_future, name="XGB Future", line=dict(color="#2979ff", width=2, dash="dot")),
        row=1, col=1,
    )
    if lstm_future is not None:
        fig.add_trace(
            go.Scatter(x=future_dates, y=lstm_future, name="LSTM Future", line=dict(color="#ff6d00", width=2, dash="dot")),
            row=1, col=1,
        )

    fig.add_trace(
        go.Scatter(x=recent_df.index, y=recent_df["RSI"], name="RSI", line=dict(color="#ab47bc", width=2)),
        row=2, col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="#ff1744", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#00e676", row=2, col=1)

    fig.add_trace(
        go.Scatter(x=recent_df.index, y=recent_df["MACD"], name="MACD", line=dict(color="#2979ff", width=2)),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(x=recent_df.index, y=recent_df["MACD_Signal"], name="Signal", line=dict(color="#ff6d00", width=2)),
        row=3, col=1,
    )
    fig.add_trace(
        go.Bar(x=recent_df.index, y=recent_df["MACD_Hist"], name="Histogram", marker_color="#b0bec5"),
        row=3, col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        height=900,
        showlegend=True,
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#283442")
    fig.update_yaxes(showgrid=True, gridcolor="#283442")

    sections.append(fig.to_html(full_html=False, include_plotlyjs=False))

    latest_close = float(featured["Close"].iloc[-1])
    rsi = float(featured["RSI"].iloc[-1]) if not pd.isna(featured["RSI"].iloc[-1]) else None
    macd_hist = float(featured["MACD_Hist"].iloc[-1]) if not pd.isna(featured["MACD_Hist"].iloc[-1]) else None
    momentum = (
        ((featured["Close"].iloc[-1] / featured["Close"].iloc[-20]) - 1) * 100
        if len(featured) >= 20 else None
    )

    sections.append('<h2 style="color:#ab47bc;">Key Metrics</h2>')
    sections.append('<div style="color:#b0bec5; line-height:2; font-size:14px;">')
    sections.append(f'<b>Latest Close:</b> INR {latest_close:.2f}<br>')
    if rsi is not None:
        sections.append(f'<b>RSI (14):</b> {rsi:.2f}<br>')
    if macd_hist is not None:
        sections.append(f'<b>MACD Histogram:</b> {macd_hist:.4f}<br>')
    if momentum is not None:
        sections.append(f'<b>20D Momentum:</b> {momentum:.2f}%<br>')
    if len(rf_future) > 0:
        sections.append(f'<b>RF Predicted ({future_days}d):</b> INR {rf_future[-1]:.2f}<br>')
    if len(xgb_future) > 0:
        sections.append(f'<b>XGB Predicted ({future_days}d):</b> INR {xgb_future[-1]:.2f}<br>')
    if lstm_future is not None and len(lstm_future) > 0:
        sections.append(f'<b>LSTM Predicted ({future_days}d):</b> INR {lstm_future[-1]:.2f}<br>')
    sections.append('</div>')

    html_content = f"""
    <html>
    <head>
        <meta charset="utf-8">
        <title>{company_name} ({ticker}) - Stock Prediction</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <style>
            body {{
                background-color: #121212;
                margin: 0;
                padding: 20px;
                font-family: Arial, sans-serif;
            }}
            hr {{
                border: none;
                border-top: 1px solid #333;
                margin: 30px 0;
            }}
            h2 {{
                margin-top: 40px;
            }}
        </style>
    </head>
    <body>
        {"".join(sections)}
    </body>
    </html>
    """

    os.makedirs(output_dir, exist_ok=True)
    safe_ticker = ticker.replace(".NS", "")
    path = os.path.join(output_dir, f"stock_{safe_ticker}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"[stock_predictor] Saved {ticker} page to {path}")
    return path