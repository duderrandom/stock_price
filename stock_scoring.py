"""
Stock scoring module.

Calculates technical indicators and composite scores for each NIFTY 50 stock
to produce a ranked "best to buy" list.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd

import config
from data_ingestion import fetch_all_nifty50


def _calculate_rsi(series: pd.Series, period: int = 14) -> float | None:
    """Calculate RSI for a price series."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    latest_rsi = rsi.iloc[-1] if not rsi.isna().all() else None
    return float(latest_rsi) if latest_rsi is not None and not np.isnan(latest_rsi) else None


def _calculate_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> dict[str, float | None]:
    """Calculate MACD line, signal line, and histogram."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return {
        "macd": float(macd_line.iloc[-1]) if not macd_line.isna().all() else None,
        "signal": float(signal_line.iloc[-1]) if not signal_line.isna().all() else None,
        "histogram": float(histogram.iloc[-1]) if not histogram.isna().all() else None,
    }


def _calculate_sma(series: pd.Series, window: int) -> float | None:
    """Calculate Simple Moving Average."""
    sma = series.rolling(window=window).mean()
    latest = sma.iloc[-1] if not sma.isna().all() else None
    return float(latest) if latest is not None and not np.isnan(latest) else None


def _calculate_volatility(series: pd.Series, window: int = 20) -> float | None:
    """Calculate annualized volatility."""
    returns = series.pct_change().dropna()
    vol = returns.rolling(window=window).std() * np.sqrt(252)
    latest_vol = vol.iloc[-1] if not vol.isna().all() else None
    return float(latest_vol) if latest_vol is not None and not np.isnan(latest_vol) else None


def score_stock(df: pd.DataFrame, ticker: str | None = None) -> dict[str, Any]:
    """Calculate technical metrics and composite score for a single stock.

    Args:
        df: DataFrame with OHLCV data for a single stock, indexed by Date.
        ticker: Yahoo Finance ticker symbol.

    Returns:
        Dictionary of metrics and score.
    """
    close = df["Close"]
    volume = df["Volume"]

    latest_close = float(close.iloc[-1])
    sma_20 = _calculate_sma(close, 20)
    sma_50 = _calculate_sma(close, 50)
    sma_200 = _calculate_sma(close, 200)
    rsi = _calculate_rsi(close, 14)
    macd = _calculate_macd(close)
    volatility = _calculate_volatility(close, 20)

    # Momentum (20-day return)
    momentum_20d = ((close.iloc[-1] / close.iloc[-20]) - 1) * 100 if len(close) >= 20 else None
    momentum_20d = float(momentum_20d) if momentum_20d is not None and not np.isnan(momentum_20d) else None

    # Volume ratio (latest vs 20-day average)
    volume_ratio = (volume.iloc[-1] / volume.rolling(20).mean().iloc[-1]) if len(volume) >= 20 else None
    volume_ratio = float(volume_ratio) if volume_ratio is not None and not np.isnan(volume_ratio) else None

    # Trend score (price above moving averages)
    trend_score = 0
    if sma_20 is not None and latest_close > sma_20:
        trend_score += 1
    if sma_50 is not None and latest_close > sma_50:
        trend_score += 1
    if sma_200 is not None and latest_close > sma_200:
        trend_score += 1

    # RSI score (prefer 40-60 range, avoid overbought >70 and oversold <30)
    rsi_score = 0
    if rsi is not None:
        if 40 <= rsi <= 60:
            rsi_score = 2
        elif 30 <= rsi <= 70:
            rsi_score = 1
        else:
            rsi_score = -1

    # MACD score
    macd_score = 0
    if macd["histogram"] is not None and macd["macd"] is not None:
        if macd["histogram"] > 0 and macd["macd"] > 0:
            macd_score = 2
        elif macd["histogram"] > 0:
            macd_score = 1
        elif macd["histogram"] < 0:
            macd_score = -1

    # Momentum score
    momentum_score = 0
    if momentum_20d is not None:
        if momentum_20d > 5:
            momentum_score = 2
        elif momentum_20d > 0:
            momentum_score = 1
        elif momentum_20d < -5:
            momentum_score = -2
        elif momentum_20d < 0:
            momentum_score = -1

    # Volume score
    volume_score = 0
    if volume_ratio is not None:
        if volume_ratio > 1.5:
            volume_score = 2
        elif volume_ratio > 1.0:
            volume_score = 1
        elif volume_ratio < 0.5:
            volume_score = -1

    # Volatility penalty (lower is better for stability)
    vol_score = 0
    if volatility is not None:
        if volatility < 0.3:
            vol_score = 1
        elif volatility > 0.6:
            vol_score = -1

    # Composite score
    composite_score = (
        trend_score * 2
        + rsi_score
        + macd_score
        + momentum_score
        + volume_score
        + vol_score
    )

    company_name = config.NIFTY50_COMPANY_NAMES.get(ticker, ticker) if ticker else "N/A"
    short_ticker = ticker.replace(".NS", "") if ticker else "N/A"

    return {
        "company_name": company_name,
        "ticker": short_ticker,
        "latest_close": latest_close,
        "sma_20": sma_20,
        "sma_50": sma_50,
        "sma_200": sma_200,
        "rsi": rsi,
        "macd": macd.get("macd"),
        "macd_signal": macd.get("signal"),
        "macd_histogram": macd.get("histogram"),
        "momentum_20d": momentum_20d,
        "volume_ratio": volume_ratio,
        "volatility": volatility,
        "trend_score": trend_score,
        "composite_score": composite_score,
    }


def build_stock_ranking(
    tickers: list[str] | None = None,
    start: str = config.START_DATE,
    end: str = config.END_DATE,
    cache_path: str = os.path.join(config.DATA_DIR, "nifty50_all_stocks.csv"),
) -> pd.DataFrame:
    """Build a ranked DataFrame of NIFTY 50 stocks.

    Args:
        tickers: List of Yahoo Finance ticker symbols.
        start: Start date string (YYYY-MM-DD).
        end: End date string (YYYY-MM-DD).
        cache_path: File path to cache the multi-stock CSV.

    Returns:
        DataFrame sorted by composite_score (descending), with best stock at top.
    """
    if tickers is None:
        tickers = config.NIFTY50_TICKERS

    multi_df = fetch_all_nifty50(tickers=tickers, start=start, end=end, cache_path=cache_path)

    records = []
    for ticker in tickers:
        try:
            stock_df = multi_df.xs(ticker, level="Ticker", drop_level=False)
            if stock_df.empty:
                continue
            if isinstance(stock_df.index, pd.MultiIndex):
                stock_df = stock_df.droplevel("Ticker")
            stock_df = stock_df.sort_index()
            record = score_stock(stock_df, ticker=ticker)
            records.append(record)
        except KeyError:
            print(f"[stock_scoring] Skipped {ticker}: not in dataset")
            continue

    ranking_df = pd.DataFrame(records)
    if ranking_df.empty:
        return ranking_df

    ranking_df = ranking_df.sort_values("composite_score", ascending=False).reset_index(drop=True)
    ranking_df["rank"] = range(1, len(ranking_df) + 1)
    ranking_df["recommendation"] = ranking_df["composite_score"].apply(
        lambda x: "Strong Buy" if x >= 8 else "Buy" if x >= 5 else "Hold" if x >= 2 else "Sell"
    )
    return ranking_df


if __name__ == "__main__":
    ranking = build_stock_ranking()
    print(ranking[["rank", "ticker", "latest_close", "rsi", "momentum_20d", "composite_score", "recommendation"]].to_string(index=False))