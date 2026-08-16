"""
Feature engineering module.

Computes technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands),
lag features, and daily returns from raw OHLCV data.  Also handles the
time-based train/test split.
"""

import numpy as np
import pandas as pd

import config


def add_sma(df: pd.DataFrame) -> pd.DataFrame:
    """Add Simple Moving Averages.

    Args:
        df: DataFrame with a 'Close' column.

    Returns:
        DataFrame with SMA columns appended.
    """
    for window in config.SMA_WINDOWS:
        df[f"SMA_{window}"] = df["Close"].rolling(window).mean()
    return df


def add_ema(df: pd.DataFrame) -> pd.DataFrame:
    """Add Exponential Moving Averages.

    Args:
        df: DataFrame with a 'Close' column.

    Returns:
        DataFrame with EMA columns appended.
    """
    for span in config.EMA_SPANS:
        df[f"EMA_{span}"] = df["Close"].ewm(span=span, adjust=False).mean()
    return df


def add_rsi(df: pd.DataFrame, period: int = config.RSI_PERIOD) -> pd.DataFrame:
    """Compute the Relative Strength Index (Wilder's smoothing).

    Args:
        df: DataFrame with a 'Close' column.
        period: RSI look-back period.

    Returns:
        DataFrame with an 'RSI' column appended.
    """
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100.0 - (100.0 / (1.0 + rs))
    return df


def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    """Compute MACD line and signal line.

    Args:
        df: DataFrame with a 'Close' column.

    Returns:
        DataFrame with 'MACD', 'MACD_Signal', and 'MACD_Hist' columns.
    """
    ema_fast = df["Close"].ewm(span=config.MACD_FAST, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=config.MACD_SLOW, adjust=False).mean()
    df["MACD"] = ema_fast - ema_slow
    df["MACD_Signal"] = df["MACD"].ewm(span=config.MACD_SIGNAL, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    return df


def add_bollinger_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Bollinger Bands (upper, middle, lower).

    Args:
        df: DataFrame with a 'Close' column.

    Returns:
        DataFrame with 'BB_Upper', 'BB_Middle', 'BB_Lower' columns.
    """
    window = config.BOLLINGER_WINDOW
    std_mult = config.BOLLINGER_STD
    df["BB_Middle"] = df["Close"].rolling(window).mean()
    rolling_std = df["Close"].rolling(window).std()
    df["BB_Upper"] = df["BB_Middle"] + std_mult * rolling_std
    df["BB_Lower"] = df["BB_Middle"] - std_mult * rolling_std
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lagged Close price features.

    Args:
        df: DataFrame with a 'Close' column.

    Returns:
        DataFrame with lag columns appended.
    """
    for lag in config.LAG_DAYS:
        df[f"Close_Lag_{lag}"] = df["Close"].shift(lag)
    return df


def add_daily_return(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily percentage return.

    Args:
        df: DataFrame with a 'Close' column.

    Returns:
        DataFrame with a 'Daily_Return' column.
    """
    df["Daily_Return"] = df["Close"].pct_change()
    return df


def add_volume_sma(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a rolling mean of Volume.

    Args:
        df: DataFrame with a 'Volume' column.

    Returns:
        DataFrame with a 'Volume_SMA' column.
    """
    df["Volume_SMA"] = df["Volume"].rolling(config.VOLUME_SMA_WINDOW).mean()
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps.

    Args:
        df: Raw OHLCV DataFrame.

    Returns:
        DataFrame with all engineered features, NaN rows dropped.
    """
    print("[feature_engineering] Computing technical indicators ...")
    df = df.copy()
    df = add_sma(df)
    df = add_ema(df)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger_bands(df)
    df = add_lag_features(df)
    df = add_daily_return(df)
    df = add_volume_sma(df)

    initial_len = len(df)
    df = df.dropna()
    dropped = initial_len - len(df)
    print(
        f"[feature_engineering] Dropped {dropped} NaN rows. "
        f"Remaining: {len(df)} rows, {len(df.columns)} columns."
    )
    return df


def split_data(
    df: pd.DataFrame,
    target_col: str = "Close",
    test_size: float = config.TEST_SPLIT,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Time-based train/test split (no shuffling).

    Args:
        df: Feature-engineered DataFrame.
        target_col: Name of the target column.
        test_size: Fraction of data to use as the test set.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, feature_names).
    """
    split_idx = int(len(df) * (1 - test_size))

    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(
        f"[feature_engineering] Split -> Train: {len(X_train)}, "
        f"Test: {len(X_test)} (split date: {df.index[split_idx].date()})"
    )
    return X_train, X_test, y_train, y_test, feature_cols


if __name__ == "__main__":
    from data_ingestion import fetch_data

    raw = fetch_data()
    featured = engineer_features(raw)
    print(featured.columns.tolist())
    X_tr, X_te, y_tr, y_te, feat_names = split_data(featured)
    print(f"Features: {len(feat_names)}")