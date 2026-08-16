"""
Data ingestion module.

Fetches NIFTY 50 historical OHLCV data from Yahoo Finance via yfinance,
caches it locally as CSV, and returns a clean DataFrame.
"""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import yfinance as yf

import config


def fetch_data(
    ticker: str = config.TICKER,
    start: str = config.START_DATE,
    end: str = config.END_DATE,
    cache_path: str = config.RAW_DATA_CSV,
) -> pd.DataFrame:
    """Download OHLCV data or load from cache.

    Args:
        ticker: Yahoo Finance ticker symbol.
        start: Start date string (YYYY-MM-MM).
        end: End date string (YYYY-MM-DD).
        cache_path: File path to cache the raw CSV.

    Returns:
        A DataFrame indexed by Date with columns
        [Open, High, Low, Close, Volume].
    """
    if os.path.exists(cache_path):
        print(f"[data_ingestion] Loading cached data from {cache_path}")
        df = pd.read_csv(cache_path, index_col="Date", parse_dates=True)
        return df

    print(f"[data_ingestion] Downloading {ticker} from {start} to {end} ...")
    df = yf.download(ticker, start=start, end=end, progress=False)

    if df.empty:
        raise ValueError(
            f"No data returned for ticker '{ticker}' "
            f"between {start} and {end}."
        )

    # yfinance may return MultiIndex columns for single tickers; flatten
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Keep only the standard OHLCV columns
    expected_cols = ["Open", "High", "Low", "Close", "Volume"]
    df = df[[c for c in expected_cols if c in df.columns]]

    # Handle missing values: forward-fill market holidays, drop remaining
    df = df.ffill().dropna()

    # Persist to cache
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    df.to_csv(cache_path)
    print(f"[data_ingestion] Cached {len(df)} rows to {cache_path}")

    return df


def fetch_single_stock(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    """Download OHLCV data for a single stock ticker.

    Args:
        ticker: Yahoo Finance ticker symbol.
        start: Start date string (YYYY-MM-DD).
        end: End date string (YYYY-MM-DD).

    Returns:
        DataFrame with OHLCV data indexed by Date, or None if download fails.
    """
    try:
        df = yf.download(ticker, start=start, end=end, progress=False)
        if df.empty:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        expected_cols = ["Open", "High", "Low", "Close", "Volume"]
        df = df[[c for c in expected_cols if c in df.columns]]
        df = df.ffill().dropna()
        df.index.name = "Date"
        return df if not df.empty else None
    except Exception:
        return None


def fetch_all_nifty50(
    tickers: list[str] | None = None,
    start: str = config.START_DATE,
    end: str = config.END_DATE,
    cache_path: str = os.path.join(config.DATA_DIR, "nifty50_all_stocks.csv"),
    max_workers: int = 8,
) -> pd.DataFrame:
    """Download OHLCV data for all NIFTY 50 stocks or load from cache.

    Args:
        tickers: List of Yahoo Finance ticker symbols.
        start: Start date string (YYYY-MM-DD).
        end: End date string (YYYY-MM-DD).
        cache_path: File path to cache the multi-stock CSV.
        max_workers: Number of parallel download workers.

    Returns:
        DataFrame with MultiIndex (Date, Ticker) and columns [Open, High, Low, Close, Volume].
    """
    if tickers is None:
        tickers = config.NIFTY50_TICKERS

    if os.path.exists(cache_path):
        print(f"[data_ingestion] Loading cached multi-stock data from {cache_path}")
        df = pd.read_csv(cache_path, index_col=["Date", "Ticker"], parse_dates=True)
        return df

    print(f"[data_ingestion] Downloading {len(tickers)} stocks ...")
    records = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(fetch_single_stock, ticker, start, end): ticker
            for ticker in tickers
        }
        for future in as_completed(futures):
            ticker = futures[future]
            df = future.result()
            if df is not None and not df.empty:
                df["Ticker"] = ticker
                records.append(df)
                print(f"  [data_ingestion] Downloaded {ticker}: {len(df)} rows")
            else:
                print(f"  [data_ingestion] Skipped {ticker}: no data")

    if not records:
        raise ValueError("No data returned for any ticker.")

    combined = pd.concat(records)
    combined = combined.reset_index().set_index(["Date", "Ticker"]).sort_index()

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    combined.to_csv(cache_path)
    print(f"[data_ingestion] Cached {len(combined)} rows to {cache_path}")

    return combined


if __name__ == "__main__":
    data = fetch_data()
    print(data.head())
    print(f"Shape: {data.shape}")
