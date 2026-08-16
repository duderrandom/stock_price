"""
Exploratory Data Analysis module.

Generates Plotly figures for OHLCV data: candlestick chart, volume,
daily return distribution, correlation heatmap, and rolling volatility.
All figures are returned (not displayed) for embedding in the dashboard.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


DARK_TEMPLATE = "plotly_dark"


def create_candlestick(df: pd.DataFrame) -> go.Figure:
    """Create a candlestick chart with volume overlay.

    Args:
        df: DataFrame with Date index and OHLCV columns.

    Returns:
        A Plotly Figure with candlestick + volume bar subplot.
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=("NIFTY 50 — OHLC", "Volume"),
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="OHLC",
            increasing_line_color="#00e676",
            decreasing_line_color="#ff1744",
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            name="Volume",
            marker_color="rgba(100, 181, 246, 0.5)",
        ),
        row=2, col=1,
    )

    fig.update_layout(
        template=DARK_TEMPLATE,
        xaxis_rangeslider_visible=False,
        showlegend=False,
        height=600,
        title_text="NIFTY 50 Price & Volume",
    )
    return fig


def create_return_distribution(df: pd.DataFrame) -> go.Figure:
    """Histogram of daily percentage returns.

    Args:
        df: DataFrame with a 'Close' column.

    Returns:
        A Plotly histogram Figure.
    """
    returns = df["Close"].pct_change().dropna() * 100

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=returns,
            nbinsx=100,
            marker_color="#7c4dff",
            opacity=0.85,
            name="Daily Return %",
        )
    )

    fig.update_layout(
        template=DARK_TEMPLATE,
        title_text="Distribution of Daily Returns (%)",
        xaxis_title="Return (%)",
        yaxis_title="Frequency",
        height=400,
    )
    return fig


def create_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap of Pearson correlations among OHLCV columns.

    Args:
        df: DataFrame with OHLCV columns.

    Returns:
        A Plotly heatmap Figure.
    """
    corr = df[["Open", "High", "Low", "Close", "Volume"]].corr()

    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale="Viridis",
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            zmin=-1, zmax=1,
        )
    )

    fig.update_layout(
        template=DARK_TEMPLATE,
        title_text="OHLCV Correlation Matrix",
        height=450,
        width=500,
    )
    return fig


def create_rolling_volatility(df: pd.DataFrame, window: int = 30) -> go.Figure:
    """30-day rolling standard deviation of daily returns.

    Args:
        df: DataFrame with a 'Close' column.
        window: Rolling window size in days.

    Returns:
        A Plotly line Figure.
    """
    returns = df["Close"].pct_change()
    vol = returns.rolling(window).std() * np.sqrt(252) * 100  # annualized %

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=vol,
            mode="lines",
            line=dict(color="#ff6d00", width=1.5),
            name=f"{window}-Day Annualized Volatility",
        )
    )

    fig.update_layout(
        template=DARK_TEMPLATE,
        title_text=f"{window}-Day Rolling Annualized Volatility (%)",
        xaxis_title="Date",
        yaxis_title="Volatility (%)",
        height=400,
    )
    return fig


def run_eda(df: pd.DataFrame) -> dict[str, go.Figure]:
    """Run all EDA visualizations and return a dict of figures.

    Args:
        df: Clean OHLCV DataFrame.

    Returns:
        Dictionary mapping figure names to Plotly Figure objects.
    """
    print("[eda] Generating EDA visualizations ...")
    figures = {
        "candlestick": create_candlestick(df),
        "return_distribution": create_return_distribution(df),
        "correlation_heatmap": create_correlation_heatmap(df),
        "rolling_volatility": create_rolling_volatility(df),
    }
    print(f"[eda] Generated {len(figures)} figures.")
    return figures


if __name__ == "__main__":
    from data_ingestion import fetch_data

    data = fetch_data()
    figs = run_eda(data)
    for name, fig in figs.items():
        print(f"  - {name}: {type(fig)}")