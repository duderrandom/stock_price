"""
Dashboard module.

Generates an interactive Plotly HTML dashboard showing the NIFTY 50 stock
ranking table with company names, predictions, and technical indicators.
"""

from __future__ import annotations

import os

import pandas as pd

import config
from stock_scoring import build_stock_ranking


def _build_stock_ranking_html(ranking_df: pd.DataFrame) -> str | None:
    """Create an HTML table of ranked NIFTY 50 stocks with clickable links."""
    if ranking_df is None or ranking_df.empty:
        return None

    display_cols = {
        "rank": "Rank",
        "company_name": "Company",
        "ticker": "Ticker",
        "latest_close": "Close (INR)",
        "rsi": "RSI",
        "macd_histogram": "MACD Hist",
        "momentum_20d": "20D Momentum %",
        "volume_ratio": "Volume Ratio",
        "volatility": "Volatility",
        "trend_score": "Trend Score",
        "composite_score": "Composite Score",
        "recommendation": "Recommendation",
    }

    available_cols = [c for c in display_cols.keys() if c in ranking_df.columns]
    df = ranking_df[available_cols].copy()

    for col in available_cols:
        if df[col].dtype in ["float64", "float32"]:
            df[col] = df[col].round(2)

    df["ticker"] = df["ticker"].str.replace(".NS", "", regex=False)

    df["Analysis"] = df.apply(
        lambda row: f'<a href="stock_{row["ticker"]}.html" style="color:#2979ff; text-decoration:none; font-weight:bold;">View</a>',
        axis=1,
    )

    df = df.rename(columns=display_cols)

    table_html = df.to_html(
        index=False,
        escape=False,
        border=0,
        classes="ranking-table",
        table_id="rankingTable",
    )

    custom_css = """
    <style>
        .ranking-table {
            width: 100%;
            border-collapse: collapse;
            color: #e0e0e0;
            font-family: Arial, sans-serif;
            font-size: 13px;
        }
        .ranking-table thead th {
            background-color: #1e1e1e;
            color: #ffffff;
            padding: 12px 8px;
            text-align: center;
            border-bottom: 2px solid #333;
            font-weight: bold;
            position: sticky;
            top: 0;
        }
        .ranking-table tbody td {
            padding: 10px 8px;
            text-align: center;
            border-bottom: 1px solid #263238;
        }
        .ranking-table tbody tr:nth-child(even) {
            background-color: #1e1e1e;
        }
        .ranking-table tbody tr:nth-child(odd) {
            background-color: #263238;
        }
        .ranking-table tbody tr:hover {
            background-color: #37474f;
        }
        .ranking-table tbody tr td:first-child {
            font-weight: bold;
            color: #ffffff;
        }
        a {
            color: #2979ff;
            text-decoration: none;
            font-weight: bold;
        }
        a:hover {
            color: #448aff;
            text-decoration: underline;
        }
    </style>
    """

    return custom_css + table_html


def build_dashboard(df: pd.DataFrame | None = None) -> str:
    """Build the complete dashboard HTML.

    Args:
        df: Feature-engineered DataFrame (unused, kept for compatibility).

    Returns:
        Path to the saved HTML dashboard.
    """
    os.makedirs(os.path.dirname(config.DASHBOARD_PATH), exist_ok=True)

    print("[dashboard] Building stock ranking ...")
    ranking_df = build_stock_ranking()

    ranking_html = _build_stock_ranking_html(ranking_df)

    print("[dashboard] Assembling HTML dashboard ...")

    sections = []
    sections.append('<h1 style="color:#ffffff; text-align:center;">NIFTY 50 Stock Ranking Dashboard</h1>')
    sections.append('<hr style="border-color:#333;">')
    sections.append('<p style="color:#b0bec5; text-align:center;">Best stocks to buy based on technical indicators — ranked from 1 (best) to 50</p>')

    if ranking_html is not None:
        sections.append(ranking_html)

    sections.append('<h2 style="color:#ab47bc;">Parameter Glossary</h2>')
    sections.append('<div style="color:#b0bec5; line-height:1.8; font-size:13px;">')
    sections.append('<b>RSI</b> — Relative Strength Index (momentum oscillator, 0-100)<br>')
    sections.append('<b>MACD Hist</b> — MACD Histogram (difference between MACD line and signal line)<br>')
    sections.append('<b>20D Momentum %</b> — 20-day price momentum (percentage change over last 20 trading days)<br>')
    sections.append('<b>Volume Ratio</b> — Current daily volume divided by 20-day average volume<br>')
    sections.append('<b>Volatility</b> — Annualized 20-day standard deviation of returns<br>')
    sections.append('<b>Trend Score</b> — Count of moving averages (SMA 20/50/200) below the current price (0-3)<br>')
    sections.append('<b>Composite Score</b> — Weighted technical score combining trend, RSI, MACD, momentum, volume, and volatility<br>')
    sections.append('<b>Recommendation</b> — Strong Buy (≥8), Buy (≥5), Hold (≥2), Sell (<2)')
    sections.append('</div>')

    html_content = f"""
    <html>
    <head>
        <meta charset="utf-8">
        <title>NIFTY 50 Stock Ranking Dashboard</title>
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

    with open(config.DASHBOARD_PATH, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"[dashboard] Dashboard saved to {config.DASHBOARD_PATH}")
    return config.DASHBOARD_PATH


if __name__ == "__main__":
    print("[dashboard] Building dashboard ...")
    path = build_dashboard()
    print(f"[dashboard] Done. Open {path} in a browser to view.")
