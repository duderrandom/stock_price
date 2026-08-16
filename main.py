"""
Main entry point for the NIFTY 50 stock market forecasting pipeline.

Usage:
    python main.py                  # Run full pipeline and build dashboard
    python main.py --ingest          # Force fresh data download
    python main.py --skip-dashboard  # Run models but skip dashboard generation
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import config
from data_ingestion import fetch_data
from eda import run_eda
from evaluation import run_all_evaluations
from feature_engineering import engineer_features, split_data
from models import rf_model, xgboost_model
from models.lstm_model import LSTMModel, create_dataloaders, predict, train_lstm


def run_pipeline(force_ingest: bool = False, skip_dashboard: bool = False) -> None:
    """Execute the full forecasting pipeline."""
    pipeline_start = time.perf_counter()

    print("=" * 60)
    print("NIFTY 50 Stock Market Forecasting Pipeline")
    print("=" * 60)

    raw_path = Path(config.RAW_DATA_CSV)
    if force_ingest and raw_path.exists():
        raw_path.unlink()

    print("\n[main] Step 1: Data ingestion")
    raw = fetch_data()
    print(f"[main] Raw data shape: {raw.shape}")

    print("\n[main] Step 2: Exploratory Data Analysis")
    eda_figures = run_eda(raw)

    print("\n[main] Step 3: Feature engineering")
    df = engineer_features(raw)
    X_train, X_test, y_train, y_test, feature_names = split_data(df)

    X_tr = X_train.values
    X_te = X_test.values
    y_tr = y_train.values
    y_te = y_test.values

    print("\n[main] Step 4: Model training & evaluation")
    comparison_df, results = run_all_evaluations(df)

    print("\n[main] Step 5: Results summary")
    print("-" * 60)
    for _, row in comparison_df.iterrows():
        print(
            f"  {row.name:15s} | RMSE: {row['rmse']:8.4f} | "
            f"R2: {row['r2']:8.4f} | MAPE: {row['mape']:6.2f}% | "
            f"Dir Acc: {row['dir_acc']:5.2f}% | Time: {row['train_time_sec']:6.3f}s"
        )
    print("-" * 60)

    best = comparison_df["rmse"].idxmin()
    print(f"\n[main] Best model: {best} (RMSE: {comparison_df.loc[best, 'rmse']:.4f})")

    if not skip_dashboard:
        print("\n[main] Step 5: Building dashboard")
        from dashboard import build_dashboard
        dashboard_path = build_dashboard()
        print(f"[main] Dashboard saved to: {dashboard_path}")

        print("\n[main] Step 6: Building individual stock pages")
        from stock_scoring import build_stock_ranking
        from stock_predictor import build_stock_page
        ranking_df = build_stock_ranking()
        for _, row in ranking_df.iterrows():
            build_stock_page(row["ticker"], row["company_name"])

        import webbrowser
        webbrowser.open(f"file:///{dashboard_path}")

    total_time = time.perf_counter() - pipeline_start
    print(f"\n[main] Pipeline completed in {total_time:.2f}s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NIFTY 50 Stock Market Forecasting Pipeline"
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Force fresh data download (ignore cache)",
    )
    parser.add_argument(
        "--skip-dashboard",
        action="store_true",
        help="Run models but skip dashboard generation",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(force_ingest=args.ingest, skip_dashboard=args.skip_dashboard)