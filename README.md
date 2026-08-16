# NIFTY 50 Stock Market Forecasting Pipeline

This project implements a machine learning pipeline for forecasting NIFTY 50 stock market trends. It includes data ingestion, feature engineering, model training (Random Forest, XGBoost, LSTM), evaluation, and an interactive dashboard for visualization.

## Table of Contents
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Models](#models)
- [Dashboard](#dashboard)
- [Configuration](#configuration)
- [License](#license)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd stock_price
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the full pipeline (data ingestion, feature engineering, model training, evaluation, and dashboard generation):
   ```bash
   python main.py
   ```

### Command Line Options

- `--ingest`: Force fresh data download (by default, uses cached data if available)
- `--skip-dashboard`: Run the models and evaluation but skip generating the dashboard

Examples:
```bash
# Run full pipeline
python main.py

# Force fresh data download
python main.py --ingest

# Run pipeline without generating dashboard
python main.py --skip-dashboard
```

## Project Structure

```
stock_price/
├── main.py                 # Main entry point for the pipeline
├── config.py               # Configuration settings
├── requirements.txt        # Python dependencies
├── data_ingestion.py       # Downloads NIFTY 50 data from Yahoo Finance
├── eda.py                  # Exploratory Data Analysis
├── feature_engineering.py  # Feature engineering and data splitting
├── evaluation.py           # Model evaluation and metrics
├── stock_predictor.py      # Unified predictor interface
├── stock_scoring.py        # Model scoring utilities
├── models/                 # Directory containing model implementations
│   ├── __init__.py
│   ├── rf_model.py         # Random Forest model
│   ├── xgboost_model.py    # XGBoost model
│   └── lstm_model.py       # LSTM model (PyTorch)
├── .vscode/                # VS Code settings
└── .agents/                # Agent Manager configurations
```

## Models

The pipeline implements three forecasting models:

1. **Random Forest** (`models/rf_model.py`)
2. **XGBoost** (`models/xgboost_model.py`)
3. **LSTM** (`models/lstm_model.py`) - Implemented with PyTorch

Each model is trained on engineered features and evaluated using metrics such as RMSE, MAE, and directional accuracy.

## Dashboard

An interactive dashboard is generated using Plotly and saved as an HTML file. The dashboard includes:
- Historical price trends
- Feature importance plots
- Model prediction comparisons
- Evaluation metrics

To generate the dashboard separately, you can run:
```bash
python dashboard.py
```

## Configuration

Adjust settings in `config.py` to modify:
- Data download period
- Feature engineering parameters
- Model hyperparameters
- Evaluation settings
- Dashboard appearance

## License

This project is licensed under the MIT License - see the LICENSE file for details (if applicable).

---
*Built with Python, pandas, scikit-learn, XGBoost, PyTorch, and Plotly.*