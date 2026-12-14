# Financial Time-Series ML

A reproducible research project for forecasting financial time series and evaluating signals without look-ahead bias.

## Scope
- Download daily market data from Yahoo Finance (or load a local OHLCV CSV).
- Build lagged-return, rolling-volatility, and momentum features.
- Train a chronological baseline (naive) and machine-learning model.
- Evaluate with walk-forward splits and report MAE, RMSE, directional accuracy, and a simple transaction-cost-aware strategy backtest.
- Compare against buy-and-hold; no random train/test shuffling.

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.run --ticker SPY --start 2015-01-01
```

To use your own data:
```bash
python -m src.run --csv data/your_ohlcv.csv
```
CSV must contain a Date column and Close; Open, High, Low, Volume are optional.

## Methodology and safeguards
1. Features at time t use only information available by t.
2. The target is the next trading day's log return.
3. The final chronological segment is held out for evaluation.
4. Scaling and model fitting happen inside each training fold.
5. Trading signal is lagged before returns are applied; a configurable one-way cost is deducted on position changes.
6. This is an educational research example, not investment advice. Backtests do not establish future performance.

## Project layout
- `src/data.py`: data ingestion
- `src/features.py`: feature and target construction
- `src/model.py`: walk-forward model evaluation
- `src/backtest.py`: simple cost-aware backtest
- `src/run.py`: command-line entry point
- `tests/`: unit tests

## Reproducibility
The random seed is fixed. Record the ticker, date range, package versions, and data retrieval date when sharing results. Market data providers may revise historical data.
