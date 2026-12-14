# Financial Time-Series ML + Wavelet Analysis

A reproducible research sample combining financial time-series machine learning with discrete wavelet transform (DWT) analysis. This repository is the integrated end-to-end project in a three-part work-sample portfolio.

## What it demonstrates
- OHLCV market data ingestion from Yahoo Finance or a local CSV.
- Lagged returns, momentum, rolling volatility and volume features.
- **Wavelet analysis:** multiresolution DWT decomposition (Daubechies db4), scale-wise coefficient energy, soft-threshold denoising and IDWT reconstruction.
- Causal rolling wavelet features: each feature at time t uses only a trailing window ending at t.
- HistGradientBoosting regression with chronological TimeSeriesSplit walk-forward out-of-sample predictions.
- MAE, RMSE, directional accuracy and a transaction-cost-aware long/cash backtest.
- Unit tests and GitHub Actions CI.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
python -m src.run --ticker SPY --start 2015-01-01
```

Use a local CSV with a Date column and Close (Volume is optional):
```bash
python -m src.run --csv data/your_ohlcv.csv
```

## Methodology and leakage controls
1. The prediction target is the next session's log return.
2. Features at t are computed from observations available no later than t.
3. Wavelet features use trailing rolling windows; no future observations enter a decomposition.
4. Walk-forward folds preserve temporal order; no random train/test shuffling.
5. The scikit-learn pipeline fits preprocessing inside each training fold.
6. The backtest applies the signal to the next return and deducts transaction costs on position changes.

## Wavelet details
The DWT separates a signal into approximation and detail coefficients at multiple scales. The code exposes decomposition and reconstruction helpers, soft-threshold denoising, and rolling approximation/detail energy features. The reconstruction test checks that IDWT recovers the original signal within numerical tolerance.

## Project layout
- `src/data.py`: market data ingestion
- `src/features.py`: financial and wavelet feature construction
- `src/wavelet.py`: DWT, denoising, IDWT reconstruction and rolling features
- `src/model.py`: walk-forward ML evaluation
- `src/backtest.py`: cost-aware backtest
- `src/run.py`: experiment runner
- `tests/`: unit tests
- `.github/workflows/tests.yml`: automated test workflow

## Limitations
This is an educational research example, not investment advice or a production trading system. Results depend on the data source, ticker and date range; backtests do not establish future performance. Review assumptions and compare against simple baselines before drawing conclusions.

## Related work samples
See the [portfolio overview](PORTFOLIO_OVERVIEW.md) for the other two focused projects:
- [Wavelet Financial Signal Analysis](https://github.com/himaneesh14044/wavelet-financial-signal-analysis) — DWT/CWT, denoising and reconstruction diagnostics.
- [Financial ML Walk-Forward Benchmark](https://github.com/himaneesh14044/financial-ml-walkforward-benchmark) — model and feature-set comparison with expanding-window validation.

## Continuous integration
The GitHub Actions test workflow runs the unit test suite on pushes and pull requests to `main`.
