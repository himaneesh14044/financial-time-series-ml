# Financial Time-Series & Wavelet ML — Portfolio Overview

This portfolio contains three complementary, reproducible research samples covering financial time-series machine learning, wavelet signal processing and chronological model evaluation.

## Project map

| Project | Focus | Main evidence |
|---|---|---|
| [Financial Time-Series ML + Wavelet Analysis](https://github.com/himaneesh14044/financial-time-series-ml) | Integrated end-to-end workflow | OHLCV ingestion, causal features, trailing DWT features, walk-forward regression, metrics and cost-aware backtest |
| [Wavelet Financial Signal Analysis](https://github.com/himaneesh14044/wavelet-financial-signal-analysis) | Signal processing methods | DWT/CWT, soft-threshold denoising, inverse reconstruction, RMSE and SNR diagnostics |
| [Financial ML Walk-Forward Benchmark](https://github.com/himaneesh14044/financial-ml-walkforward-benchmark) | Model/feature comparison | Logistic Regression, Random Forest and HistGradientBoosting; conventional vs wavelet features; expanding-window validation |

## How the samples fit together

1. **Understand the signal:** the wavelet project isolates decomposition, denoising, reconstruction and multiscale diagnostics using controlled synthetic signals.
2. **Build an end-to-end pipeline:** the integrated project combines financial feature engineering, causal wavelet features, next-period prediction and a transaction-cost-aware diagnostic backtest.
3. **Test incremental value:** the benchmark compares conventional and wavelet-augmented features across multiple classifiers using chronological out-of-sample folds.

## Reproducibility and validation

Each repository includes runnable code, dependencies, tests and a GitHub Actions workflow. The wavelet and benchmark repositories have successful CI runs. The integrated repository also includes automated tests and CI; see its Actions tab for the latest run.

The benchmark's default dataset is deterministic synthetic OHLCV-like data. The wavelet demonstration also uses synthetic signals. The integrated project can use a market-data download or a local CSV. For credible market conclusions, replace demo data with licensed point-in-time data and preserve realistic execution, survivorship and transaction-cost assumptions.

## Important scope note

These are independently assembled portfolio projects intended to demonstrate implementation and research methodology. They should not be represented as prior client deliverables or as evidence of a profitable trading strategy. The experiments are educational and do not constitute investment advice.

## Suggested review order

Start with the [integrated financial time-series project](https://github.com/himaneesh14044/financial-time-series-ml), inspect the focused [wavelet methods project](https://github.com/himaneesh14044/wavelet-financial-signal-analysis), then review the [walk-forward benchmark](https://github.com/himaneesh14044/financial-ml-walkforward-benchmark).
