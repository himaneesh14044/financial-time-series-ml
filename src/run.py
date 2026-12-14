import argparse
import json
from pathlib import Path
import numpy as np
from src.data import load_market_data
from src.features import make_features
from src.model import evaluate_walk_forward
from src.backtest import backtest

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--csv", dest="csv_path")
    parser.add_argument("--cost-bps", type=float, default=5.0)
    args = parser.parse_args()
    raw = load_market_data(args.ticker, args.start, args.csv_path)
    dataset = make_features(raw)
    fold_metrics, predictions = evaluate_walk_forward(dataset)
    actual = dataset.loc[predictions.index, "target_next_return"]
    baseline = np.zeros(len(actual))
    baseline_mae = float(np.mean(np.abs(actual.to_numpy() - baseline)))
    result = backtest(predictions, actual, cost_bps=args.cost_bps)
    print("Walk-forward metrics:")
    print(fold_metrics.mean(numeric_only=True).to_string())
    print(f"Zero-return baseline MAE: {baseline_mae:.6f}")
    print("Backtest:")
    print(json.dumps({k: v for k, v in result.items() if isinstance(v, (int, float))}, indent=2))
    Path("reports").mkdir(exist_ok=True)
    fold_metrics.to_csv("reports/fold_metrics.csv", index=False)
    result["returns"].to_csv("reports/strategy_returns.csv", header=True)
    result["equity"].to_csv("reports/equity_curve.csv", header=True)

if __name__ == "__main__":
    main()
