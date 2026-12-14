import numpy as np
import pandas as pd

def backtest(predictions, actual_returns, cost_bps=5.0, threshold=0.0):
    """Long/cash strategy. Signal at t is applied to return at t+1."""
    pred = pd.Series(predictions).astype(float)
    actual = pd.Series(actual_returns).astype(float)
    aligned = pd.concat([pred.rename("pred"), actual.rename("actual")], axis=1).dropna()
    position = (aligned["pred"] > threshold).astype(float)
    turnover = position.diff().abs()
    if len(turnover):
        turnover.iloc[0] = abs(position.iloc[0])
    costs = turnover * (cost_bps / 10_000.0)
    strategy = position * aligned["actual"] - costs
    equity = (1.0 + strategy).cumprod()
    total_return = float(equity.iloc[-1] - 1.0) if len(equity) else 0.0
    drawdown = equity / equity.cummax() - 1.0
    annual_vol = float(strategy.std(ddof=1) * np.sqrt(252)) if len(strategy) > 1 else 0.0
    sharpe = float(strategy.mean() / strategy.std(ddof=1) * np.sqrt(252)) if len(strategy) > 1 and strategy.std(ddof=1) > 0 else 0.0
    return {"returns": strategy, "equity": equity, "total_return": total_return,
            "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
            "annualized_volatility": annual_vol, "sharpe": sharpe}
