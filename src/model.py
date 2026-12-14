import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def evaluate_walk_forward(dataset, n_splits=5):
    X = dataset.drop(columns=["target_next_return"])
    y = dataset["target_next_return"]
    splitter = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    predictions = pd.Series(index=dataset.index, dtype=float)
    for train_idx, test_idx in splitter.split(X):
        model = make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
            random_state=42))
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(X.iloc[test_idx])
        predictions.iloc[test_idx] = pred
        truth = y.iloc[test_idx]
        rows.append({"mae": mean_absolute_error(truth, pred),
                     "rmse": float(np.sqrt(mean_squared_error(truth, pred))),
                     "directional_accuracy": float((np.sign(pred) == np.sign(truth)).mean())})
    return pd.DataFrame(rows), predictions.dropna()
