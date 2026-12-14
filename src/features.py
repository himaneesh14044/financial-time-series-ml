import numpy as np
import pandas as pd

def make_features(frame):
    close = frame["Close"].astype(float)
    log_return = np.log(close).diff()
    out = pd.DataFrame(index=frame.index)
    for lag in (1, 2, 3, 5, 10):
        out[f"return_lag_{lag}"] = log_return.shift(lag)
    for window in (5, 10, 20):
        out[f"momentum_{window}"] = close.pct_change(window)
        out[f"volatility_{window}"] = log_return.rolling(window).std()
    if "Volume" in frame:
        volume = frame["Volume"].astype(float)
        out["volume_change_1"] = volume.pct_change().replace([np.inf, -np.inf], np.nan)
    # At date t, features are known at t; target is the next session's return.
    out["target_next_return"] = log_return.shift(-1)
    return out.replace([np.inf, -np.inf], np.nan).dropna()
