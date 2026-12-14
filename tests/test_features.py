import numpy as np
import pandas as pd
from src.features import make_features

def test_target_is_next_session_return():
    idx = pd.date_range("2024-01-01", periods=40, freq="B")
    close = pd.Series(np.arange(100, 140, dtype=float), index=idx)
    frame = pd.DataFrame({"Close": close, "Volume": 1000.0}, index=idx)
    result = make_features(frame)
    expected = np.log(close).diff().shift(-1).dropna()
    assert np.isclose(result.loc[expected.index[0], "target_next_return"], expected.iloc[0])
    assert result.index.max() < idx[-1]

def test_no_infinite_features():
    idx = pd.date_range("2024-01-01", periods=40, freq="B")
    frame = pd.DataFrame({"Close": np.linspace(100, 140, 40), "Volume": 1000.0}, index=idx)
    result = make_features(frame)
    assert np.isfinite(result.to_numpy()).all()
