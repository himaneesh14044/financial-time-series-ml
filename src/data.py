from pathlib import Path
import pandas as pd

def load_market_data(ticker="SPY", start="2015-01-01", csv_path=None):
    """Load OHLCV data from Yahoo Finance or a local CSV."""
    if csv_path:
        frame = pd.read_csv(Path(csv_path), parse_dates=["Date"])
        frame = frame.set_index("Date")
    else:
        import yfinance as yf
        frame = yf.download(ticker, start=start, auto_adjust=True, progress=False)
        if frame.empty:
            raise ValueError(f"No data returned for {ticker!r}")
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
    frame.index = pd.to_datetime(frame.index)
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    if "Close" not in frame:
        raise ValueError("Input data must contain a Close column")
    return frame.dropna(subset=["Close"])
