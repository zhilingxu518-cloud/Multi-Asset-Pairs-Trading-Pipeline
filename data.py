import os
import pandas as pd
import yfinance as yf

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")

UNIVERSE = [
    # Tech
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "ADBE", "INTC", "CSCO", "QCOM",
    # Finance
    "JPM", "GS", "BAC", "MS", "WFC", "BLK", "C", "SCHW",
    # Energy
    "XOM", "CVX", "COP", "EOG", "SLB", "PSX",
    # Consumer
    "WMT", "COST", "HD", "MCD", "NKE", "SBUX", "TGT",
    # Healthcare
    "JNJ", "PFE", "UNH", "ABBV", "MRK",
    # Industrials
    "CAT", "BA", "GE", "MMM", "HON",
    # ETFs
    "XLE", "XLF", "XLK", "XLY", "XLI",
]


def _cache_path(ticker):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{ticker}.csv")


def _extract_close(df, ticker):
    """Extract close price Series from yfinance DataFrame (handles MultiIndex columns)."""
    if isinstance(df.columns, pd.MultiIndex):
        if ("Close", ticker) in df.columns:
            return df[("Close", ticker)]
        close = df.xs("Close", axis=1, level=0)
        if ticker in close.columns:
            return close[ticker]
    elif "Close" in df.columns:
        return df["Close"]
    return df.iloc[:, 0]


def fetch_data(tickers, start, end):
    """Download price data for tickers not already cached. Save each to CSV."""
    to_download = [t for t in tickers if not os.path.exists(_cache_path(t))]

    batch_size = 20
    for i in range(0, len(to_download), batch_size):
        batch = to_download[i:i + batch_size]
        try:
            df = yf.download(batch, start=start, end=end, progress=False)
            if df.empty:
                continue
            for t in batch:
                series = _extract_close(df, t).dropna()
                series.name = t
                if len(series) >= 252:
                    series.to_csv(_cache_path(t))
                else:
                    print(f"  [SKIP] {t}: insufficient data ({len(series)} rows)")
        except Exception as e:
            print(f"  [SKIP] batch: {e}")
            continue


def load_or_fetch(tickers=None, start="2021-01-01", end="2025-12-31"):
    """Load cached prices, fetch any missing tickers, return combined DataFrame."""
    if tickers is None:
        tickers = UNIVERSE

    fetch_data(tickers, start, end)

    dfs = []
    for t in tickers:
        path = _cache_path(t)
        if os.path.exists(path):
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            if len(df) >= 252:
                dfs.append(df)

    if not dfs:
        raise ValueError("No data fetched. Check network / ticker list.")

    prices = pd.concat(dfs, axis=1).dropna()
    print(f"Loaded {len(prices.columns)} tickers, {len(prices)} trading days")
    return prices
