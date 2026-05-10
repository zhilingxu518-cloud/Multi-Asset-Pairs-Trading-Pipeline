import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.api import OLS, add_constant

CORR_THRESHOLD = 0.7
P_THRESHOLD = 0.05
MIN_HALF_LIFE = 1
MAX_HALF_LIFE = 126


def correlation_filter(prices, threshold=CORR_THRESHOLD):
    """First-pass filter: keep pairs with high correlation to reduce cointegration test load."""
    corr = prices.corr()
    pairs = []
    tickers = list(prices.columns)
    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            if corr.iloc[i, j] >= threshold:
                pairs.append((tickers[i], tickers[j], corr.iloc[i, j]))
    pairs.sort(key=lambda x: x[2], reverse=True)
    print(f"Correlation filter: {len(pairs)} pairs above {threshold}")
    return pairs


def estimate_half_life(spread):
    """Estimate Ornstein-Uhlenbeck half-life for mean reversion speed."""
    spread = spread.dropna().values
    spread_lag = spread[:-1]
    spread_diff = np.diff(spread)

    X = add_constant(spread_lag)
    model = OLS(spread_diff, X).fit()
    theta = model.params.iloc[1] if hasattr(model.params, 'iloc') else model.params[1]

    if theta >= 0:
        return np.inf

    half_life = -np.log(2) / theta
    return half_life


def hedge_ratio(y, x):
    """OLS hedge ratio: y = alpha + beta * x + eps."""
    y = _as_series(y)
    x = _as_series(x)
    X = add_constant(x)
    model = OLS(y, X).fit()
    return model.params.iloc[1] if hasattr(model.params, 'iloc') else model.params[1]


def _as_series(x):
    """Ensure x is a 1D Series."""
    if isinstance(x, pd.DataFrame):
        return x.iloc[:, 0]
    return x


def engle_granger_test(y, x):
    """Engle-Granger cointegration test. Returns (pvalue, hedge_ratio)."""
    y = _as_series(y)
    x = _as_series(x)
    X = add_constant(x)
    model = OLS(y, X).fit()
    residuals = model.resid.dropna()

    adf_result = adfuller(residuals, maxlag=1)
    pvalue = adf_result[1]

    hr = model.params.iloc[1] if hasattr(model.params, 'iloc') else model.params[1]
    return pvalue, hr


def find_cointegrated_pairs(prices, corr_pairs):
    """Run Engle-Granger on correlation-filtered pairs. Return list sorted by p-value."""
    results = []
    for t1, t2, corr in corr_pairs:
        common_idx = prices[[t1, t2]].dropna().index
        if len(common_idx) < 252:
            continue
        pvalue, hr = engle_granger_test(prices.loc[common_idx, t2], prices.loc[common_idx, t1])

        if pvalue < P_THRESHOLD:
            spread = prices.loc[common_idx, t2] - hr * prices.loc[common_idx, t1]
            hl = estimate_half_life(spread)
            if MIN_HALF_LIFE <= hl <= MAX_HALF_LIFE:
                results.append({
                    "stock_y": t2,
                    "stock_x": t1,
                    "hedge_ratio": round(hr, 4),
                    "p_value": round(pvalue, 6),
                    "half_life": round(hl, 1),
                    "correlation": round(corr, 3),
                })

    results.sort(key=lambda r: r["p_value"])
    print(f"Cointegrated pairs: {len(results)} (p<{P_THRESHOLD}, half-life {MIN_HALF_LIFE}-{MAX_HALF_LIFE}d)")
    return results


def find_pairs(prices, corr_threshold=CORR_THRESHOLD, p_threshold=P_THRESHOLD):
    """Full pair selection pipeline: correlation filter → cointegration test."""
    corr_pairs = correlation_filter(prices, corr_threshold)
    return find_cointegrated_pairs(prices, corr_pairs)
