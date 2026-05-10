import pandas as pd

Z_ENTRY = 2.0
Z_EXIT = 0.5


def calculate_spread(y, x, hedge_ratio):
    """Compute spread = y - hedge_ratio * x."""
    return y - hedge_ratio * x


def calculate_zscore(spread, lookback=252):
    """Rolling z-score over the given lookback window."""
    roll_mean = spread.rolling(lookback, min_periods=lookback).mean()
    roll_std = spread.rolling(lookback, min_periods=lookback).std()
    zscore = (spread - roll_mean) / roll_std
    return zscore


def generate_signals(zscore, entry_thresh=Z_ENTRY, exit_thresh=Z_EXIT):
    """
    Generate trading signals from z-score:
      1 = long the spread (buy y, sell x)
     -1 = short the spread (sell y, buy x)
      0 = flat

    Entry: |z| > entry_thresh
    Exit:  |z| < exit_thresh (when in a position), or when z crosses zero
    """
    signals = pd.Series(0, index=zscore.index, dtype=int)
    position = 0

    for i in range(1, len(zscore)):
        z = zscore.iloc[i]
        z_prev = zscore.iloc[i - 1]

        if pd.isna(z) or pd.isna(z_prev):
            signals.iloc[i] = position
            continue

        if position == 0:
            if z <= -entry_thresh:
                position = 1
            elif z >= entry_thresh:
                position = -1
        elif position == 1:
            if z >= -exit_thresh:
                position = 0
        elif position == -1:
            if z <= exit_thresh:
                position = 0

        signals.iloc[i] = position

    return signals
