import numpy as np
import pandas as pd
from pair_selection import hedge_ratio
from strategy import calculate_spread, calculate_zscore, Z_ENTRY, Z_EXIT

TC = 0.0005
RECAL_INTERVAL = 20


def backtest_single_pair(prices, stock_y, stock_x, formation=252, stop_loss_mult=1.5,
                          z_entry=Z_ENTRY, z_exit=Z_EXIT):
    """
    Walk-forward backtest with T+1 execution and rolling hedge ratio.
    Stop-loss: exit if |z| > z_entry * stop_loss_mult while in position.
    """
    common = prices[[stock_y, stock_x]].dropna()
    total = len(common)
    if total < formation + 126:
        return None

    signals = pd.Series(0, index=common.index, dtype=int)
    returns = pd.Series(0.0, index=common.index)
    hr_series = pd.Series(np.nan, index=common.index)

    current_hr = None
    last_hr_update = 0

    for t in range(formation, total):
        if current_hr is None or t - last_hr_update >= RECAL_INTERVAL:
            lookback_start = max(0, t - 252)
            y_hist = common[stock_y].iloc[lookback_start:t]
            x_hist = common[stock_x].iloc[lookback_start:t]
            current_hr = hedge_ratio(y_hist, x_hist)
            last_hr_update = t

        hr_series.iloc[t] = current_hr

        y_all = common[stock_y].iloc[:t + 1]
        x_all = common[stock_x].iloc[:t + 1]
        spread = calculate_spread(y_all, x_all, current_hr)
        zscore = calculate_zscore(spread, lookback=min(252, t + 1))
        z = zscore.iloc[-1]

        if not pd.isna(z):
            prev_signal = signals.iloc[t - 1] if t > 0 else 0

            if prev_signal != 0 and abs(z) > z_entry * stop_loss_mult:
                signals.iloc[t] = 0
            elif prev_signal == 0:
                if z <= -z_entry:
                    signals.iloc[t] = 1
                elif z >= z_entry:
                    signals.iloc[t] = -1
            elif prev_signal == 1:
                signals.iloc[t] = 0 if z >= -z_exit else 1
            elif prev_signal == -1:
                signals.iloc[t] = 0 if z <= z_exit else -1

        pos = signals.iloc[t - 1] if t > formation else 0

        if pos != 0:
            r_y = common[stock_y].pct_change().iloc[t]
            r_x = common[stock_x].pct_change().iloc[t]
            ret = (r_y - r_x) if pos == 1 else (-r_y + r_x)

            if t > formation and signals.iloc[t - 1] != signals.iloc[t - 2]:
                ret -= 2 * TC

            returns.iloc[t] = ret

    active = returns[returns != 0]
    if len(active) == 0:
        return None

    return {
        "stock_y": stock_y,
        "stock_x": stock_x,
        "returns": returns,
        "signals": signals,
        "hr_series": hr_series,
        "active_returns": active,
        "daily_returns": returns,
    }


def backtest_pairs(prices, pairs, top_n=5):
    """Run backtest on top N pairs."""
    results = []
    for pair in pairs[:top_n]:
        res = backtest_single_pair(prices, pair["stock_y"], pair["stock_x"])
        if res is not None:
            res["pair_info"] = pair
            results.append(res)
            print(f"  {pair['stock_y']}/{pair['stock_x']}: "
                  f"return={res['active_returns'].sum()*100:.2f}% | "
                  f"active days={len(res['active_returns'])}")
        else:
            print(f"  [SKIP] {pair['stock_y']}/{pair['stock_x']}: insufficient data")

    print(f"Backtest complete: {len(results)}/{top_n} pairs traded")
    return results
