import numpy as np
import pandas as pd


def annual_return(returns, periods=252):
    """Compound annual growth rate."""
    total = (1 + returns).prod()
    years = len(returns) / periods
    if years == 0:
        return 0.0
    return total ** (1 / years) - 1


def annual_volatility(returns):
    """Annualized volatility from daily returns."""
    return returns.std() * np.sqrt(252)


def sharpe_ratio(returns, rf=0.0):
    """Annualized Sharpe ratio."""
    excess = returns - rf / 252
    if excess.std() == 0:
        return 0.0
    return excess.mean() / excess.std() * np.sqrt(252)


def max_drawdown(returns):
    """Maximum drawdown from cumulative return peak."""
    cumulative = (1 + returns).cumprod()
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak
    return drawdown.min()


def win_rate(returns):
    """Proportion of days with positive returns."""
    active = returns[returns != 0]
    if len(active) == 0:
        return 0.0
    return (active > 0).mean()


def total_return(returns):
    """Cumulative total return."""
    return (1 + returns).prod() - 1


def summary_table(backtest_results):
    """Return a DataFrame with key metrics for all pairs."""
    rows = []
    for res in backtest_results:
        r = res["daily_returns"]
        info = res["pair_info"]
        rows.append({
            "Pair": f"{info['stock_y']}/{info['stock_x']}",
            "Half-Life (d)": info["half_life"],
            "Hedge Ratio": info["hedge_ratio"],
            "Total Return": f"{total_return(r)*100:.2f}%",
            "CAGR": f"{annual_return(r)*100:.2f}%",
            "Sharpe": f"{sharpe_ratio(r):.2f}",
            "Max DD": f"{max_drawdown(r)*100:.2f}%",
            "Vol": f"{annual_volatility(r)*100:.2f}%",
            "Win Rate": f"{win_rate(r)*100:.1f}%",
            "Active Days": (r != 0).sum(),
        })
    return pd.DataFrame(rows)
