"""
Statistical Arbitrage — Pairs Trading Pipeline
================================================
Correlation filter -> Engle-Granger cointegration -> walk-forward backtest.
Pairs selected on 2021-2023, backtested on 2021-2025 with T+1 execution.
"""
import matplotlib
matplotlib.use("Agg")

import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np

from data import load_or_fetch
from pair_selection import find_pairs, CORR_THRESHOLD, P_THRESHOLD
from strategy import calculate_spread, calculate_zscore, Z_ENTRY, Z_EXIT
from backtest import backtest_pairs, backtest_single_pair
from metrics import summary_table, sharpe_ratio, max_drawdown, win_rate, annual_return

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT_DIR, exist_ok=True)


def plot_pair_overview(prices, pair, idx):
    """Normalized price overlay + spread z-score with entry/exit bands."""
    sy, sx = pair["stock_y"], pair["stock_x"]
    hr = pair["hedge_ratio"]
    common = prices[[sy, sx]].dropna()

    spread = calculate_spread(common[sy], common[sx], hr)
    zscore = calculate_zscore(spread, 252)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    norm_y = common[sy] / common[sy].iloc[0]
    norm_x = common[sx] / common[sx].iloc[0]
    axes[0].plot(common.index, norm_y, label=sy, linewidth=1)
    axes[0].plot(common.index, norm_x, label=sx, linewidth=1)
    axes[0].set_title(f"{sy} / {sx} — Normalized Prices (hedge ratio={hr:.4f})")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(common.index, spread, label="Spread", color="purple", linewidth=0.8)
    axes[1].axhline(0, color="black", linewidth=0.5, linestyle="--")
    axes[1].set_title(f"Spread = {sy} - {hr:.4f} * {sx}")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(common.index, zscore, label="Z-score", color="blue", linewidth=0.8)
    axes[2].axhline(Z_ENTRY, color="red", linestyle="--", linewidth=0.8, label=f"+{Z_ENTRY}")
    axes[2].axhline(-Z_ENTRY, color="green", linestyle="--", linewidth=0.8, label=f"-{Z_ENTRY}")
    axes[2].axhline(Z_EXIT, color="red", linestyle=":", linewidth=0.5, label=f"+{Z_EXIT}")
    axes[2].axhline(-Z_EXIT, color="green", linestyle=":", linewidth=0.5, label=f"-{Z_EXIT}")
    axes[2].axhline(0, color="black", linewidth=0.5)
    axes[2].fill_between(common.index, Z_EXIT, Z_ENTRY, alpha=0.05, color="gray")
    axes[2].fill_between(common.index, -Z_ENTRY, -Z_EXIT, alpha=0.05, color="gray")
    axes[2].set_title("Z-Score with Entry/Exit Bands")
    axes[2].legend(loc="upper right", fontsize=7)
    axes[2].grid(True, alpha=0.3)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator())

    plt.tight_layout()
    path = os.path.join(OUT_DIR, f"pair_overview_{idx}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_backtest_results(backtest_results):
    """Aggregate PnL curve across all backtested pairs."""
    if not backtest_results:
        print("No results to plot.")
        return None

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    all_cum = None
    for i, res in enumerate(backtest_results):
        cum = (1 + res["daily_returns"]).cumprod()
        sy, sx = res["pair_info"]["stock_y"], res["pair_info"]["stock_x"]
        axes[0].plot(cum.index, cum, linewidth=0.8, label=f"{sy}/{sx}", alpha=0.8)
        if all_cum is None:
            all_cum = res["daily_returns"].to_frame("r")
        else:
            all_cum = all_cum.join(res["daily_returns"].to_frame(f"r_{i}"), how="outer")

    axes[0].set_title("Cumulative Return per Pair (Equal Weight)")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.3)
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    if all_cum is not None:
        eq_returns = all_cum.mean(axis=1)
        cum_eq = (1 + eq_returns).cumprod()
        peak = cum_eq.cummax()
        dd = (cum_eq - peak) / peak

        axes[1].plot(cum_eq.index, cum_eq, color="navy", linewidth=1.2, label="Equal-Weight Portfolio")
        axes[1].fill_between(dd.index, 0, dd.values, color="red", alpha=0.3, label="Drawdown")
        axes[1].set_title(f"Equal-Weight Portfolio | Sharpe={sharpe_ratio(eq_returns):.2f} | "
                          f"Max DD={max_drawdown(eq_returns)*100:.2f}% | "
                          f"Win Rate={win_rate(eq_returns)*100:.1f}%")
        axes[1].legend(fontsize=7)
        axes[1].grid(True, alpha=0.3)
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "backtest_results.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def sensitivity_scan(prices, pairs):
    """Sweep Z_ENTRY from 1.5 to 2.5, report Sharpe and turnover for the top pair."""
    if not pairs:
        return
    pair = pairs[0]
    print("\n" + "=" * 70)
    print("  Z_ENTRY Sensitivity Scan (top pair)")
    print("=" * 70)
    print(f"  {'Z_ENTRY':>8s}  {'Sharpe':>8s}  {'Max DD':>8s}  {'Trades':>8s}")
    print("-" * 70)

    for z_entry in [1.5, 1.75, 2.0, 2.25, 2.5]:
        z_exit = z_entry / 4
        res = backtest_single_pair(prices, pair["stock_y"], pair["stock_x"],
                                   z_entry=z_entry, z_exit=z_exit)
        if res:
            r = res["daily_returns"]
            sr = sharpe_ratio(r)
            cum = (1 + r).cumprod()
            peak = cum.cummax()
            mdd = ((cum - peak) / peak).min()
            n_trades = (res["signals"].diff().abs() > 0).sum()
            print(f"  {z_entry:>8.2f}  {sr:>8.2f}  {mdd:>8.2%}  {n_trades:>8d}")

    print("-" * 70)


def main():
    print("=" * 60)
    print("Statistical Arbitrage — Full Pipeline")
    print("=" * 60)

    # 1. Fetch data
    print("\n[1/5] Fetching price data...")
    prices = load_or_fetch()

    # 2. Find pairs on 2021-2023 (in-sample)
    print(f"\n[2/5] Finding pairs on 2021-2023 (corr>{CORR_THRESHOLD}, p<{P_THRESHOLD})...")
    train_prices = prices.loc[:"2023-12-31"]
    pairs = find_pairs(train_prices)

    if len(pairs) == 0:
        print("No cointegrated pairs found.")
        return

    print("\nTop cointegrated pairs (in-sample):")
    for p in pairs[:10]:
        print(f"  {p['stock_y']}/{p['stock_x']} | p={p['p_value']:.4f} | "
              f"HR={p['hedge_ratio']:.4f} | half-life={p['half_life']:.0f}d | corr={p['correlation']:.3f}")

    # 3. Backtest on full period
    print(f"\n[3/5] Backtesting top 5 pairs (full period, T+1 execution)...")
    backtest_results = backtest_pairs(prices, pairs, top_n=5)

    # 4. Performance summary
    print(f"\n[4/5] Performance Summary")
    print("-" * 60)
    table = summary_table(backtest_results)
    print(table.to_string(index=False))

    # 5. Sensitivity analysis
    print(f"\n[5/5] Sensitivity Analysis")
    sensitivity_scan(prices, pairs)

    # 6. Plots
    print(f"\nGenerating charts...")
    for i, res in enumerate(backtest_results):
        plot_pair_overview(prices, res["pair_info"], i + 1)

    plot_backtest_results(backtest_results)
    print(f"Charts saved to: {OUT_DIR}/")
    print("\nDone.")


if __name__ == "__main__":
    main()
