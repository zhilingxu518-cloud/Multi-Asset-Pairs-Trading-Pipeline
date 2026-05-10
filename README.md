# Statistical Arbitrage — Pairs Trading

Correlation filter -> Engle-Granger cointegration -> walk-forward backtest with T+1 execution. 46 US stocks + ETFs across 6 sectors. Pairs are selected on 2021-2023 in-sample, then traded on 2021-2025 with rolling hedge ratio recalibration every 20 days, stop-loss at 1.5x entry threshold, and 5bps round-trip cost.

## Run

```bash
pip install -r requirements.txt
python main.py
```

Outputs pair overview charts and an aggregate PnL curve in `output/`. Includes a Z_ENTRY sensitivity scan.

## Key finding

Cointegration-based pairs produce positive out-of-sample returns, but performance is sensitive to the entry threshold — wider bands (z > 2) reduce turnover and cost at the expense of fewer trades. Half-life filtering is critical: pairs with half-life < 21d or > 126d are untradable in practice.
