# EdgeLens Research

A Python research study testing what makes a common market pattern reliable, built on 3 years of historical data across 97 crypto assets.

![Backtest results](results/backtest_charts.png)

## The question
A popular setup (price building a base at a defended support level) looks convincing on a chart, but how often does it actually work, and under what conditions? Instead of trusting intuition, this project measures it.

## Approach
1. **Collect data:** pulls 3 years of daily price and volume data for 97 assets from exchange APIs (via `ccxt`).
2. **Detect events:** scans the history for every instance of the setup, **2,459 events** in total.
3. **Measure outcomes:** records what happened after each event (hit target or failed) and the size of the move.
4. **Find what matters:** compares hit rates across conditions such as how long the base lasted, how volume behaved and which sector the asset belongs to.
5. **Turn findings into rules:** builds a grading model (A/B/C) and lists of assets to prioritize, treat with caution or avoid.

## Key findings
- Reliability drops sharply once a base runs too long: extended setups hit only **50%** of the time, versus 59-75% across the graded setups.
- Sudden volume spikes were a warning sign: **51%** hit rate, versus **65%** when volume stayed calm.
- Results varied widely by asset and sector, which led to a data-driven exclusion list instead of trading every chart the same way.

## Files
| File | Purpose |
|---|---|
| `edgelens_backtest.py` | Downloads data, detects events, measures outcomes, writes results |
| `edgelens_analyze.py` | Breaks results down by asset and sector and builds the priority lists |
| `results/` | Output CSVs, summary stats (`stats.json`) and charts |

## Run it
```
pip install -r requirements.txt
python edgelens_backtest.py
python edgelens_analyze.py
```

*Research project only. Not financial advice.*
