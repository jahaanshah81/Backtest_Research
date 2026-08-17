# Statistical Arbitrage Backtester with Overfitting Correction

### Walk-Forward, Point-in-Time Multi-Factor Equity Backtesting, with Deflated Sharpe Ratio & Probability of Backtest Overfitting (Bailey & López de Prado)

---

## What This Project Does

Almost every student backtest reports a single Sharpe ratio and stops there. This project treats that
as the beginning of the analysis, not the end:

1. **Reconstructs the exact S&P 500 membership roster as it existed on any past date**, for free, from
   Wikipedia's historical index-changes table — eliminating index-membership survivorship bias.
2. **Downloads point-in-time company fundamentals from SEC EDGAR**, dated by their real regulatory
   FILING date (not fiscal period end) — eliminating fundamentals look-ahead bias.
3. **Runs a genuine walk-forward backtest**: at every monthly rebalance, forms a multi-factor
   (Value/Quality/Size/Momentum) portfolio using only information that was actually available by that
   date, holds it to the next rebalance, and nets out realistic, volume-aware transaction costs.
4. **Generates dozens of candidate strategy variants** — the "garden of forking paths" a real
   researcher explores (factor weights, momentum windows, portfolio construction) — through the
   identical backtest engine.
5. **Corrects for backtest overfitting and selection bias directly**, using the Deflated Sharpe Ratio
   and the Probability of Backtest Overfitting (Bailey & López de Prado), rather than reporting the
   best-of-grid Sharpe ratio at face value.
6. **Deliberately reproduces a common look-ahead-bias bug** (dating fundamentals by fiscal period end
   instead of filing date) and quantifies its actual effect on the SAME strategy, side by side.

## Why It Matters

Backtest-overfitting awareness — the discipline of asking "how many strategies did I try before
reporting this one?" — is a mark of research maturity that mirrors what quant research desks actually
care about. Almost no student applicant corrects for multiple-testing bias in strategy selection; this
project does, with real numbers, not just a description of the idea.

## A Real, Documented Data-Honesty Tradeoff

Full CRSP/Sharadar-grade survivorship-bias-free equity data — including price history for companies
that were fully delisted (bankruptcy, acquisition) — is paid-only. This project uses entirely free data
and is explicit about what that does and does not solve:

| Bias source | Solved for free? | How |
|---|---|---|
| Index-membership survivorship bias | **Yes** | Point-in-time S&P 500 roster reconstructed from Wikipedia's historical changes table |
| Fundamentals look-ahead bias | **Yes** | SEC EDGAR's real filing dates, not fiscal period end |
| Delisted-stock price survivorship bias | **No — documented, not hidden** | Would require a paid dataset (CRSP/Sharadar/Norgate); this project uses a basket of durable, still-listed large-caps |

## Headline Results (from the most recent `run_experiment.py` run — re-run to refresh)

25-ticker large-cap universe, 2018-01 to present, monthly rebalance, 60 candidate strategy variants:

| Metric | Value |
|---|---|
| Headline strategy (equal-weight 4-factor) annualized Sharpe, net of costs | 1.070 |
| Headline strategy cumulative net return (8.5 years) | 489.1% |
| Naively-selected "best" variant (of 60) annualized Sharpe | **1.128** |
| **Deflated Sharpe Ratio for that "best" variant** | **62.1%** (not the 95%+ needed for confidence in genuine skill) |
| Minimum track record length for 95% confidence | **239.2 years** (we have 8.5) |
| Probability of Backtest Overfitting (CSCV) | 42.9% |
| Look-ahead bias demo: naive vs. correct pipeline | +0.024 Sharpe / **+97.5 percentage points** of cumulative return, from one date-selection bug |
| Out-of-sample check: train-period "winner"'s rank once tested on genuinely new data | **54th of 60** (train Sharpe 0.298 → test Sharpe -0.115) |
| Effective (correlation-adjusted) number of independent trials among the 60 variants | **2.1** (avg. pairwise correlation 0.467) |
| DSR recomputed using that effective trial count (vs. 62.1% using raw N=60) | **99.5%** |

**The headline finding:** an impressive-looking backtest (1.128 Sharpe, 517% cumulative return) that,
once honestly corrected for having tried 60 variants to find it, turns out to have only ~62% confidence
of reflecting genuine skill — nowhere near the 95% a rigorous claim would require, and would need 239
years of data to confirm. This is exactly the discipline most student projects skip. See
`report/report.md` for the full numbers, methodology, and discussion.

## Three Further Enhancements (post-launch)

These reuse the ALREADY-COMPUTED strategy grid and headline results — no new backtests needed — to
attack the overfitting question from three additional, complementary angles:

1. **Out-of-sample selection validation** (`oos_selection_validation.py`). A genuinely chronological
   train/test split: pick the best-looking variant using ONLY the early (train) period — exactly as a
   researcher would have done live — then check how that SAME variant performed once real, later
   (test) data arrived. Result: the train-period "winner" (variant 15, train Sharpe 0.298) ranked
   **54th of 60** out-of-sample (test Sharpe -0.115), well below the honest equal-weight headline
   strategy's test-period Sharpe (0.491) — a live, concrete demonstration of exactly the overfitting risk
   DSR/PBO warn about mathematically. Validated with a positive control: on synthetic data with one
   genuinely-skilled variant, that variant IS correctly identified in-sample and continues to rank #1
   out-of-sample, confirming the machinery recognizes real skill when it is actually present.
2. **Effective number of independent trials** (`overfitting_stats.py`'s `effective_number_of_trials`).
   DSR/PBO's N is the raw count of variants tried, but many of this grid's 60 variants are just
   reweighted combinations of the same four factors (average pairwise correlation: 0.467) — a standard
   correction (N_eff = N / (1 + (N-1)·ρ̄)) gives an effective trial count of only **2.1**. Recomputing DSR
   with N_eff=2.1 instead of raw N=60 shifts it from 62.1% to **99.5%** — both numbers are shown side by
   side in the dashboard rather than picking one, since the true correction genuinely lies between them
   (an acknowledged ambiguity in the DSR/PBO literature itself, not a gap unique to this project).
3. **Historical crisis stress testing** (`stress_testing.py`). Filters the already-computed returns down
   to three real historical crisis windows (2018 Q4 selloff, COVID-19 crash, 2022 bear market). The
   full-sample naive-best variant lost less than the honest headline strategy in all three windows,
   plausibly linked to its heavier Quality-factor tilt — though since that variant was selected using the
   full sample (which includes these very months), this is a within-sample observation, not an
   independent confirmation of genuine crisis-hedging skill.

## Project Structure

```
Project_3/
├── README.md
├── requirements.txt
├── data/
│   └── raw/                       ← cached Parquet/CSV data (universe, prices, fundamentals, risk-free rate)
├── src/
│   ├── point_in_time_universe.py  ← point-in-time S&P 500 membership reconstruction
│   ├── price_data.py              ← yfinance price download + cache
│   ├── fundamentals_data.py       ← SEC EDGAR point-in-time fundamentals (real filing dates)
│   ├── risk_free_rate.py          ← FRED 3-month T-bill rate
│   ├── factors.py                 ← Value/Quality/Size/Momentum point-in-time factor construction
│   ├── transaction_costs.py       ← spread + square-root-law market-impact cost model
│   ├── portfolio_construction.py  ← long-only / long-short quantile portfolio construction
│   ├── walk_forward.py            ← THE no-lookahead walk-forward backtest engine
│   ├── strategy_grid.py           ← many candidate strategy variants ("garden of forking paths")
│   ├── overfitting_stats.py       ← Deflated Sharpe Ratio, MinTRL, PBO, effective-N correction
│   ├── lookahead_bias_demo.py     ← controlled correct-vs-naive look-ahead-bias comparison
│   ├── oos_selection_validation.py ← chronological train/test check on the strategy-selection process
│   ├── stress_testing.py          ← real historical crisis-window performance
│   ├── run_experiment.py          ← MAIN SCRIPT — runs the full pipeline
│   └── dashboard.py               ← interactive Streamlit app (12 tabs)
└── results/
    └── tables/                     ← all result tables (CSVs)
```

## How to Run

```powershell
pip install -r requirements.txt
cd Project_3

# Run the full pipeline (takes several minutes -- backtests dozens of strategy variants)
python src/run_experiment.py

# Explore interactively
streamlit run src/dashboard.py
```

Every source file also runs its own validation suite standalone (`python src/overfitting_stats.py`,
`python src/point_in_time_universe.py`, etc.) — each independently validates its own correctness against
a named reference (e.g. `overfitting_stats.py`'s Minimum Track Record Length calculation reproduces the
source paper's own worked numeric example almost exactly) before being trusted for the main pipeline.

## Methodology Notes (read before citing numbers)

- **This project's data is free, and honest about what that means.** See the data-honesty table above.
  All numbers reflect a basket of durable, still-listed large-cap tickers, not the full historical S&P
  500 including companies that no longer trade at all.
- **A subtle, easy-to-miss bug, found and fixed during development.** Reconstructing point-in-time
  index membership by undoing historical change events must process them in REVERSE-chronological
  order (most recent first) — undoing them in ascending order silently mishandles any ticker that went
  through more than one add/remove cycle within the undo window. Caught via a plausibility check
  (expected roster size ~500, got 598) before it could contaminate any downstream result. See
  `point_in_time_universe.py`.
- **PBO's own single-estimate variance is real.** A single Probability-of-Backtest-Overfitting point
  estimate can deviate substantially from its true expectation, because the CSCV combinations share
  overlapping blocks and are therefore correlated, not independent. Discovered and precisely quantified
  while validating `overfitting_stats.py`'s own implementation — see that module's docstring and the
  dashboard's Backtest Overfitting tab.
- **Every statistical formula is independently verified, not assumed.** The Deflated Sharpe Ratio and
  Minimum Track Record Length formulas were checked against Wikipedia's dedicated "Deflated Sharpe
  ratio" page (itself citing Bailey & López de Prado 2014); MinTRL's implementation reproduces the
  source paper's own worked numeric example (annualized SR\*=0.95 → ~3.0 years) almost exactly.
- **Transaction costs are estimated from real trailing dollar volume**, not a flat guess — a
  square-root-law market-impact term (the same well-known empirical regularity used, and empirically
  validated on real order-book data, in the companion Project_2 LOB microstructure project) scaled by
  each name's own real trailing average daily dollar volume.
- **Look-ahead bias does not necessarily inflate every result.** The Look-Ahead Bias Demo module
  reports this project's own measured direction honestly on this specific dataset/window — see
  `report/report.md` for the finding and its interpretation.
- **Sharpe ratios are computed as mean/std of returns, without subtracting the risk-free rate.** This
  is a common simplification; `risk_free_rate.py` is built, validated standalone, and available, but not
  yet wired into every Sharpe calculation in the pipeline. Subtracting the (modest, ~2% average annualized
  over this window) risk-free rate would reduce the ABSOLUTE Sharpe figures reported somewhat, but has
  little effect on the RELATIVE ranking/dispersion of strategy variants that the DSR/PBO analysis
  actually depends on. Documented here rather than silently left unstated.
