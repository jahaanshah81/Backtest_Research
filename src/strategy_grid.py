"""
strategy_grid.py
------------------
Phase 3: generates the "garden of forking paths" -- many candidate
strategy variants, each a defensible modeling choice a real researcher
might have made, sweeping:
  - factor weight combinations (Dirichlet-random over Value/Quality/
    Size/Momentum, so every combination is non-negative and sums to 1)
  - the momentum lookback window (126/189/252/315 trading days)
  - the momentum skip window (5/21/42 trading days)
  - portfolio construction mode (long_only / long_short)
  - number of quantile buckets (3/4/5)

Scope note: rebalance FREQUENCY is deliberately held fixed (monthly) across
every variant in the grid, rather than also swept. This is a genuine
design constraint, not an oversight: `overfitting_stats.py`'s
Probability-of-Backtest-Overfitting (CSCV) needs a single T x N matrix of
returns sharing the exact same T dates across all N trials -- mixing
monthly and quarterly rebalancers would give each variant a different
number/spacing of periods, which breaks the combinatorial slicing CSCV
depends on. Every other dimension above still varies freely.

Each variant is run through the IDENTICAL `walk_forward.walk_forward_backtest`
engine used everywhere else in this project -- there is no separate "grid
mode" backtester, so every trial is exactly as point-in-time-correct and
cost-aware as the headline strategy.
"""

import numpy as np
import pandas as pd

from walk_forward import walk_forward_backtest, annualized_sharpe

FACTOR_NAMES = ["value", "quality", "size", "momentum"]


def generate_variant_grid(n_variants: int = 100, seed: int = 42) -> list:
    """Generates `n_variants` candidate strategy specifications (see module docstring for what varies)."""
    rng = np.random.default_rng(seed)
    variants = []
    for i in range(n_variants):
        w = rng.dirichlet(np.ones(len(FACTOR_NAMES)))
        variants.append({
            "variant_id": i,
            "weights": {name: float(w[j]) for j, name in enumerate(FACTOR_NAMES)},
            "momentum_lookback_days": int(rng.choice([126, 189, 252, 315])),
            "momentum_skip_days": int(rng.choice([5, 21, 42])),
            "mode": str(rng.choice(["long_only", "long_short"])),
            "n_quantiles": int(rng.choice([3, 4, 5])),
        })
    return variants


def run_strategy_grid(variants: list, rebalance_dates: list, universe_calendar: dict, price_index: dict,
                       fundamentals_index: dict, spread_bps: float = 5.0, impact_coef: float = 15.0,
                       aum: float = 50_000_000.0, fundamentals_lag_days: int = 1, verbose: bool = True):
    """
    Runs every variant through the walk-forward engine.

    Returns
    -------
    (returns_matrix, summary_df):
      returns_matrix : pd.DataFrame, index=date, columns=variant_id, net
                        period returns (0.0 for any period a variant
                        couldn't trade -- e.g. transiently too few names
                        -- so every column shares the same T rows, as
                        required by the PBO/CSCV matrix in overfitting_stats.py).
      summary_df : pd.DataFrame, one row per variant, with its parameters,
                   annualized Sharpe, cumulative return, and period count.
    """
    returns, summaries = {}, []
    for v in variants:
        result = walk_forward_backtest(
            rebalance_dates, universe_calendar, price_index, fundamentals_index, v["weights"],
            mode=v["mode"], n_quantiles=v["n_quantiles"], spread_bps=spread_bps, impact_coef=impact_coef,
            aum=aum, fundamentals_lag_days=fundamentals_lag_days,
            momentum_lookback_days=v["momentum_lookback_days"], momentum_skip_days=v["momentum_skip_days"],
        )
        if result.empty:
            continue
        s = result.set_index("date")["net_return"]
        returns[v["variant_id"]] = s
        summaries.append({
            "variant_id": v["variant_id"],
            **{f"weight_{k}": val for k, val in v["weights"].items()},
            "momentum_lookback_days": v["momentum_lookback_days"],
            "momentum_skip_days": v["momentum_skip_days"],
            "mode": v["mode"], "n_quantiles": v["n_quantiles"],
            "sharpe": annualized_sharpe(s), "n_periods": len(s), "cum_return": float((1 + s).prod() - 1),
        })
        if verbose and (v["variant_id"] + 1) % 5 == 0:
            print(f"  ...{v['variant_id'] + 1}/{len(variants)} variants backtested")

    returns_matrix = pd.DataFrame(returns).reindex(rebalance_dates[:-1]).fillna(0.0)
    summary_df = pd.DataFrame(summaries).sort_values("sharpe", ascending=False).reset_index(drop=True)
    return returns_matrix, summary_df


# ══════════════════════════════════════════════════════════════════════════════
# CLI Sanity Check
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Validates:
      1. Every generated variant's factor weights are non-negative and
         sum to 1.0 (Dirichlet property).
      2. Running a small grid produces a returns matrix with the expected
         shape (same T for every variant) and a summary with plausible,
         finite Sharpe ratios (no NaN/inf from a degenerate variant).
      3. There is genuine DISPERSION in Sharpe across variants -- if every
         variant produced an identical Sharpe, the grid wouldn't be
         testing anything (a real risk if factor weighting had no effect,
         e.g. a bug that ignored the weights argument).
    Run from Project_3/src: python strategy_grid.py
    """
    from point_in_time_universe import fetch_and_cache_wikipedia_tables, get_universe
    from price_data import load_or_download_prices
    from factors import build_price_index
    from fundamentals_data import load_cik_ticker_map, build_fundamentals_panel, build_fundamentals_index
    from walk_forward import generate_rebalance_dates

    print("Strategy variant grid sanity check\n" + "-" * 60)

    variants = generate_variant_grid(n_variants=8, seed=1)
    for v in variants:
        total_w = sum(v["weights"].values())
        assert all(val >= 0 for val in v["weights"].values()), "All factor weights must be non-negative"
        assert abs(total_w - 1.0) < 1e-9, f"Weights must sum to 1.0, got {total_w}"
    print(f"Confirmed: all {len(variants)} generated variants have non-negative weights summing to 1.0.")

    test_tickers = ["AAPL", "MSFT", "JPM", "XOM", "KO", "WMT", "PG", "JNJ",
                     "GOOGL", "V", "MA", "HD", "UNH", "PFE", "CSCO"]
    start, end = "2018-01-01", "2023-12-31"
    prices = load_or_download_prices(test_tickers, start="2016-01-01")
    price_index = build_price_index(prices)
    cik_map = load_cik_ticker_map()
    panel = build_fundamentals_panel(test_tickers, cik_map)
    fundamentals_index = build_fundamentals_index(panel)
    rebalance_dates = generate_rebalance_dates(price_index, start, end, freq="M")
    constituents, changes = fetch_and_cache_wikipedia_tables()
    universe_calendar = {d: (get_universe(d, constituents, changes) & set(test_tickers)) for d in rebalance_dates}

    returns_matrix, summary = run_strategy_grid(variants, rebalance_dates, universe_calendar,
                                                 price_index, fundamentals_index)
    print(f"\nReturns matrix shape: {returns_matrix.shape} (T periods x N variants)")
    assert returns_matrix.shape[1] == len(summary), "Every variant with data should have a column and a summary row"
    assert np.isfinite(summary["sharpe"]).all(), "No variant's Sharpe should be NaN/inf"

    print(f"\nSharpe distribution across variants: min={summary['sharpe'].min():.3f}, "
          f"mean={summary['sharpe'].mean():.3f}, max={summary['sharpe'].max():.3f}, "
          f"std={summary['sharpe'].std():.3f}")
    assert summary["sharpe"].std() > 0.01, \
        "Variants should show genuine Sharpe dispersion -- near-zero std would suggest weights aren't affecting results"
    print("Confirmed: meaningful Sharpe dispersion across variants (the factor weights are genuinely doing something).")

    print(f"\nTop 3 variants by in-sample Sharpe:\n{summary.head(3).to_string()}")
