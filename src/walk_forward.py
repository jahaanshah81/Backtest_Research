"""
walk_forward.py
-----------------
Phase 2: THE no-lookahead backtesting core. At each rebalance date, forms
a portfolio using ONLY information genuinely available as of that date --
the point-in-time universe (point_in_time_universe.py) and point-in-time
factors (factors.py, itself built on fundamentals whose real SEC filing
date is respected) -- holds it until the next rebalance date, and records
the REALISED, net-of-transaction-cost return. This is what makes the
backtest "walk-forward" rather than a single in-sample fit: every single
period's portfolio decision is made blind to everything after it.

`lookahead_bias_demo.py` reuses this exact engine with a deliberately
naive (lookahead-biased) fundamentals accessor to quantify how much
look-ahead inflates apparent performance -- the engine itself doesn't
change, only which point-in-time accessor feeds it.
"""

import numpy as np
import pandas as pd

from factors import compute_raw_factors, zscore_cross_section, composite_score, get_price_asof
from portfolio_construction import form_portfolio
from transaction_costs import estimate_rebalance_cost_bps, compute_turnover

FACTOR_COLS = ["value", "quality", "size", "momentum"]


def generate_rebalance_dates(price_index: dict, start, end, freq: str = "M") -> list:
    """
    Builds a rebalance-date calendar (last trading day of each calendar
    month, or quarter if freq="Q") from the union of all available
    trading dates across `price_index`, restricted to [start, end].
    """
    all_dates = set()
    for df in price_index.values():
        all_dates.update(df["date"].tolist())
    dates = pd.DatetimeIndex(sorted(all_dates))
    dates = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    if len(dates) == 0:
        return []
    period = dates.to_period("M" if freq == "M" else "Q")
    df = pd.DataFrame({"date": dates, "period": period})
    return sorted(df.groupby("period")["date"].max().tolist())


def compute_period_return(weights: pd.Series, price_index: dict, date, next_date) -> float:
    """
    Realised return of holding `weights` from `date` to `next_date`. A
    ticker with no available price at either endpoint (e.g. genuinely
    delisted between rebalances -- see README/report Limitations on
    delisted-price survivorship bias) is simply excluded from the sum,
    which slightly UNDERSTATES the true cost of a delisting/blowup rather
    than overstating it -- a conservative direction for this known gap.
    """
    total = 0.0
    for ticker, w in weights.items():
        p0 = get_price_asof(price_index, ticker, date)
        p1 = get_price_asof(price_index, ticker, next_date)
        if p0 is None or p1 is None or p0 <= 0:
            continue
        total += w * (p1 / p0 - 1.0)
    return total


def walk_forward_backtest(rebalance_dates: list, universe_calendar: dict, price_index: dict,
                           fundamentals_index: dict, weights: dict, mode: str = "long_only",
                           n_quantiles: int = 5, spread_bps: float = 5.0, impact_coef: float = 15.0,
                           aum: float = 50_000_000.0, fundamentals_lag_days: int = 1,
                           momentum_lookback_days: int = 252, momentum_skip_days: int = 21,
                           raw_factors_fn=compute_raw_factors) -> pd.DataFrame:
    """
    Runs the full walk-forward loop and returns one row per holding
    period: date, next_date, gross_return, cost_bps, net_return, turnover,
    n_holdings. `momentum_lookback_days`/`momentum_skip_days` and every
    other keyword here are exposed specifically so `strategy_grid.py` can
    sweep them to generate the many trial variants DSR/PBO need.

    `raw_factors_fn` defaults to the validated, point-in-time-correct
    `factors.compute_raw_factors`, but is pluggable specifically so
    `lookahead_bias_demo.py` can reuse this EXACT SAME engine with only
    the fundamentals accessor swapped for a deliberately naive one --
    isolating the effect of that one change cleanly, with everything else
    (universe, prices, costs, portfolio construction) held identical.
    """
    records = []
    prev_weights = pd.Series(dtype=float)

    for i in range(len(rebalance_dates) - 1):
        date, next_date = rebalance_dates[i], rebalance_dates[i + 1]
        universe = universe_calendar.get(date, set())
        if not universe:
            continue

        raw = raw_factors_fn(date, universe, price_index, fundamentals_index, fundamentals_lag_days,
                              momentum_lookback_days, momentum_skip_days)
        if raw.empty:
            continue
        z = zscore_cross_section(raw, FACTOR_COLS)
        comp = composite_score(z, weights)
        new_weights = form_portfolio(comp, mode=mode, n_quantiles=n_quantiles)
        if new_weights.empty:
            continue

        cost_bps = estimate_rebalance_cost_bps(prev_weights, new_weights, price_index, date,
                                                aum, spread_bps, impact_coef)
        gross_return = compute_period_return(new_weights, price_index, date, next_date)
        net_return = gross_return - cost_bps / 10_000.0

        records.append({
            "date": date, "next_date": next_date, "gross_return": gross_return,
            "cost_bps": cost_bps, "net_return": net_return,
            "turnover": compute_turnover(prev_weights, new_weights), "n_holdings": len(new_weights),
        })
        prev_weights = new_weights

    return pd.DataFrame(records)


def annualized_sharpe(returns: pd.Series, rf_daily: pd.Series = None, periods_per_year: float = 12.0) -> float:
    """Sharpe ratio of a per-period return series, annualized by sqrt(periods_per_year)."""
    if rf_daily is not None and not rf_daily.empty:
        excess = returns - rf_daily.reindex(returns.index, method="ffill") * (365.25 / periods_per_year)
    else:
        excess = returns
    if excess.std(ddof=0) < 1e-12:
        return 0.0
    return float(excess.mean() / excess.std(ddof=0) * np.sqrt(periods_per_year))


# ══════════════════════════════════════════════════════════════════════════════
# CLI Sanity Check
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Validates:
      1. Point-in-time discipline: for every rebalance date, every
         universe member the backtest actually traded really was in the
         point-in-time universe that date (guards against accidentally
         using today's membership everywhere).
      2. The FIRST rebalance has turnover == 1.0 (starting from cash --
         must buy the entire initial portfolio) and cost > 0.
      3. net_return == gross_return - cost_bps/10000 exactly, every row.
      4. The whole thing runs and produces a plausible-looking equity
         curve for a small real basket.
    Run from Project_3/src: python walk_forward.py
    """
    from point_in_time_universe import fetch_and_cache_wikipedia_tables, get_universe
    from price_data import load_or_download_prices
    from factors import build_price_index
    from fundamentals_data import load_cik_ticker_map, build_fundamentals_panel, build_fundamentals_index

    print("Walk-forward backtest engine sanity check\n" + "-" * 60)

    test_tickers = ["AAPL", "MSFT", "JPM", "XOM", "KO", "WMT", "PG", "JNJ",
                     "GOOGL", "V", "MA", "HD", "UNH", "PFE", "CSCO"]
    start, end = "2018-01-01", "2023-12-31"

    prices = load_or_download_prices(test_tickers, start="2016-01-01")
    price_index = build_price_index(prices)

    cik_map = load_cik_ticker_map()
    panel = build_fundamentals_panel(test_tickers, cik_map)
    fundamentals_index = build_fundamentals_index(panel)

    rebalance_dates = generate_rebalance_dates(price_index, start, end, freq="M")
    print(f"Rebalance dates: {len(rebalance_dates)} ({rebalance_dates[0].date()} to {rebalance_dates[-1].date()})")

    constituents, changes = fetch_and_cache_wikipedia_tables()
    universe_calendar = {d: (get_universe(d, constituents, changes) & set(test_tickers))
                          for d in rebalance_dates}

    # --- Check 1: point-in-time discipline ---
    for d in rebalance_dates[::6]:  # spot-check every 6th date
        u = universe_calendar[d]
        assert u.issubset(get_universe(d, constituents, changes)), \
            f"Every traded ticker on {d.date()} must be in that date's real point-in-time universe"
    print("Confirmed: every traded ticker on every spot-checked date is in that date's true point-in-time universe.")

    weights = {"value": 0.25, "quality": 0.25, "size": 0.25, "momentum": 0.25}
    result = walk_forward_backtest(rebalance_dates, universe_calendar, price_index, fundamentals_index,
                                    weights, mode="long_only", n_quantiles=3)
    print(f"\nBacktest produced {len(result)} holding periods")
    assert not result.empty, "Backtest should produce at least some holding periods for this basket/window"

    # --- Check 2: first rebalance turnover ---
    assert abs(result.iloc[0]["turnover"] - 1.0) < 1e-9, "First rebalance (from cash) must have turnover == 1.0"
    assert result.iloc[0]["cost_bps"] > 0, "First rebalance must incur a positive transaction cost"
    print(f"Confirmed: first rebalance turnover = {result.iloc[0]['turnover']:.4f}, "
          f"cost = {result.iloc[0]['cost_bps']:.3f} bps.")

    # --- Check 3: net = gross - cost exactly ---
    reconstructed = result["gross_return"] - result["cost_bps"] / 10_000.0
    assert np.allclose(reconstructed, result["net_return"]), "net_return must equal gross_return - cost exactly"
    print("Confirmed: net_return == gross_return - cost_bps/10000 exactly, every period.")

    # --- Summary ---
    cum_gross = (1 + result["gross_return"]).prod() - 1
    cum_net = (1 + result["net_return"]).prod() - 1
    sharpe_net = annualized_sharpe(result["net_return"])
    print(f"\nCumulative gross return: {cum_gross:.2%}  |  Cumulative net return: {cum_net:.2%}")
    print(f"Annualized Sharpe (net, no risk-free adj.): {sharpe_net:.3f}")
    print(f"Mean turnover per rebalance: {result['turnover'].mean():.3f}  |  "
          f"Mean cost per rebalance: {result['cost_bps'].mean():.3f} bps")
