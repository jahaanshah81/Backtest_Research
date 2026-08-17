"""
lookahead_bias_demo.py
------------------------
Phase 5: a CONTROLLED experiment quantifying how much a common, entirely
realistic look-ahead-bias mistake inflates apparent backtested
performance -- using a fundamental fact's FISCAL PERIOD END date (e.g.
"2023-09-30") as the "available as of" date, instead of the date it was
ACTUALLY PUBLICLY FILED (e.g. "2023-11-03", more than a month later).

This is one of the most common real-world backtesting mistakes, and it
looks completely innocuous in code -- `df[df.period_end <= as_of_date]`
reads as perfectly reasonable -- which is exactly why it is dangerous and
worth demonstrating concretely rather than only describing abstractly.

Method: a deliberately naive, PARALLEL fundamentals accessor is built
(mirroring `factors.compute_raw_factors`, reusing everything else
unchanged -- price index, universe, transaction costs, portfolio
construction) so the exact same `walk_forward.walk_forward_backtest`
engine can be run TWICE on the IDENTICAL data and IDENTICAL strategy
weights, differing ONLY in which date each fundamental fact is deemed
"available" from. Any performance difference between the two runs is
attributable ENTIRELY to the look-ahead leak.
"""

import numpy as np
import pandas as pd

from factors import get_price_asof, compute_momentum_asof
from walk_forward import walk_forward_backtest, annualized_sharpe


def build_naive_fundamentals_index(panel: pd.DataFrame) -> dict:
    """Like `fundamentals_data.build_fundamentals_index`, but sorted/searched by fiscal `end` date, not `filed` date."""
    index = {}
    for (ticker, tag), grp in panel.groupby(["ticker", "tag"]):
        index[(ticker, tag)] = grp.sort_values("end").reset_index(drop=True)
    return index


def as_of_value_naive(index: dict, ticker: str, tag: str, as_of_date) -> float:
    """
    THE deliberate bug: treats a fact as "available" from its fiscal
    PERIOD END date rather than its real filing date -- e.g. a Q3 fact
    (period end 2023-09-30) would incorrectly be considered known
    starting 2023-09-30, when it was not actually public until the 10-Q
    was filed around 5-6 weeks later.
    """
    df = index.get((ticker, tag))
    if df is None or df.empty:
        return None
    pos = df["end"].searchsorted(pd.Timestamp(as_of_date), side="right") - 1
    if pos < 0:
        return None
    return df.iloc[pos]["val"]


def compute_raw_factors_naive(as_of_date, universe: set, price_index: dict, naive_fundamentals_index: dict,
                               fundamentals_lag_days: int = 0, momentum_lookback_days: int = 252,
                               momentum_skip_days: int = 21) -> pd.DataFrame:
    """
    Deliberately-naive parallel of `factors.compute_raw_factors` -- IDENTICAL
    in every way (same momentum logic, same market-cap/value/quality
    formulas) except it calls `as_of_value_naive` instead of the correct
    `fundamentals_data.as_of_value_fast`. `fundamentals_lag_days` is
    accepted (for a matching call signature with the correct version, so
    both can be passed interchangeably as `walk_forward_backtest`'s
    `raw_factors_fn`) but intentionally UNUSED -- the whole point is that
    the naive version has no concept of a real filing-date grace period.
    """
    rows = []
    for ticker in universe:
        price = get_price_asof(price_index, ticker, as_of_date)
        if price is None or price <= 0:
            continue

        shares = as_of_value_naive(naive_fundamentals_index, ticker, "EntityCommonStockSharesOutstanding", as_of_date)
        eps = as_of_value_naive(naive_fundamentals_index, ticker, "EarningsPerShareBasic", as_of_date)
        ni = as_of_value_naive(naive_fundamentals_index, ticker, "NetIncomeLoss", as_of_date)
        se = as_of_value_naive(naive_fundamentals_index, ticker, "StockholdersEquity", as_of_date)
        momentum = compute_momentum_asof(price_index, ticker, as_of_date, momentum_lookback_days, momentum_skip_days)

        market_cap = (shares * price) if shares and shares > 0 else None
        value = (eps / price) if eps is not None else None
        quality = (ni / se) if (ni is not None and se is not None and se > 0) else None
        size = (-np.log(market_cap)) if market_cap and market_cap > 0 else None

        rows.append({"ticker": ticker, "price": price, "market_cap": market_cap,
                      "value": value, "quality": quality, "size": size, "momentum": momentum})

    if not rows:
        return pd.DataFrame(columns=["price", "market_cap", "value", "quality", "size", "momentum"])
    return pd.DataFrame(rows).set_index("ticker")


def compare_correct_vs_naive(rebalance_dates: list, universe_calendar: dict, price_index: dict,
                              fundamentals_index: dict, naive_fundamentals_index: dict, weights: dict,
                              **backtest_kwargs) -> dict:
    """
    Runs the SAME strategy (same weights, same every other setting) through
    the walk-forward engine twice: once with the correct, point-in-time
    fundamentals accessor, once with the naive period-end-date accessor.

    Returns
    -------
    dict with both result DataFrames and a summary comparing their
    annualized Sharpe ratios and cumulative returns.
    """
    from factors import compute_raw_factors  # the validated, correct version

    correct = walk_forward_backtest(rebalance_dates, universe_calendar, price_index, fundamentals_index,
                                     weights, raw_factors_fn=compute_raw_factors, **backtest_kwargs)
    naive = walk_forward_backtest(rebalance_dates, universe_calendar, price_index, naive_fundamentals_index,
                                   weights, raw_factors_fn=compute_raw_factors_naive, **backtest_kwargs)

    correct_sharpe = annualized_sharpe(correct["net_return"]) if not correct.empty else float("nan")
    naive_sharpe = annualized_sharpe(naive["net_return"]) if not naive.empty else float("nan")
    correct_cum = float((1 + correct["net_return"]).prod() - 1) if not correct.empty else float("nan")
    naive_cum = float((1 + naive["net_return"]).prod() - 1) if not naive.empty else float("nan")

    return {
        "correct_result": correct, "naive_result": naive,
        "correct_sharpe": correct_sharpe, "naive_sharpe": naive_sharpe,
        "correct_cum_return": correct_cum, "naive_cum_return": naive_cum,
        "sharpe_inflation": naive_sharpe - correct_sharpe,
        "cum_return_inflation": naive_cum - correct_cum,
    }


# ══════════════════════════════════════════════════════════════════════════════
# CLI Sanity Check
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Validates:
      1. The naive accessor really DOES see data earlier than the correct
         one for a known real fact (Apple's FY2023 10-K, period end
         2023-09-30, filed 2023-11-03) -- confirms the bug is real and
         reproduced faithfully, not just theoretical.
      2. Running the identical strategy through both pipelines produces a
         measurable difference -- reports it honestly either way (the
         DIRECTION isn't asserted a priori, since look-ahead bias doesn't
         necessarily inflate every possible strategy's Sharpe by the same
         sign on every dataset, but a difference should exist whenever the
         naive pipeline actually saw different information than the
         correct one).
    Run from Project_3/src: python lookahead_bias_demo.py
    """
    from point_in_time_universe import fetch_and_cache_wikipedia_tables, get_universe
    from price_data import load_or_download_prices
    from factors import build_price_index
    from fundamentals_data import (load_cik_ticker_map, build_fundamentals_panel,
                                    build_fundamentals_index, as_of_value_fast)
    from walk_forward import generate_rebalance_dates

    print("Look-ahead bias demonstration sanity check\n" + "-" * 60)

    test_tickers = ["AAPL", "MSFT", "JPM", "XOM", "KO", "WMT", "PG", "JNJ",
                     "GOOGL", "V", "MA", "HD", "UNH", "PFE", "CSCO"]
    start, end = "2018-01-01", "2023-12-31"

    prices = load_or_download_prices(test_tickers, start="2016-01-01")
    price_index = build_price_index(prices)
    cik_map = load_cik_ticker_map()
    panel = build_fundamentals_panel(test_tickers, cik_map)
    fundamentals_index = build_fundamentals_index(panel)
    naive_fundamentals_index = build_naive_fundamentals_index(panel)

    # --- Check 1: confirm the naive accessor really does leak, on a known fact ---
    aapl_equity = panel[(panel.ticker == "AAPL") & (panel.tag == "StockholdersEquity")]
    fy23_10k = aapl_equity[(aapl_equity["end"] == "2023-09-30") & (aapl_equity["form"] == "10-K")]
    if not fy23_10k.empty:
        filed_date = fy23_10k.iloc[0]["filed"]
        check_date = filed_date - pd.Timedelta(days=1)  # day BEFORE the real filing
        correct_val = as_of_value_fast(fundamentals_index, "AAPL", "StockholdersEquity", check_date)
        naive_val = as_of_value_naive(naive_fundamentals_index, "AAPL", "StockholdersEquity", check_date)
        fy23_val = fy23_10k.iloc[0]["val"]
        assert correct_val != fy23_val, "Correct accessor must NOT see this period's value before it was filed"
        assert naive_val == fy23_val, "Naive accessor SHOULD (incorrectly) already see it, since period end has passed"
        print(f"On {check_date.date()} (the day BEFORE Apple's real FY2023 10-K filing):")
        print(f"  Correct (filing-date-aware) accessor sees: {correct_val:,.0f} (an EARLIER, still-current period)")
        print(f"  Naive (period-end-date) accessor sees:     {naive_val:,.0f} (the FY2023 value -- LEAKED "
              f"{(check_date - fy23_10k.iloc[0]['end']).days} days before it was actually public)")
        print("Confirmed: the naive accessor reproduces a real, quantifiable look-ahead leak.\n")

    # --- Check 2: run the identical strategy both ways ---
    rebalance_dates = generate_rebalance_dates(price_index, start, end, freq="M")
    constituents, changes = fetch_and_cache_wikipedia_tables()
    universe_calendar = {d: (get_universe(d, constituents, changes) & set(test_tickers)) for d in rebalance_dates}

    weights = {"value": 0.25, "quality": 0.25, "size": 0.25, "momentum": 0.25}
    comparison = compare_correct_vs_naive(rebalance_dates, universe_calendar, price_index,
                                          fundamentals_index, naive_fundamentals_index, weights,
                                          mode="long_only", n_quantiles=3)

    print(f"Correct (point-in-time) pipeline: Sharpe={comparison['correct_sharpe']:.3f}, "
          f"cumulative return={comparison['correct_cum_return']:.2%}")
    print(f"Naive (look-ahead-biased) pipeline: Sharpe={comparison['naive_sharpe']:.3f}, "
          f"cumulative return={comparison['naive_cum_return']:.2%}")
    print(f"\nSharpe inflation from look-ahead bias: {comparison['sharpe_inflation']:+.3f}")
    print(f"Cumulative return inflation from look-ahead bias: {comparison['cum_return_inflation']:+.2%}")
