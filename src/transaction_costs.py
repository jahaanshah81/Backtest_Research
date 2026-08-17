"""
transaction_costs.py
----------------------
Phase 2: a realistic, DATA-DRIVEN transaction cost model for the
walk-forward backtest -- not just an arbitrary flat guess. Combines:

  1. A fixed half-spread cost (bps) to cross the bid/ask -- a standard,
     conservative estimate for liquid large-cap US equities.
  2. A market-impact term following the SQUARE-ROOT LAW of market impact
     (impact scales with sqrt(participation rate) -- the same well-known
     empirical regularity used, and empirically validated on real data, in
     the companion Project_2 LOB microstructure project), where the
     participation rate is estimated from REAL trailing dollar volume
     (yfinance's volume x close, exactly the data already being
     downloaded for prices -- no extra data source needed).

This is deliberately a simpler, portfolio-level cost model than Project_2's
order-book-level impact estimation (appropriate for a daily-rebalance
equity strategy, not a microstructure project) -- but it is not an
arbitrary constant either: the impact term responds to how large a trade
is RELATIVE TO the name's own real trading activity, exactly like a real
trading desk's pre-trade cost estimate would.
"""

import numpy as np
import pandas as pd


def compute_avg_dollar_volume(price_index: dict, ticker: str, as_of_date, lookback_days: int = 21) -> float:
    """Trailing average daily dollar volume (close x volume) for `ticker` as of `as_of_date`."""
    df = price_index.get(ticker)
    if df is None:
        return None
    pos = df["date"].searchsorted(pd.Timestamp(as_of_date), side="right") - 1
    if pos < 0:
        return None
    start = max(0, pos - lookback_days + 1)
    window = df.iloc[start:pos + 1]
    if window.empty:
        return None
    dollar_vol = (window["close"] * window["volume"]).mean()
    return float(dollar_vol) if dollar_vol > 0 else None


def transaction_cost_bps(trade_notional: float, avg_dollar_volume: float,
                          spread_bps: float = 5.0, impact_coef: float = 15.0) -> float:
    """
    Round-trip-style cost estimate in bps for trading `trade_notional`
    dollars in a name with `avg_dollar_volume` average daily traded value.
    Falls back to just the spread cost if volume data isn't available
    (should be rare -- yfinance provides volume for every priced bar).
    """
    if avg_dollar_volume is None or avg_dollar_volume <= 0:
        return spread_bps
    participation = max(trade_notional / avg_dollar_volume, 0.0)
    impact_bps = impact_coef * np.sqrt(participation)
    return spread_bps + impact_bps


def compute_turnover(prev_weights: pd.Series, new_weights: pd.Series) -> float:
    """
    Total gross turnover between two portfolios, as a fraction of AUM: 1.0
    means "sold and rebought the entire portfolio," 0.0 means "no change."
    """
    all_tickers = set(prev_weights.index) | set(new_weights.index)
    return float(sum(abs(new_weights.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in all_tickers))


def estimate_rebalance_cost_bps(prev_weights: pd.Series, new_weights: pd.Series, price_index: dict,
                                 as_of_date, aum: float = 50_000_000.0,
                                 spread_bps: float = 5.0, impact_coef: float = 15.0) -> float:
    """
    Estimates the TOTAL transaction cost (in bps of AUM) of moving from
    `prev_weights` to `new_weights`, assuming a hypothetical fund size
    `aum` (only used to convert a WEIGHT change into a realistic DOLLAR
    trade size for the market-impact term -- the backtest itself is
    weight/return-based, not dollar-position-based).
    """
    all_tickers = set(prev_weights.index) | set(new_weights.index)
    total_cost_dollars = 0.0
    for ticker in all_tickers:
        weight_change = abs(new_weights.get(ticker, 0.0) - prev_weights.get(ticker, 0.0))
        if weight_change <= 1e-12:
            continue
        trade_notional = weight_change * aum
        avg_dollar_volume = compute_avg_dollar_volume(price_index, ticker, as_of_date)
        cost_bps = transaction_cost_bps(trade_notional, avg_dollar_volume, spread_bps, impact_coef)
        total_cost_dollars += trade_notional * (cost_bps / 10_000.0)
    return (total_cost_dollars / aum) * 10_000.0  # back to bps of AUM


# ══════════════════════════════════════════════════════════════════════════════
# CLI Sanity Check
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Validates:
      1. Zero turnover (identical portfolios) costs exactly zero.
      2. Cost is monotonically increasing in trade size relative to volume
         (the square-root law's core qualitative prediction).
      3. A full portfolio replacement (turnover=1.0) with real trailing
         volume data produces a plausible, small cost (a few to a few
         dozen bps for large-cap, liquid names) -- not a wild number.
    Run from Project_3/src: python transaction_costs.py
    """
    from price_data import load_or_download_prices
    from factors import build_price_index

    print("Transaction cost model sanity check\n" + "-" * 60)

    prices = load_or_download_prices(["AAPL", "MSFT"], start="2023-01-01")
    price_index = build_price_index(prices)
    as_of = "2023-06-30"

    zero_cost = estimate_rebalance_cost_bps(pd.Series({"AAPL": 0.5}), pd.Series({"AAPL": 0.5}),
                                             price_index, as_of)
    assert zero_cost == 0.0, "Identical portfolios should cost exactly zero to 'rebalance'"
    print(f"Zero-turnover cost: {zero_cost:.4f} bps -- confirmed exactly zero.")

    small = estimate_rebalance_cost_bps(pd.Series(dtype=float), pd.Series({"AAPL": 0.05}),
                                         price_index, as_of, aum=50_000_000)
    large = estimate_rebalance_cost_bps(pd.Series(dtype=float), pd.Series({"AAPL": 0.05}),
                                         price_index, as_of, aum=50_000_000_000)
    assert large > small, "A much larger AUM (bigger $ trade for the same weight change) must cost more bps"
    print(f"Cost for a modest fund (AUM=$50M): {small:.3f} bps")
    print(f"Cost for the SAME weight change at a much larger fund (AUM=$50B): {large:.3f} bps")
    print("Confirmed: cost increases with trade size relative to real trailing volume (square-root law).")

    full_replacement = estimate_rebalance_cost_bps(pd.Series({"MSFT": 1.0}), pd.Series({"AAPL": 1.0}),
                                                     price_index, as_of, aum=50_000_000)
    assert 0 < full_replacement < 100, f"A full-portfolio turnover in AAPL/MSFT should cost a plausible few-to-few-dozen bps, got {full_replacement}"
    print(f"\nFull portfolio replacement (turnover=1.0) cost at $50M AUM: {full_replacement:.3f} bps "
          "-- plausible for liquid large-caps.")
