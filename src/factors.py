"""
factors.py
----------
Phase 1: point-in-time multi-factor construction. For any rebalance date
`d`, computes four standard, well-known equity factors for every ticker in
the point-in-time universe, using ONLY information that would genuinely
have been available by `d` -- prices up to and including `d`, and
fundamentals whose real SEC filing date is <= `d` (via
`fundamentals_data.as_of_value_fast`).

Factors (sign convention: higher z-score = more attractive to the
strategy, consistent with a standard "long the top composite-score
quintile" construction in portfolio_construction.py):
  - Value:    earnings yield = EPS / price               (higher = cheaper)
  - Quality:  ROE = NetIncomeLoss / StockholdersEquity     (higher = more profitable)
  - Size:     NEGATIVE log(market cap)                      (smaller = the classic
              size-premium direction; academic evidence -- Fama-French -- links
              smaller size with higher expected returns, on average and over
              long horizons)
  - Momentum: 12-1 month price return (252 trading days back to 21 trading
              days back, i.e. skipping the most recent month -- the
              standard convention; the very recent month is excluded
              because short-term reversal effects run in the opposite
              direction of medium-term momentum)

Each ticker's raw factor values are converted into CROSS-SECTIONAL z-scores
(computed only from tickers with a valid value on that same date -- this
is itself point-in-time-safe, since it never uses information from a
different date). A composite score is then a weighted blend of the four
z-scores; the weight vector is one of the parameters swept by
`strategy_grid.py` to generate the many trials DSR/PBO correct for.
"""

import numpy as np
import pandas as pd

from fundamentals_data import as_of_value_fast

MOMENTUM_LOOKBACK_DAYS = 252
MOMENTUM_SKIP_DAYS = 21


def build_price_index(prices_df: pd.DataFrame) -> dict:
    """Pre-groups price data into {ticker: DataFrame sorted by date} for fast lookups."""
    index = {}
    for ticker, grp in prices_df.groupby("ticker"):
        index[ticker] = grp.sort_values("date").reset_index(drop=True)
    return index


def get_price_asof(price_index: dict, ticker: str, as_of_date) -> float:
    """Most recent close on or before `as_of_date` (None if no data yet)."""
    df = price_index.get(ticker)
    if df is None or df.empty:
        return None
    pos = df["date"].searchsorted(pd.Timestamp(as_of_date), side="right") - 1
    if pos < 0:
        return None
    return float(df.iloc[pos]["close"])


def compute_momentum_asof(price_index: dict, ticker: str, as_of_date,
                           lookback_days: int = MOMENTUM_LOOKBACK_DAYS,
                           skip_days: int = MOMENTUM_SKIP_DAYS) -> float:
    """12-1 month momentum: return from (as_of - lookback_days) to (as_of - skip_days), in trading-day units."""
    df = price_index.get(ticker)
    if df is None:
        return None
    pos = df["date"].searchsorted(pd.Timestamp(as_of_date), side="right") - 1
    if pos < lookback_days:
        return None
    p_recent = df.iloc[pos - skip_days]["close"]
    p_old = df.iloc[pos - lookback_days]["close"]
    if p_old <= 0:
        return None
    return p_recent / p_old - 1.0


def compute_raw_factors(as_of_date, universe: set, price_index: dict, fundamentals_index: dict,
                         fundamentals_lag_days: int = 0, momentum_lookback_days: int = MOMENTUM_LOOKBACK_DAYS,
                         momentum_skip_days: int = MOMENTUM_SKIP_DAYS) -> pd.DataFrame:
    """
    Computes RAW (not yet z-scored) factor values for every ticker in
    `universe` as of `as_of_date`. Tickers with no price yet, or a
    non-positive price, are skipped (not yet tradeable). Missing
    fundamentals for a given ticker simply leave that factor as NaN for
    that ticker (handled by zscore_cross_section/composite_score below)
    rather than excluding the ticker from all other factors.

    `momentum_lookback_days`/`momentum_skip_days` are exposed as
    parameters (rather than only the module-level defaults) specifically
    so `strategy_grid.py` can sweep the momentum window as one of its
    trial variants.

    Returns
    -------
    pd.DataFrame indexed by ticker: price, market_cap, value, quality,
    size, momentum.
    """
    rows = []
    for ticker in universe:
        price = get_price_asof(price_index, ticker, as_of_date)
        if price is None or price <= 0:
            continue

        shares = as_of_value_fast(fundamentals_index, ticker, "EntityCommonStockSharesOutstanding",
                                   as_of_date, fundamentals_lag_days)
        eps = as_of_value_fast(fundamentals_index, ticker, "EarningsPerShareBasic",
                                as_of_date, fundamentals_lag_days)
        ni = as_of_value_fast(fundamentals_index, ticker, "NetIncomeLoss",
                               as_of_date, fundamentals_lag_days)
        se = as_of_value_fast(fundamentals_index, ticker, "StockholdersEquity",
                               as_of_date, fundamentals_lag_days)
        momentum = compute_momentum_asof(price_index, ticker, as_of_date,
                                          momentum_lookback_days, momentum_skip_days)

        market_cap = (shares * price) if shares and shares > 0 else None
        value = (eps / price) if eps is not None else None
        quality = (ni / se) if (ni is not None and se is not None and se > 0) else None
        size = (-np.log(market_cap)) if market_cap and market_cap > 0 else None

        rows.append({"ticker": ticker, "price": price, "market_cap": market_cap,
                      "value": value, "quality": quality, "size": size, "momentum": momentum})

    if not rows:
        return pd.DataFrame(columns=["price", "market_cap", "value", "quality", "size", "momentum"])
    return pd.DataFrame(rows).set_index("ticker")


def zscore_cross_section(df: pd.DataFrame, cols: list, min_valid: int = 5) -> pd.DataFrame:
    """
    Converts each column in `cols` to a cross-sectional z-score computed
    ONLY across tickers with a valid (non-NaN) value on this SAME date --
    inherently point-in-time-safe (never touches another date's data). If
    fewer than `min_valid` tickers have a value, the whole column is set
    to NaN for this date (too small a cross-section for a meaningful
    z-score).
    """
    z = df.copy()
    for c in cols:
        valid = df[c].dropna()
        if len(valid) < min_valid:
            z[c] = np.nan
            continue
        mu, sigma = valid.mean(), valid.std(ddof=0)
        z[c] = (df[c] - mu) / sigma if sigma > 1e-12 else 0.0
    return z


def composite_score(zscored: pd.DataFrame, weights: dict) -> pd.Series:
    """
    Weighted blend of z-scored factors. A ticker missing a given factor
    contributes 0 (neutral) for that factor rather than being dropped
    entirely -- keeps the tradeable universe from shrinking every time a
    single factor is temporarily unavailable for one name.
    """
    cols = list(weights.keys())
    w = np.array([weights[c] for c in cols])
    vals = zscored[cols].fillna(0.0).to_numpy()
    return pd.Series(vals @ w, index=zscored.index, name="composite")


# ══════════════════════════════════════════════════════════════════════════════
# CLI Sanity Check
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Validates:
      1. `as_of_value_fast` (used throughout this module for speed) agrees
         with the already-validated reference `as_of_value` on a spot
         check -- protects against the fast/indexed rewrite silently
         diverging from the point-in-time-correct reference logic.
      2. Raw factor values are in plausible ranges (earnings yield roughly
         -1 to 1, ROE roughly -3 to 3 for healthy-to-distressed firms).
      3. Cross-sectional z-scores have ~zero mean and ~unit std.
      4. The composite score actually re-ranks tickers sensibly: the
         ticker with the single highest raw momentum should not have the
         LOWEST composite score under a momentum-only weighting (a basic
         monotonicity sanity check, not a full correctness proof).
    Run from Project_3/src: python factors.py
    """
    from point_in_time_universe import fetch_and_cache_wikipedia_tables, get_universe
    from price_data import load_or_download_prices
    from fundamentals_data import (load_cik_ticker_map, build_fundamentals_panel,
                                    build_fundamentals_index, as_of_value)

    print("Factor construction sanity check\n" + "-" * 60)

    test_tickers = ["AAPL", "MSFT", "JPM", "XOM", "KO", "WMT", "PG", "JNJ"]
    as_of = "2023-06-30"

    prices = load_or_download_prices(test_tickers, start="2020-01-01")
    price_index = build_price_index(prices)

    cik_map = load_cik_ticker_map()
    panel = build_fundamentals_panel(test_tickers, cik_map)
    fundamentals_index = build_fundamentals_index(panel)

    # --- Check 1: fast index agrees with the validated reference accessor ---
    for ticker in test_tickers[:3]:
        for tag in ["StockholdersEquity", "NetIncomeLoss"]:
            fast = as_of_value_fast(fundamentals_index, ticker, tag, as_of)
            slow = as_of_value(panel, ticker, tag, as_of)
            assert fast == slow, f"Fast/slow accessor mismatch for {ticker}/{tag}: {fast} vs {slow}"
    print("Confirmed: as_of_value_fast agrees with the validated reference as_of_value accessor.")

    # --- Check 2 & raw factors ---
    raw = compute_raw_factors(as_of, set(test_tickers), price_index, fundamentals_index)
    print(f"\nRaw factors as of {as_of}:\n{raw.to_string()}")
    valid_value = raw["value"].dropna()
    valid_quality = raw["quality"].dropna()
    assert valid_value.between(-1, 1).all(), "Earnings yield should be a small, plausible ratio"
    assert valid_quality.between(-5, 5).all(), "ROE should be within a plausible range for these mature large-caps"
    print("Confirmed: raw Value/Quality factor values are in plausible ranges.")

    # --- Check 3: z-scores ---
    zscored = zscore_cross_section(raw, ["value", "quality", "size", "momentum"])
    for c in ["value", "quality", "size", "momentum"]:
        valid = zscored[c].dropna()
        if len(valid) >= 5:
            assert abs(valid.mean()) < 1e-6, f"{c} z-score mean should be ~0"
            assert abs(valid.std(ddof=0) - 1.0) < 1e-6, f"{c} z-score std should be ~1"
    print("Confirmed: cross-sectional z-scores have ~zero mean and ~unit std.")

    # --- Check 4: composite score monotonicity spot check ---
    momentum_only = composite_score(zscored, {"momentum": 1.0})
    top_momentum_ticker = raw["momentum"].idxmax()
    assert momentum_only.idxmax() == top_momentum_ticker, \
        "Under a momentum-only weighting, the highest-raw-momentum ticker must have the highest composite score"
    print(f"Confirmed: momentum-only composite score correctly ranks '{top_momentum_ticker}' "
          f"(highest raw momentum) as the top composite score.")
