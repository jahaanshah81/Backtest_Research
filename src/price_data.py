"""
price_data.py
--------------
Phase 0 (data pipeline): downloads and caches daily OHLCV price history for
a basket of tickers via yfinance (confirmed working on this network -- see
Project_1's live SPY options-chain module), used for both price-based
factors (momentum) and computing strategy returns.

Scope note (see README/report Limitations): yfinance serves price history
for tickers that are CURRENTLY queryable -- this reliably covers every
CURRENTLY-listed S&P 500 member, but does NOT reliably cover companies that
were removed from the index because they were acquired, went bankrupt, or
otherwise stopped trading entirely. That is the one part of survivorship
bias this project does not eliminate for free (a paid CRSP/Sharadar-style
dataset would be required) -- see point_in_time_universe.py's docstring
for the membership-level bias this project DOES eliminate for free.

A second, minor and much-less-consequential caveat: yfinance (with
auto_adjust=True) returns split/dividend-ADJUSTED prices, where the
adjustment factor for a past split is applied retroactively across the
whole price history. This is standard practice (adjustment factors are a
mechanical, proportional rescaling for a corporate action that was public
knowledge at the time, not a restatement of previously-unknown information)
and is NOT the same kind of look-ahead bias as, e.g., using a fiscal
period's LATER-restated earnings -- but it is still worth naming explicitly
for completeness.
"""

import os
import time

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = os.path.join(os.path.dirname(__file__), "..")
CACHE_DIR = os.path.join(ROOT, "data", "raw")
PRICES_CACHE = os.path.join(CACHE_DIR, "prices.parquet")
os.makedirs(CACHE_DIR, exist_ok=True)


def download_prices(tickers: list, start: str, end: str = None, chunk_size: int = 25,
                     max_retries: int = 3, pause_sec: float = 1.5) -> pd.DataFrame:
    """
    Downloads daily OHLCV (split/dividend-adjusted) for `tickers` between
    `start` and `end` (default: today), in small chunks with retries --
    yfinance's batch endpoint is prone to transient failures/rate-limiting
    on large ticker lists, so downloading ~25 at a time with a short pause
    and per-chunk retry is far more reliable than one giant request.

    Returns
    -------
    pd.DataFrame, long format: columns ['date', 'ticker', 'open', 'high',
    'low', 'close', 'volume'].
    """
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    frames = []
    chunks = [tickers[i:i + chunk_size] for i in range(0, len(tickers), chunk_size)]

    for i, chunk in enumerate(chunks):
        for attempt in range(max_retries):
            try:
                raw = yf.download(chunk, start=start, end=end, auto_adjust=True,
                                   group_by="ticker", progress=False, threads=True)
                break
            except Exception as exc:
                if attempt == max_retries - 1:
                    print(f"  chunk {i+1}/{len(chunks)} failed after {max_retries} attempts: {exc}")
                    raw = None
                else:
                    time.sleep(pause_sec * (attempt + 1))
        if raw is None or raw.empty:
            continue

        if len(chunk) == 1:
            raw.columns = pd.MultiIndex.from_product([chunk, raw.columns])
        for ticker in chunk:
            if ticker not in raw.columns.get_level_values(0):
                continue
            sub = raw[ticker].dropna(how="all").reset_index()
            sub = sub.rename(columns={"Date": "date", "Open": "open", "High": "high",
                                       "Low": "low", "Close": "close", "Volume": "volume"})
            sub["ticker"] = ticker
            frames.append(sub[["date", "ticker", "open", "high", "low", "close", "volume"]])
        print(f"  chunk {i+1}/{len(chunks)}: {len(chunk)} tickers requested, "
              f"{sum(1 for t in chunk if t in raw.columns.get_level_values(0))} returned data")
        time.sleep(pause_sec)

    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "open", "high", "low", "close", "volume"])
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_or_download_prices(tickers: list, start: str, end: str = None,
                             force_refresh: bool = False) -> pd.DataFrame:
    """
    Loads cached price data if present and covers the requested tickers;
    otherwise downloads (merging with anything already cached, so re-runs
    with a growing ticker list don't re-download everything from scratch).
    """
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    if not force_refresh and os.path.exists(PRICES_CACHE):
        cached = pd.read_parquet(PRICES_CACHE)
        have = set(cached["ticker"].unique())
        missing = [t for t in tickers if t not in have]
        if not missing:
            return cached[cached["ticker"].isin(tickers)]
        print(f"Cache hit for {len(have & set(tickers))} tickers; downloading {len(missing)} missing...")
        fresh = download_prices(missing, start, end)
        combined = pd.concat([cached, fresh], ignore_index=True).drop_duplicates(["ticker", "date"])
        combined.to_parquet(PRICES_CACHE, index=False)
        return combined[combined["ticker"].isin(tickers)]

    print(f"No cache found -- downloading {len(tickers)} tickers from {start} to {end}...")
    prices = download_prices(tickers, start, end)
    prices.to_parquet(PRICES_CACHE, index=False)
    return prices


# ══════════════════════════════════════════════════════════════════════════════
# CLI Sanity Check
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Downloads a small, well-known basket to confirm the pipeline works,
    then checks the data is plausible (no negative prices, reasonable
    date coverage, no duplicate ticker/date rows).
    Run from Project_3/src: python price_data.py
    """
    print("Price data pipeline sanity check\n" + "-" * 60)
    test_tickers = ["AAPL", "MSFT", "JPM", "XOM", "KO"]
    prices = load_or_download_prices(test_tickers, start="2015-01-01", force_refresh=True)

    print(f"\nDownloaded {len(prices):,} rows for {prices['ticker'].nunique()} tickers")
    print(f"Date range: {prices['date'].min().date()} to {prices['date'].max().date()}")
    assert prices["ticker"].nunique() == len(test_tickers), "Should have data for every requested ticker"
    assert (prices["close"] > 0).all(), "All close prices should be positive"
    assert not prices.duplicated(["ticker", "date"]).any(), "No duplicate ticker/date rows"
    print("\nConfirmed: positive prices, full ticker coverage, no duplicate rows.")

    print(f"\nPer-ticker row counts:\n{prices.groupby('ticker').size()}")
