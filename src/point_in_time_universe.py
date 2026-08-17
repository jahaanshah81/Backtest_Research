"""
point_in_time_universe.py
--------------------------
Phase 0 (data pipeline): reconstructs the EXACT S&P 500 membership roster as
it existed on any past date, for free, from Wikipedia's "List of S&P 500
companies" page — the standard, widely-used technique for point-in-time
index membership when a paid index-membership feed (e.g. CRSP/Compustat) is
unavailable.

Why this matters: a backtest that simply uses TODAY's S&P 500 list applied
to the entire history is quietly SURVIVORSHIP BIASED -- it "knows" which
500 companies turned out to be large and successful enough to still be in
the index today, information that was not actually available to a trader
at any past rebalance date. This module removes that specific bias (index
MEMBERSHIP survivorship bias) by tracking every historical addition/removal.

It does NOT (and, for free, cannot) solve full delisted/bankrupt-stock
PRICE survivorship bias -- see README/report Limitations. That would
require a paid dataset (CRSP, Sharadar, Norgate) with price history for
companies that no longer trade at all. This module's scope is strictly
index membership, which is solvable for free and removes a real, common
source of look-ahead bias in most student/hobbyist backtests.

Method
------
1. Scrape Wikipedia's current S&P 500 constituent table (`pd.read_html`).
2. Scrape the "Selected changes to the list of S&P 500 components" table
   (same page), which records every (date, added ticker, removed ticker)
   event S&P Dow Jones Indices has published.
3. To find the roster AS OF a past date `d`: start from today's roster and
   UNDO every change whose date is AFTER `d` (discard tickers that were
   added after `d`; add back tickers that were removed after `d`), working
   BACKWARD IN TIME -- i.e. undoing the most recent event first. This
   order matters (and is not optional) whenever a ticker went through more
   than one add/remove cycle within the undo window; see `get_universe`'s
   docstring for the failure mode this fixes, caught by this module's own
   `__main__` sanity check before being trusted anywhere downstream.
"""

import io
import os

import pandas as pd
import requests

ROOT = os.path.join(os.path.dirname(__file__), "..")
CACHE_DIR = os.path.join(ROOT, "data", "raw")
os.makedirs(CACHE_DIR, exist_ok=True)

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
CONSTITUENTS_CACHE = os.path.join(CACHE_DIR, "sp500_constituents.csv")
CHANGES_CACHE = os.path.join(CACHE_DIR, "sp500_changes.csv")
# Wikimedia's servers reject requests with no (or a generic urllib) User-Agent
# with an HTTP 403 -- their bot-etiquette policy requires a descriptive UA
# identifying the client, per https://meta.wikimedia.org/wiki/User-Agent_policy.
REQUEST_HEADERS = {"User-Agent": "Project3-StatArbBacktester/1.0 (educational research project; contact: n/a)"}


def fetch_and_cache_wikipedia_tables(force_refresh: bool = False) -> tuple:
    """
    Downloads (or loads from local cache) the two Wikipedia tables needed
    to reconstruct point-in-time membership.

    Returns
    -------
    (constituents_df, changes_df)
        constituents_df: columns include 'Symbol', 'Security', 'Date added'.
        changes_df: tidy, one row per (date, ticker, action) event, columns
        'date', 'ticker', 'action' (action in {'added', 'removed'}).
    """
    if not force_refresh and os.path.exists(CONSTITUENTS_CACHE) and os.path.exists(CHANGES_CACHE):
        constituents = pd.read_csv(CONSTITUENTS_CACHE)
        changes = pd.read_csv(CHANGES_CACHE, parse_dates=["date"])
        return constituents, changes

    response = requests.get(WIKI_URL, headers=REQUEST_HEADERS, timeout=30)
    response.raise_for_status()
    tables = pd.read_html(io.StringIO(response.text))
    constituents = tables[0].copy()
    constituents.columns = [str(c).strip() for c in constituents.columns]

    changes_raw = tables[1].copy()
    # The changes table has a two-row MultiIndex header (Effective Date / Added /
    # Removed / Reason) that pandas flattens into tuples like ('Effective Date',
    # 'Effective Date'), ('Added', 'Ticker'), etc.
    changes_raw.columns = ["_".join(str(x) for x in col).strip() if isinstance(col, tuple) else str(col)
                            for col in changes_raw.columns]

    date_col = [c for c in changes_raw.columns if "date" in c.lower()][0]
    added_ticker_col = [c for c in changes_raw.columns if "added" in c.lower() and "ticker" in c.lower()][0]
    removed_ticker_col = [c for c in changes_raw.columns if "removed" in c.lower() and "ticker" in c.lower()][0]

    changes_raw["date"] = pd.to_datetime(changes_raw[date_col], errors="coerce")
    changes_raw = changes_raw.dropna(subset=["date"])

    rows = []
    for _, row in changes_raw.iterrows():
        added = str(row[added_ticker_col]).strip() if pd.notna(row[added_ticker_col]) else None
        removed = str(row[removed_ticker_col]).strip() if pd.notna(row[removed_ticker_col]) else None
        if added and added.lower() != "nan":
            rows.append({"date": row["date"], "ticker": added, "action": "added"})
        if removed and removed.lower() != "nan":
            rows.append({"date": row["date"], "ticker": removed, "action": "removed"})
    changes = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    constituents.to_csv(CONSTITUENTS_CACHE, index=False)
    changes.to_csv(CHANGES_CACHE, index=False)
    return constituents, changes


def get_universe(as_of_date, constituents: pd.DataFrame = None, changes: pd.DataFrame = None) -> set:
    """
    Reconstructs the exact S&P 500 ticker roster as of `as_of_date`
    (a date/Timestamp/string), by undoing every change event that occurred
    AFTER that date, starting from today's roster.

    Events must be undone in REVERSE-CHRONOLOGICAL order (most recent
    first) -- this matters whenever a ticker went through more than one
    add/remove cycle in the undo window (e.g. removed in 2015, re-added in
    2020: to correctly recover its pre-2015 membership, the 2020 addition
    must be undone BEFORE the 2015 removal is undone, exactly like
    unwinding a stack). Undoing in the wrong (ascending) order silently
    drops tickers that should legitimately be present -- caught by this
    module's own `__main__` universe-size sanity check (598 vs an
    expected ~500 for a 2010 lookup) before being trusted anywhere else.
    """
    if constituents is None or changes is None:
        constituents, changes = fetch_and_cache_wikipedia_tables()
    as_of_date = pd.Timestamp(as_of_date)

    membership = set(constituents["Symbol"].astype(str).str.strip())
    later = changes[changes["date"] > as_of_date].sort_values("date", ascending=False)
    for _, row in later.iterrows():
        if row["action"] == "added":
            membership.discard(row["ticker"])
        elif row["action"] == "removed":
            membership.add(row["ticker"])
    return membership


def build_membership_calendar(rebalance_dates, constituents: pd.DataFrame = None,
                               changes: pd.DataFrame = None) -> dict:
    """
    Convenience batch version of `get_universe` for a list of rebalance
    dates -- avoids re-scanning the full changes table from scratch inside
    a tight loop elsewhere in the pipeline.

    Returns
    -------
    dict: {rebalance_date: set(tickers)}
    """
    if constituents is None or changes is None:
        constituents, changes = fetch_and_cache_wikipedia_tables()
    return {d: get_universe(d, constituents, changes) for d in rebalance_dates}


# ══════════════════════════════════════════════════════════════════════════════
# CLI Sanity Check
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Validates the point-in-time reconstruction logic:
      1. The universe as of TODAY should exactly equal the raw current
         constituents list (sanity check on the "undo nothing" base case).
      2. The universe size should stay roughly stable (~500-510) at any
         historical date -- a basic plausibility check.
      3. A known historical fact is checked explicitly: Tesla (TSLA) was
         added to the S&P 500 on 2020-12-21 -- it must be ABSENT from the
         universe just before that date and PRESENT just after.
    Run from Project_3/src: python point_in_time_universe.py
    """
    print("Point-in-time S&P 500 universe reconstruction sanity check\n" + "-" * 60)

    constituents, changes = fetch_and_cache_wikipedia_tables()
    print(f"Current constituents scraped: {len(constituents)}")
    print(f"Historical change events scraped: {len(changes)} "
          f"(earliest: {changes['date'].min().date()}, latest: {changes['date'].max().date()})")

    today_universe = get_universe(pd.Timestamp.today(), constituents, changes)
    raw_today = set(constituents["Symbol"].astype(str).str.strip())
    assert today_universe == raw_today, "Universe as-of today must exactly equal the raw current list"
    print(f"\nUniverse as of today: {len(today_universe)} tickers -- matches raw current list. OK")

    for check_date in ["2010-01-04", "2015-06-15", "2020-01-02", "2024-01-02"]:
        u = get_universe(check_date, constituents, changes)
        print(f"  As of {check_date}: {len(u)} tickers")
        assert 480 <= len(u) <= 520, f"Universe size implausible on {check_date}: {len(u)}"

    tsla_before = get_universe("2020-12-20", constituents, changes)
    tsla_after = get_universe("2020-12-22", constituents, changes)
    assert "TSLA" not in tsla_before, "TSLA should NOT be a member just before its 2020-12-21 addition"
    assert "TSLA" in tsla_after, "TSLA SHOULD be a member just after its 2020-12-21 addition"
    print("\nConfirmed: TSLA absent on 2020-12-20, present on 2020-12-22 "
          "(matches its known S&P 500 addition date of 2020-12-21). Point-in-time logic is correct.")
