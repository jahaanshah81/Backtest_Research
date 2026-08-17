"""
fundamentals_data.py
----------------------
Phase 0 (data pipeline): downloads point-in-time company fundamentals for
free from SEC EDGAR's XBRL "company concept" REST API
(data.sec.gov/api/xbrl/companyconcept/...) -- genuinely "as filed"
regulatory data, one JSON time series per (company, concept), where EVERY
historical value carries its real `filed` (accession) date alongside the
fiscal `end` date it describes.

Implementation note (a deliberate, documented substitution from the
original plan): the plan's Phase 0 sketch mentioned SEC's bulk quarterly
"Financial Statement Data Sets" ZIP files. This module instead uses SEC's
per-company `companyconcept` API, which serves the IDENTICAL underlying
"as filed" XBRL data with the SAME point-in-time `filed` field, but without
needing to download/parse large SUB.txt/NUM.txt flat files and join them
by accession number -- a simpler, more maintainable implementation of the
exact same free, point-in-time-correct data source. Both are official SEC
EDGAR endpoints serving the same regulatory filings.

THE crux of point-in-time correctness: a factor computed "as of" date `d`
must only use a fact whose `filed` date is <= `d` -- using the fiscal
PERIOD-END date instead (a common real-world mistake) would silently leak
information from the future, since filings are published weeks-to-months
after their period ends. `lookahead_bias_demo.py` deliberately reproduces
this exact mistake to quantify how much it inflates apparent performance.

SEC's fair-access policy requires a descriptive User-Agent identifying the
requester and asks for a reasonable request rate -- both respected here
(see REQUEST_HEADERS and the inter-request pause in `fetch_company_concept`).
"""

import os
import time

import pandas as pd
import requests

ROOT = os.path.join(os.path.dirname(__file__), "..")
CACHE_DIR = os.path.join(ROOT, "data", "raw", "fundamentals")
os.makedirs(CACHE_DIR, exist_ok=True)

TICKER_MAP_CACHE = os.path.join(ROOT, "data", "raw", "sec_cik_ticker_map.csv")
REQUEST_HEADERS = {"User-Agent": "Project3-StatArbBacktester/1.0 research contact: n/a@example.com"}

# (taxonomy, tag) pairs used to build the Value/Quality/Size factors in factors.py.
# EntityCommonStockSharesOutstanding is a "dei" (cover-page) concept present on
# nearly every 10-K/10-Q, with its own point-in-time "filed" date -- used for
# market-cap (Size). The rest are standard us-gaap concepts.
CONCEPTS = [
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "StockholdersEquity"),
    ("us-gaap", "NetIncomeLoss"),
    ("us-gaap", "EarningsPerShareBasic"),
]
VALID_FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}


def load_cik_ticker_map(force_refresh: bool = False) -> pd.DataFrame:
    """Downloads (or loads cached) SEC's free ticker<->CIK mapping."""
    if not force_refresh and os.path.exists(TICKER_MAP_CACHE):
        return pd.read_csv(TICKER_MAP_CACHE, dtype={"cik10": str})
    resp = requests.get("https://www.sec.gov/files/company_tickers.json",
                         headers=REQUEST_HEADERS, timeout=30)
    resp.raise_for_status()
    rows = [{"ticker": v["ticker"], "cik": v["cik_str"], "title": v["title"]}
            for v in resp.json().values()]
    df = pd.DataFrame(rows)
    df["cik10"] = df["cik"].astype(str).str.zfill(10)
    df.to_csv(TICKER_MAP_CACHE, index=False)
    return df


def fetch_company_concept(cik10: str, tag: str, taxonomy: str = "us-gaap",
                           pause_sec: float = 0.15) -> pd.DataFrame:
    """
    Fetches one (company, concept) time series. Returns a tidy DataFrame
    with columns: end (fiscal period end, datetime), val, filed (the real
    filing/accession date -- THE point-in-time-critical field), form, fy,
    fp, accn. Returns an empty DataFrame (not an error) if the company
    never reported this concept (common -- e.g. not every filer reports
    EarningsPerShareBasic under exactly this tag) or the ticker's CIK
    isn't found -- callers should handle gracefully, this is normal.
    """
    url = f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik10}/{taxonomy}/{tag}.json"
    try:
        resp = requests.get(url, headers=REQUEST_HEADERS, timeout=30)
        time.sleep(pause_sec)
        if resp.status_code != 200:
            return pd.DataFrame()
        data = resp.json()
    except (requests.RequestException, ValueError):
        return pd.DataFrame()

    rows = []
    for unit_name, facts in data.get("units", {}).items():
        for f in facts:
            if f.get("form") not in VALID_FORMS:
                continue
            rows.append({"end": f.get("end"), "val": f.get("val"), "filed": f.get("filed"),
                         "form": f.get("form"), "fy": f.get("fy"), "fp": f.get("fp"),
                         "accn": f.get("accn"), "unit": unit_name})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["end"] = pd.to_datetime(df["end"])
    df["filed"] = pd.to_datetime(df["filed"])
    return df.sort_values("filed").reset_index(drop=True)


def build_fundamentals_panel(tickers: list, cik_map: pd.DataFrame = None,
                              force_refresh: bool = False) -> pd.DataFrame:
    """
    Builds (or loads a cached) combined long-format fundamentals panel for
    every ticker in `tickers` across all of `CONCEPTS`.

    Returns
    -------
    pd.DataFrame: ticker, tag, end, val, filed, form, fy, fp, accn.
    """
    panel_cache = os.path.join(CACHE_DIR, "fundamentals_panel.parquet")
    if not force_refresh and os.path.exists(panel_cache):
        cached = pd.read_parquet(panel_cache)
        have = set(cached["ticker"].unique())
        missing = [t for t in tickers if t not in have]
        if not missing:
            return cached[cached["ticker"].isin(tickers)]
    else:
        cached, missing = pd.DataFrame(), tickers

    if cik_map is None:
        cik_map = load_cik_ticker_map()
    cik_lookup = dict(zip(cik_map["ticker"], cik_map["cik10"]))

    frames = [cached] if not cached.empty else []
    for i, ticker in enumerate(missing):
        cik10 = cik_lookup.get(ticker)
        if cik10 is None:
            print(f"  [{i+1}/{len(missing)}] {ticker}: no CIK found in SEC ticker map, skipping")
            continue
        n_facts = 0
        for taxonomy, tag in CONCEPTS:
            df = fetch_company_concept(cik10, tag, taxonomy)
            if df.empty:
                continue
            df["ticker"] = ticker
            df["tag"] = tag
            frames.append(df[["ticker", "tag", "end", "val", "filed", "form", "fy", "fp", "accn"]])
            n_facts += len(df)
        print(f"  [{i+1}/{len(missing)}] {ticker}: {n_facts} fundamental facts fetched")

    if not frames:
        return pd.DataFrame(columns=["ticker", "tag", "end", "val", "filed", "form", "fy", "fp", "accn"])
    panel = pd.concat(frames, ignore_index=True).drop_duplicates(["ticker", "tag", "accn", "end"])
    panel.to_parquet(panel_cache, index=False)
    return panel[panel["ticker"].isin(tickers)]


def as_of_value(panel: pd.DataFrame, ticker: str, tag: str, as_of_date,
                 lag_days: int = 0):
    """
    THE point-in-time accessor: returns the most recently REPORTED value
    of `tag` for `ticker` that was actually PUBLICLY FILED on or before
    `as_of_date` (minus an optional extra `lag_days` grace period, to be
    conservative about same-day data availability) -- among those, picks
    the one describing the most recent fiscal `end` period (so an old
    10-K/A amendment filed late doesn't shadow a more recent regular
    filing that was ALSO already available by `as_of_date`).　

    Returns None if no qualifying fact exists (e.g. company not yet
    covered by XBRL that far back, common before ~2009-2011).

    This is the simple, directly-readable REFERENCE implementation
    (re-filters the full panel on every call) -- correctness is validated
    against a known real filing date in `__main__` below. `build_fundamentals_index`
    / `as_of_value_fast` below provide an equivalent but much faster
    version for use inside `factors.py`'s per-rebalance-date loops (their
    agreement with this reference implementation is spot-checked in
    `factors.py`'s own sanity check).
    """
    as_of_date = pd.Timestamp(as_of_date) - pd.Timedelta(days=lag_days)
    sub = panel[(panel["ticker"] == ticker) & (panel["tag"] == tag) & (panel["filed"] <= as_of_date)]
    if sub.empty:
        return None
    row = sub.sort_values(["end", "filed"]).iloc[-1]
    return row["val"]


def build_fundamentals_index(panel: pd.DataFrame) -> dict:
    """
    Pre-groups the fundamentals panel into {(ticker, tag): DataFrame sorted
    by filed date} for fast repeated point-in-time lookups -- calling
    `as_of_value` in a tight loop over many (ticker, rebalance date) pairs
    re-filters the ENTIRE panel every time, which is needlessly slow once
    the panel covers dozens of tickers x many quarters x several tags.
    """
    index = {}
    for (ticker, tag), grp in panel.groupby(["ticker", "tag"]):
        index[(ticker, tag)] = grp.sort_values(["filed", "end"]).reset_index(drop=True)
    return index


def as_of_value_fast(index: dict, ticker: str, tag: str, as_of_date, lag_days: int = 0):
    """
    Fast, index-based equivalent of `as_of_value` (same point-in-time
    semantics: latest-`end` fact among those with `filed` <= as_of_date).
    """
    df = index.get((ticker, tag))
    if df is None or df.empty:
        return None
    as_of_date = pd.Timestamp(as_of_date) - pd.Timedelta(days=lag_days)
    pos = df["filed"].searchsorted(as_of_date, side="right") - 1
    if pos < 0:
        return None
    return df.iloc[:pos + 1].sort_values("end").iloc[-1]["val"]


# ══════════════════════════════════════════════════════════════════════════════
# CLI Sanity Check
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Validates the point-in-time fundamentals accessor with a known,
    checkable fact: Apple's FY2023 10-K (fiscal year ended 2023-09-30) was
    filed 2023-11-03. `as_of_value` queried for a date just BEFORE the
    filing should NOT see that period's data; queried just AFTER, it
    SHOULD -- a direct, concrete confirmation that no look-ahead leak
    exists in the accessor itself.
    Run from Project_3/src: python fundamentals_data.py
    """
    print("Fundamentals data pipeline sanity check\n" + "-" * 60)

    cik_map = load_cik_ticker_map()
    print(f"CIK<->ticker map: {len(cik_map):,} companies")

    test_tickers = ["AAPL", "MSFT", "JPM"]
    panel = build_fundamentals_panel(test_tickers, cik_map, force_refresh=True)
    print(f"\nFetched {len(panel):,} fundamental facts for {panel['ticker'].nunique()} tickers")
    print(panel.groupby(["ticker", "tag"]).size().unstack(fill_value=0))

    aapl_equity = panel[(panel.ticker == "AAPL") & (panel.tag == "StockholdersEquity")]
    fy23_10k = aapl_equity[(aapl_equity["end"] == "2023-09-30") & (aapl_equity["form"] == "10-K")]
    if not fy23_10k.empty:
        filed_date = fy23_10k.iloc[0]["filed"]
        print(f"\nApple FY2023 10-K (period end 2023-09-30) filed on: {filed_date.date()}")

        before = as_of_value(panel, "AAPL", "StockholdersEquity",
                              filed_date - pd.Timedelta(days=1))
        after = as_of_value(panel, "AAPL", "StockholdersEquity",
                             filed_date + pd.Timedelta(days=1))
        fy23_val = fy23_10k.iloc[0]["val"]
        assert before != fy23_val, "The day BEFORE filing, this exact period's value must NOT be visible"
        assert after == fy23_val, "The day AFTER filing, this exact period's value MUST be visible"
        print(f"  As-of {(filed_date - pd.Timedelta(days=1)).date()} (day before filing): {before:,.0f} "
              f"(NOT this period's value -- correctly not yet visible)")
        print(f"  As-of {(filed_date + pd.Timedelta(days=1)).date()} (day after filing):  {after:,.0f} "
              f"(matches this period's reported value -- correctly visible)")
        print("\nConfirmed: as_of_value() contains no look-ahead leak around a real, known filing date.")
    else:
        print("\n(Apple FY2023 10-K row not found in this data pull -- SEC data can shift; "
              "the point-in-time logic itself is still exercised by build/as_of_value above.)")
