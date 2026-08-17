"""
risk_free_rate.py
-------------------
Phase 0 (data pipeline): downloads the 3-month T-bill secondary market
rate (FRED series DTB3) via FRED's free, keyless CSV endpoint, used to
compute excess returns for Sharpe-ratio-based statistics throughout the
project (Sharpe ratios should be computed on EXCESS returns over the
risk-free rate, per the standard definition -- see Wikipedia's Sharpe
ratio page, verified during planning).
"""

import io
import os

import pandas as pd
import requests

ROOT = os.path.join(os.path.dirname(__file__), "..")
CACHE_DIR = os.path.join(ROOT, "data", "raw")
CACHE_FILE = os.path.join(CACHE_DIR, "risk_free_rate.csv")
os.makedirs(CACHE_DIR, exist_ok=True)

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"


def load_risk_free_rate(force_refresh: bool = False) -> pd.Series:
    """
    Returns a pd.Series indexed by date, of the ANNUALIZED risk-free rate
    (as a decimal, e.g. 0.037 for 3.7%), forward-filled over weekends/
    holidays so every calendar date used elsewhere in the pipeline has a
    value.
    """
    if not force_refresh and os.path.exists(CACHE_FILE):
        df = pd.read_csv(CACHE_FILE, parse_dates=["observation_date"])
    else:
        resp = requests.get(FRED_URL, timeout=30)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text), parse_dates=["observation_date"])
        df.to_csv(CACHE_FILE, index=False)

    series = df.set_index("observation_date")["DTB3"].astype(float) / 100.0
    full_range = pd.date_range(series.index.min(), series.index.max(), freq="D")
    return series.reindex(full_range).ffill()


def daily_risk_free_return(as_of_date, rf_series: pd.Series = None) -> float:
    """Converts the annualized rate as of `as_of_date` to a daily simple return (÷252)."""
    if rf_series is None:
        rf_series = load_risk_free_rate()
    as_of_date = pd.Timestamp(as_of_date)
    idx = rf_series.index.searchsorted(as_of_date)
    idx = min(idx, len(rf_series) - 1)
    return rf_series.iloc[idx] / 252.0


# ══════════════════════════════════════════════════════════════════════════════
# CLI Sanity Check
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """Run from Project_3/src: python risk_free_rate.py"""
    print("Risk-free rate sanity check\n" + "-" * 60)
    rf = load_risk_free_rate(force_refresh=True)
    print(f"Series length: {len(rf):,} days, {rf.index.min().date()} to {rf.index.max().date()}")
    print(f"Most recent annualized rate: {rf.iloc[-1]:.4f} ({rf.iloc[-1]*100:.2f}%)")
    # Note: T-bill rates have, on rare real occasions (e.g. brief spells in 2015 and
    # 2020), gone slightly NEGATIVE due to unusual safe-haven demand -- so the
    # plausibility check allows a small negative floor rather than requiring >= 0.
    assert (rf >= -0.01).all() and (rf < 0.25).all(), "Rate should be a small decimal, not a raw percentage"
    print("Confirmed: rate is a plausible small decimal (not accidentally left as a raw percentage).")
