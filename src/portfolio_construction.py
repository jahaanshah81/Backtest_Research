"""
portfolio_construction.py
---------------------------
Phase 2: turns a composite factor score (from factors.py) into actual
portfolio weights. Two standard constructions:

  - "long_only":  equal-weight the top quintile (by composite score) --
                  a realistic, simple construction for a long-only fund.
  - "long_short": equal-weight the top quintile LONG and the bottom
                  quintile SHORT (dollar-neutral: +50% gross long,
                  -50% gross short) -- the classic academic "factor
                  portfolio" construction, isolates the factor's return
                  from the overall market's return.
"""

import pandas as pd


def form_portfolio(composite: pd.Series, mode: str = "long_only", n_quantiles: int = 5) -> pd.Series:
    """
    Parameters
    ----------
    composite : pd.Series indexed by ticker (may contain NaN for tickers
        with too little data to score -- these are dropped, not traded).
    mode : "long_only" or "long_short".
    n_quantiles : number of quantile buckets (5 = quintiles, the standard
        academic convention).

    Returns
    -------
    pd.Series of portfolio weights indexed by ticker. long_only weights
    sum to 1.0; long_short weights sum to 0.0 with 1.0 gross exposure.
    """
    valid = composite.dropna()
    n = len(valid)
    if n == 0:
        return pd.Series(dtype=float)

    quantile_size = max(1, n // n_quantiles)

    if mode == "long_only":
        top = valid.nlargest(quantile_size)
        return pd.Series(1.0 / len(top), index=top.index)

    if mode == "long_short":
        top = valid.nlargest(quantile_size)
        bottom = valid.nsmallest(quantile_size)
        overlap = set(top.index) & set(bottom.index)
        if overlap:  # only possible when n is very small
            bottom = bottom.drop(index=list(overlap))
        parts = []
        if len(top):
            parts.append(pd.Series(0.5 / len(top), index=top.index))
        if len(bottom):
            parts.append(pd.Series(-0.5 / len(bottom), index=bottom.index))
        return pd.concat(parts) if parts else pd.Series(dtype=float)

    raise ValueError(f"Unknown portfolio mode: {mode!r} (expected 'long_only' or 'long_short')")


# ══════════════════════════════════════════════════════════════════════════════
# CLI Sanity Check
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """Run from Project_3/src: python portfolio_construction.py"""
    import numpy as np

    print("Portfolio construction sanity check\n" + "-" * 60)
    rng = np.random.default_rng(0)
    composite = pd.Series(rng.normal(size=20), index=[f"T{i}" for i in range(20)])

    long_only = form_portfolio(composite, mode="long_only", n_quantiles=5)
    print(f"Long-only: {len(long_only)} names, weights sum = {long_only.sum():.6f}")
    assert abs(long_only.sum() - 1.0) < 1e-9, "Long-only weights must sum to 1.0"
    assert (long_only.index.isin(composite.nlargest(4).index)).all(), \
        "Long-only holdings must be exactly the top-quintile names"

    long_short = form_portfolio(composite, mode="long_short", n_quantiles=5)
    print(f"Long-short: {len(long_short)} names, net weight = {long_short.sum():.6f}, "
          f"gross weight = {long_short.abs().sum():.6f}")
    assert abs(long_short.sum()) < 1e-9, "Long-short weights must net to zero (dollar-neutral)"
    assert abs(long_short.abs().sum() - 1.0) < 1e-9, "Long-short gross exposure must be 1.0"

    print("\nConfirmed: long-only sums to 1.0 and holds exactly the top quintile; "
          "long-short is dollar-neutral with 1.0 gross exposure.")
