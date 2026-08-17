"""
stress_testing.py
------------------
Enhancement (post-launch): how did the strategies actually perform during
REAL historical crisis windows -- rather than only relying on the
full-sample average Sharpe ratio, which can mask very different behavior
during genuine market stress? This mirrors the stress-testing modules
built for the companion Project_1 (options market-making) and Project_2
(LOB microstructure) projects, adapted here to real historical crisis
DATES rather than synthetic shocks, since the underlying strategy returns
are already monthly and tied to real calendar history.

Applied to the ALREADY-COMPUTED headline equal-weight strategy and the
naively-"best" grid variant -- no new backtests needed.
"""

import numpy as np
import pandas as pd

# Well-known, genuinely realized historical equity market stress windows
# overlapping this project's 2018-present backtest window.
CRISIS_WINDOWS = {
    "2018 Q4 selloff": ("2018-10-01", "2018-12-31"),
    "COVID-19 crash": ("2020-02-01", "2020-04-30"),
    "2022 bear market": ("2022-01-01", "2022-10-31"),
}


def compute_window_performance(returns: pd.Series, start, end) -> dict:
    """Realised performance of a return series restricted to [start, end]."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    window = returns[(returns.index >= start) & (returns.index <= end)]
    if window.empty:
        return None
    cum_return = float((1 + window).prod() - 1)
    return {
        "n_periods": len(window), "cumulative_return": cum_return,
        "worst_period_return": float(window.min()), "mean_period_return": float(window.mean()),
    }


def run_stress_scenarios(strategy_returns: dict) -> pd.DataFrame:
    """
    `strategy_returns`: {strategy_name: pd.Series of dated returns}. Runs
    every named strategy through every crisis window in `CRISIS_WINDOWS`.

    Returns
    -------
    pd.DataFrame, one row per (strategy, crisis window).
    """
    rows = []
    for strategy_name, returns in strategy_returns.items():
        for window_name, (start, end) in CRISIS_WINDOWS.items():
            perf = compute_window_performance(returns, start, end)
            if perf is None:
                continue
            rows.append({"strategy": strategy_name, "crisis_window": window_name, **perf})
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# CLI Sanity Check
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Validates:
      1. A synthetic crash embedded EXACTLY inside one named crisis window
         is correctly detected (large negative cumulative return in that
         specific window, near-zero in unrelated windows).
      2. Runs the real headline strategy + naive "best" grid variant
         through the actual historical crisis windows and reports honest,
         real numbers (not asserted, since we don't know the answer in
         advance -- this is a genuine empirical check, not a known-value test).
    Run from Project_3/src: python stress_testing.py
    """
    print("Historical crisis stress-testing sanity check\n" + "-" * 60)

    # --- Check 1: synthetic embedded crash detection ---
    dates = pd.date_range("2018-01-31", "2023-12-31", freq="ME")
    rng = np.random.default_rng(3)
    synthetic = pd.Series(rng.normal(0.01, 0.02, size=len(dates)), index=dates)
    covid_mask = (dates >= "2020-02-01") & (dates <= "2020-04-30")
    synthetic.loc[covid_mask] = -0.15  # a severe, synthetic crash placed exactly in the COVID window

    result = run_stress_scenarios({"synthetic_test": synthetic})
    covid_row = result[(result.strategy == "synthetic_test") & (result.crisis_window == "COVID-19 crash")].iloc[0]
    other_rows = result[(result.strategy == "synthetic_test") & (result.crisis_window != "COVID-19 crash")]
    print(f"Synthetic embedded crash -- COVID window cumulative return: {covid_row['cumulative_return']:.2%}")
    assert covid_row["cumulative_return"] < -0.3, "The embedded synthetic crash must show up as a severe loss"
    assert (other_rows["cumulative_return"] > -0.05).all(), "Unrelated windows should NOT show the embedded crash"
    print("Confirmed: a synthetic crash embedded in one specific window is correctly detected there, "
          "and does not leak into unrelated windows.")

    # --- Check 2: real strategies through real historical crises ---
    headline = pd.read_csv("../results/tables/headline_strategy_returns.csv", parse_dates=["date", "next_date"])
    headline_series = headline.set_index("next_date")["net_return"]

    grid_summary = pd.read_csv("../results/tables/strategy_grid_summary.csv")
    returns_matrix = pd.read_csv("../results/tables/strategy_grid_returns_matrix.csv", index_col=0, parse_dates=True)
    returns_matrix.columns = returns_matrix.columns.astype(int)
    best_id = grid_summary.iloc[0]["variant_id"]
    best_series = returns_matrix[best_id]
    # returns_matrix is indexed by period-START date ("date"); remap to period-END
    # ("next_date") so crisis-window filtering reflects when each return was actually
    # REALIZED, matching how headline_series is indexed above. Getting this backwards
    # (filtering by period-start instead) shifts every return's window classification
    # by one full rebalance period -- a real, easy-to-make mistake, not a hypothetical one.
    next_date_by_start = headline.set_index("date")["next_date"]
    best_series = best_series.rename(index=lambda d: next_date_by_start.get(d, pd.NaT)).dropna()
    best_series.index = pd.to_datetime(best_series.index)

    real_result = run_stress_scenarios({"Headline (equal-weight)": headline_series,
                                         "Naive best-of-grid": best_series})
    print(f"\nReal strategies through real historical crisis windows:\n{real_result.to_string(index=False)}")
