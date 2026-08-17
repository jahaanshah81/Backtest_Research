"""
run_experiment.py
------------------
Master orchestration script for the Statistical Arbitrage Backtester with
Overfitting Correction project. Runs the full pipeline end to end against
real, free, point-in-time data and saves every table used in the write-up.

Because building the strategy variant grid means running MANY full
walk-forward backtests (one per candidate strategy), this script takes
several minutes to run (comparable to the companion Project_1's full
pipeline run) -- this is expected, not a hang.

Usage (from Project_3/):
    python src/run_experiment.py
"""

import os
import time

import numpy as np
import pandas as pd

from point_in_time_universe import fetch_and_cache_wikipedia_tables, get_universe
from price_data import load_or_download_prices
from fundamentals_data import load_cik_ticker_map, build_fundamentals_panel, build_fundamentals_index
from factors import build_price_index, compute_raw_factors
from walk_forward import generate_rebalance_dates, walk_forward_backtest, annualized_sharpe
from strategy_grid import generate_variant_grid, run_strategy_grid
from overfitting_stats import (deflated_sharpe_ratio, minimum_track_record_length,
                                probability_of_backtest_overfitting, effective_number_of_trials)
from lookahead_bias_demo import build_naive_fundamentals_index, compare_correct_vs_naive
from oos_selection_validation import out_of_sample_selection_validation
from stress_testing import run_stress_scenarios

ROOT = os.path.join(os.path.dirname(__file__), "..")
TABLE_DIR = os.path.join(ROOT, "results", "tables")
os.makedirs(TABLE_DIR, exist_ok=True)

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "BAC", "V", "MA",
           "JNJ", "UNH", "PFE", "PG", "KO", "WMT", "HD", "COST", "MCD", "CSCO",
           "ORCL", "ADBE", "INTC", "CAT", "DIS"]
START_DATE = "2018-01-01"
END_DATE = pd.Timestamp.today().strftime("%Y-%m-%d")
N_VARIANTS = 60
N_SPLITS_PBO = 8
HEADLINE_WEIGHTS = {"value": 0.25, "quality": 0.25, "size": 0.25, "momentum": 0.25}


def step1_data_pipeline():
    print("\n[Step 1] Point-in-time data pipeline")
    print("-" * 60)
    t0 = time.time()

    constituents, changes = fetch_and_cache_wikipedia_tables()
    print(f"  S&P 500 universe: {len(constituents)} current constituents, "
          f"{len(changes)} historical change events ({changes['date'].min().date()} to {changes['date'].max().date()})")

    prices = load_or_download_prices(TICKERS, start="2015-01-01")
    price_index = build_price_index(prices)
    print(f"  Prices: {len(prices):,} rows across {prices['ticker'].nunique()} tickers")

    cik_map = load_cik_ticker_map()
    panel = build_fundamentals_panel(TICKERS, cik_map)
    fundamentals_index = build_fundamentals_index(panel)
    naive_fundamentals_index = build_naive_fundamentals_index(panel)
    coverage = panel.groupby("ticker").size()
    print(f"  Fundamentals: {len(panel):,} facts fetched. Per-ticker coverage:\n{coverage.to_string()}")
    zero_coverage = [t for t in TICKERS if t not in coverage.index]
    if zero_coverage:
        print(f"  NOTE: {zero_coverage} returned zero fundamentals facts under our exact tag set "
              f"-- real-data tagging inconsistency, handled gracefully (NaN factors), not hidden.")

    rebalance_dates = generate_rebalance_dates(price_index, START_DATE, END_DATE, freq="M")
    universe_calendar = {d: (get_universe(d, constituents, changes) & set(TICKERS)) for d in rebalance_dates}
    avg_universe_size = np.mean([len(u) for u in universe_calendar.values()])
    print(f"  Rebalance dates: {len(rebalance_dates)} ({rebalance_dates[0].date()} to {rebalance_dates[-1].date()}), "
          f"avg point-in-time universe size (of our {len(TICKERS)}-ticker basket): {avg_universe_size:.1f}")

    print(f"  Step 1 completed in {time.time()-t0:.1f}s")
    return {
        "price_index": price_index, "fundamentals_index": fundamentals_index,
        "naive_fundamentals_index": naive_fundamentals_index, "rebalance_dates": rebalance_dates,
        "universe_calendar": universe_calendar, "panel": panel,
    }


def step2_headline_strategy(ctx: dict):
    print("\n[Step 2] Headline strategy: equal-weight 4-factor, long-only top quintile")
    print("-" * 60)
    t0 = time.time()
    result = walk_forward_backtest(ctx["rebalance_dates"], ctx["universe_calendar"], ctx["price_index"],
                                    ctx["fundamentals_index"], HEADLINE_WEIGHTS, mode="long_only", n_quantiles=5)
    result.to_csv(os.path.join(TABLE_DIR, "headline_strategy_returns.csv"), index=False)

    sharpe = annualized_sharpe(result["net_return"])
    cum_gross = float((1 + result["gross_return"]).prod() - 1)
    cum_net = float((1 + result["net_return"]).prod() - 1)
    print(f"  Periods: {len(result)}  |  Annualized Sharpe (net): {sharpe:.3f}")
    print(f"  Cumulative gross return: {cum_gross:.2%}  |  Cumulative net return: {cum_net:.2%}")
    print(f"  Mean turnover: {result['turnover'].mean():.3f}  |  Mean cost: {result['cost_bps'].mean():.3f} bps")
    print(f"  Step 2 completed in {time.time()-t0:.1f}s")
    return {"result": result, "sharpe": sharpe, "cum_gross": cum_gross, "cum_net": cum_net}


def step3_lookahead_bias_demo(ctx: dict):
    print("\n[Step 3] Look-ahead bias demonstration: correct vs. naive fundamentals dating")
    print("-" * 60)
    t0 = time.time()
    comparison = compare_correct_vs_naive(ctx["rebalance_dates"], ctx["universe_calendar"], ctx["price_index"],
                                          ctx["fundamentals_index"], ctx["naive_fundamentals_index"],
                                          HEADLINE_WEIGHTS, mode="long_only", n_quantiles=5)
    summary = {k: v for k, v in comparison.items() if not k.endswith("_result")}
    pd.Series(summary).to_csv(os.path.join(TABLE_DIR, "lookahead_bias_comparison.csv"))
    comparison["correct_result"].to_csv(os.path.join(TABLE_DIR, "lookahead_correct_returns.csv"), index=False)
    comparison["naive_result"].to_csv(os.path.join(TABLE_DIR, "lookahead_naive_returns.csv"), index=False)

    print(f"  Correct (point-in-time): Sharpe={comparison['correct_sharpe']:.3f}, "
          f"cum. return={comparison['correct_cum_return']:.2%}")
    print(f"  Naive (period-end-date lookahead): Sharpe={comparison['naive_sharpe']:.3f}, "
          f"cum. return={comparison['naive_cum_return']:.2%}")
    print(f"  Sharpe inflation from the bug: {comparison['sharpe_inflation']:+.3f}  |  "
          f"Cum. return inflation: {comparison['cum_return_inflation']:+.2%}")
    print(f"  Step 3 completed in {time.time()-t0:.1f}s")
    return comparison


def step4_strategy_grid(ctx: dict):
    print(f"\n[Step 4] Strategy variant grid ({N_VARIANTS} candidates -- the 'garden of forking paths')")
    print("-" * 60)
    t0 = time.time()
    variants = generate_variant_grid(n_variants=N_VARIANTS, seed=42)
    returns_matrix, summary = run_strategy_grid(variants, ctx["rebalance_dates"], ctx["universe_calendar"],
                                                 ctx["price_index"], ctx["fundamentals_index"])
    returns_matrix.to_csv(os.path.join(TABLE_DIR, "strategy_grid_returns_matrix.csv"))
    summary.to_csv(os.path.join(TABLE_DIR, "strategy_grid_summary.csv"), index=False)

    print(f"  Backtested {len(summary)} variants over {returns_matrix.shape[0]} periods each")
    print(f"  Sharpe distribution: min={summary['sharpe'].min():.3f}, mean={summary['sharpe'].mean():.3f}, "
          f"max={summary['sharpe'].max():.3f}, std={summary['sharpe'].std():.3f}")
    print(f"\n  Top 5 variants by NAIVE in-sample Sharpe (before any overfitting correction):")
    print(summary.head(5)[["variant_id", "weight_value", "weight_quality", "weight_size", "weight_momentum",
                            "momentum_lookback_days", "mode", "n_quantiles", "sharpe", "cum_return"]].to_string(index=False))
    print(f"  Step 4 completed in {time.time()-t0:.1f}s")
    return {"variants": variants, "returns_matrix": returns_matrix, "summary": summary}


def step5_overfitting_correction(grid_result: dict):
    print("\n[Step 5] Overfitting correction: Deflated Sharpe Ratio, MinTRL, and PBO")
    print("-" * 60)
    summary = grid_result["summary"]
    returns_matrix = grid_result["returns_matrix"]

    # IMPORTANT: DSR's formula requires SR* and the trial-Sharpe distribution to be
    # in the SAME (per-period) units, with T doing the only annualization-equivalent
    # adjustment -- summary["sharpe"] is ANNUALIZED (x sqrt(12)), so it must be
    # converted back to per-period (monthly) here before use, matching how
    # best_sharpe_period is computed directly from monthly returns below. Mixing
    # annualized and per-period Sharpes in the same DSR call would silently produce
    # a meaningless z-statistic -- caught by reviewing the units before trusting this
    # step's output, not after.
    trial_sharpes_annualized = summary.set_index("variant_id")["sharpe"].reindex(returns_matrix.columns).to_numpy()
    trial_sharpes = trial_sharpes_annualized / np.sqrt(12)
    best_col = summary.iloc[0]["variant_id"]
    best_returns = returns_matrix[best_col].to_numpy()
    T = len(best_returns)
    best_sharpe_period = best_returns.mean() / best_returns.std(ddof=0)

    dsr_result = deflated_sharpe_ratio(best_sharpe_period, trial_sharpes, T)
    print(f"  Naively-selected 'best' variant (id={best_col}): in-sample annualized Sharpe = "
          f"{summary.iloc[0]['sharpe']:.3f}")
    print(f"  Deflated Sharpe Ratio (probability this reflects genuine skill, "
          f"correcting for {len(trial_sharpes)} trials): {dsr_result['dsr']:.1%}")
    print(f"    (SR0, the expected best-of-{len(trial_sharpes)} Sharpe under pure luck: {dsr_result['sr0']:.4f} "
          f"per-period vs. observed {best_sharpe_period:.4f} per-period)")

    min_trl = minimum_track_record_length(best_sharpe_period, dsr_result["sr0"], dsr_target=0.95)
    print(f"  Minimum track record length for 95% confidence at this Sharpe/SR0: "
          f"{min_trl:.0f} periods ({min_trl/12:.1f} years of monthly data) -- we have {T} periods "
          f"({T/12:.1f} years)")

    pbo_result = probability_of_backtest_overfitting(returns_matrix, n_splits=N_SPLITS_PBO)
    print(f"\n  Probability of Backtest Overfitting (CSCV, {pbo_result['n_combinations']} combinations, "
          f"{pbo_result['n_splits']} blocks of {pbo_result['block_size']} periods): {pbo_result['pbo']:.1%}")

    out = {
        "best_variant_id": best_col, "best_variant_sharpe_annualized": summary.iloc[0]["sharpe"],
        "best_variant_sharpe_per_period": best_sharpe_period, "dsr": dsr_result["dsr"],
        "sr0": dsr_result["sr0"], "n_trials": len(trial_sharpes), "min_track_record_length_periods": min_trl,
        "min_track_record_length_years": min_trl / 12, "actual_periods": T, "actual_years": T / 12,
        "pbo": pbo_result["pbo"], "pbo_n_combinations": pbo_result["n_combinations"],
        "pbo_n_splits": pbo_result["n_splits"],
    }
    pd.Series(out).to_csv(os.path.join(TABLE_DIR, "overfitting_correction_summary.csv"))
    pd.Series(pbo_result["logits"]).to_csv(os.path.join(TABLE_DIR, "pbo_logit_distribution.csv"), index=False)
    return out


def step6_oos_selection_validation(grid_result: dict):
    print("\n[Step 6] Out-of-sample selection validation (chronological train/test)")
    print("-" * 60)
    t0 = time.time()
    returns_matrix = grid_result["returns_matrix"]
    headline = pd.read_csv(os.path.join(TABLE_DIR, "headline_strategy_returns.csv"), parse_dates=["date"])
    headline_returns = headline.set_index("date")["net_return"]

    result = out_of_sample_selection_validation(returns_matrix, headline_returns, train_frac=0.6)
    print(f"  Train period: {result['train_periods']} periods  |  Test period: {result['test_periods']} periods")
    print(f"  Train-period 'best' variant (id={result['train_best_variant_id']}): "
          f"train Sharpe={result['train_best_sharpe']:.3f}")
    print(f"  That SAME variant's out-of-sample (test-period) Sharpe: "
          f"{result['test_sharpe_of_train_best_variant']:.3f} "
          f"(rank {result['rank_of_train_best_in_test']} of {result['n_variants']} on test data)")
    print(f"  Honest equal-weight headline strategy's test-period Sharpe: "
          f"{result['headline_equal_weight_test_sharpe']:.3f}")
    print(f"  Test-period hindsight-best variant (id={result['test_best_variant_id']}): "
          f"Sharpe={result['test_best_sharpe_hindsight']:.3f}")
    print(f"  Did the train-period 'winner' beat the honest headline strategy out-of-sample? "
          f"{result['train_best_beat_headline_oos']}")
    print(f"  Step 6 completed in {time.time()-t0:.1f}s")

    pd.Series(result).to_csv(os.path.join(TABLE_DIR, "oos_selection_validation_summary.csv"))
    return result


def step7_effective_trials(grid_result: dict, overfitting_result: dict):
    print("\n[Step 7] Effective number of independent trials (correlation-adjusted)")
    print("-" * 60)
    t0 = time.time()
    returns_matrix = grid_result["returns_matrix"]
    summary = grid_result["summary"]

    eff_result = effective_number_of_trials(returns_matrix)
    print(f"  Raw number of trials: {eff_result['n_trials_raw']}  |  "
          f"Average pairwise correlation across all variants: {eff_result['avg_pairwise_correlation']:.3f}")
    print(f"  Effective (correlation-adjusted) number of independent trials: "
          f"{eff_result['n_trials_effective']:.1f}")

    # Recompute DSR/MinTRL using the corrected (lower) effective trial count -- fewer
    # EFFECTIVE trials means less "look-elsewhere" luck to correct for, so DSR should
    # rise relative to the naive raw-N version computed in Step 5.
    trial_sharpes_annualized = summary.set_index("variant_id")["sharpe"].reindex(returns_matrix.columns).to_numpy()
    trial_sharpes = trial_sharpes_annualized / np.sqrt(12)
    best_sharpe_period = overfitting_result["best_variant_sharpe_per_period"]
    T = overfitting_result["actual_periods"]

    dsr_result_neff = deflated_sharpe_ratio(best_sharpe_period, trial_sharpes, T,
                                             n_override=eff_result["n_trials_effective"])
    print(f"  DSR using raw N={eff_result['n_trials_raw']} trials (Step 5): {overfitting_result['dsr']:.1%}")
    print(f"  DSR using effective N={eff_result['n_trials_effective']:.1f} trials (this step): "
          f"{dsr_result_neff['dsr']:.1%}")
    print(f"  Step 7 completed in {time.time()-t0:.1f}s")

    out = {**eff_result, "dsr_raw_n": overfitting_result["dsr"], "dsr_effective_n": dsr_result_neff["dsr"],
           "sr0_raw_n": overfitting_result["sr0"], "sr0_effective_n": dsr_result_neff["sr0"]}
    pd.Series(out).to_csv(os.path.join(TABLE_DIR, "effective_trials_summary.csv"))
    return out


def step8_stress_testing(grid_result: dict):
    print("\n[Step 8] Historical crisis stress testing")
    print("-" * 60)
    t0 = time.time()
    headline = pd.read_csv(os.path.join(TABLE_DIR, "headline_strategy_returns.csv"), parse_dates=["date", "next_date"])
    headline_returns = headline.set_index("next_date")["net_return"]

    summary = grid_result["summary"]
    returns_matrix = grid_result["returns_matrix"]
    best_id = summary.iloc[0]["variant_id"]
    best_returns = returns_matrix[best_id]
    # returns_matrix is indexed by period-START date; shift to period-END ("next_date")
    # dates so crisis-window filtering lines up with when returns were actually realized,
    # matching how headline_returns is indexed above.
    next_date_by_start = headline.set_index("date")["next_date"]
    best_returns = best_returns.rename(index=lambda d: next_date_by_start.get(d, pd.NaT)).dropna()
    best_returns.index = pd.to_datetime(best_returns.index)

    result = run_stress_scenarios({"Headline (equal-weight)": headline_returns,
                                    f"Naive best-of-grid (id={best_id})": best_returns})
    print(f"\n{result.to_string(index=False)}")
    print(f"  Step 8 completed in {time.time()-t0:.1f}s")

    result.to_csv(os.path.join(TABLE_DIR, "stress_test_results.csv"), index=False)
    return result


def main():
    print("\n" + "=" * 60)
    print("  Statistical Arbitrage Backtester with Overfitting Correction")
    print("=" * 60)
    t_start = time.time()

    ctx = step1_data_pipeline()
    step2_headline_strategy(ctx)
    step3_lookahead_bias_demo(ctx)
    grid_result = step4_strategy_grid(ctx)
    overfitting_result = step5_overfitting_correction(grid_result)
    step6_oos_selection_validation(grid_result)
    step7_effective_trials(grid_result, overfitting_result)
    step8_stress_testing(grid_result)

    print("\n" + "=" * 60)
    print(f"  Experiment complete in {(time.time()-t_start)/60:.1f} minutes.")
    print(f"  Tables -> {os.path.abspath(TABLE_DIR)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
