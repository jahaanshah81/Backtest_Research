"""
oos_selection_validation.py
------------------------------
Enhancement (post-launch): a genuine, chronological train/test validation
of the strategy-SELECTION process itself, complementing the combinatorial
(CSCV/PBO) approach in `overfitting_stats.py` with a simpler, more
intuitive check that most people actually understand at a glance: split
the real historical sample into an early TRAIN period and a later TEST
period, pick the "best" variant using ONLY the train period (exactly as a
researcher would have done live, at that point in time), and see how that
SAME variant actually performed during the later, genuinely out-of-sample
test period -- compared to (a) the honest equal-weight headline strategy
over the same test window, and (b) the variant that would have looked
best with the benefit of test-period hindsight.

This reuses the ALREADY-COMPUTED strategy grid returns matrix (no new
backtests needed) -- it is a different STATISTICAL LENS on the exact same
underlying data as the CSCV/PBO analysis, not a new data source.
"""

import numpy as np
import pandas as pd


def train_test_split_returns(returns_matrix: pd.DataFrame, train_frac: float = 0.6) -> tuple:
    """Chronological (NOT random) split -- this is a time series, so the split must respect time order."""
    split_idx = int(len(returns_matrix) * train_frac)
    return returns_matrix.iloc[:split_idx], returns_matrix.iloc[split_idx:]


def select_best_by_sharpe(returns_df: pd.DataFrame) -> tuple:
    """Returns (best_variant_id, best_variant_sharpe) using only the given (train or test) window's data."""
    sharpes = returns_df.mean() / returns_df.std(ddof=0)
    best_id = sharpes.idxmax()
    return best_id, float(sharpes[best_id])


def out_of_sample_selection_validation(returns_matrix: pd.DataFrame, headline_returns: pd.Series,
                                        train_frac: float = 0.6) -> dict:
    """
    THE key question: if you had actually run this strategy-selection
    process live (pick the best-looking variant using only data available
    so far), would the variant you picked have kept winning once real,
    never-before-seen data arrived? Or would its apparent edge have
    evaporated -- exactly what DSR/PBO warn is likely?
    """
    train, test = train_test_split_returns(returns_matrix, train_frac)

    train_best_id, train_best_sharpe = select_best_by_sharpe(train)
    test_best_id, test_best_sharpe_hindsight = select_best_by_sharpe(test)

    # How did the TRAIN-period winner actually do once real out-of-sample data arrived?
    test_returns_of_train_best = test[train_best_id]
    test_sharpe_of_train_best = float(test_returns_of_train_best.mean() / test_returns_of_train_best.std(ddof=0))

    # What rank did the train-period winner achieve among all N variants, evaluated on TEST data?
    test_sharpes_all = (test.mean() / test.std(ddof=0)).sort_values(ascending=False)
    rank_of_train_best_in_test = int(test_sharpes_all.index.get_loc(train_best_id)) + 1  # 1 = best
    n_variants = returns_matrix.shape[1]

    # Honest baseline: the simple equal-weight headline strategy, over the SAME test window.
    headline_test = headline_returns.reindex(test.index).dropna()
    headline_test_sharpe = float(headline_test.mean() / headline_test.std(ddof=0)) if len(headline_test) > 1 else np.nan

    return {
        "train_periods": len(train), "test_periods": len(test),
        "train_best_variant_id": int(train_best_id), "train_best_sharpe": train_best_sharpe,
        "test_sharpe_of_train_best_variant": test_sharpe_of_train_best,
        "rank_of_train_best_in_test": rank_of_train_best_in_test, "n_variants": n_variants,
        "test_best_variant_id": int(test_best_id), "test_best_sharpe_hindsight": test_best_sharpe_hindsight,
        "headline_equal_weight_test_sharpe": headline_test_sharpe,
        "train_best_beat_headline_oos": test_sharpe_of_train_best > headline_test_sharpe,
    }


# ══════════════════════════════════════════════════════════════════════════════
# CLI Sanity Check
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Validates:
      1. train_test_split_returns respects chronological order (train
         strictly precedes test, no overlap, full coverage).
      2. On a SYNTHETIC dataset where one variant genuinely has a real,
         persistent edge (positive mean shifted well above the rest) and
         the others are pure noise, the train-period winner should USUALLY
         be that genuinely-good variant, and should continue to look good
         out-of-sample -- confirming the machinery correctly recognizes
         real, persistent skill when it is actually present (a positive
         control, complementing overfitting_stats.py's noise-based
         negative control).
    Run from Project_3/src: python oos_selection_validation.py
    """
    print("Out-of-sample selection validation sanity check\n" + "-" * 60)

    rng = np.random.default_rng(11)
    T, N = 100, 30
    dates = pd.date_range("2018-01-31", periods=T, freq="ME")
    noise = rng.normal(0, 0.02, size=(T, N))
    genuinely_good = rng.normal(0.01, 0.02, size=T)  # a real, persistent positive edge
    noise[:, 0] = genuinely_good
    returns_matrix = pd.DataFrame(noise, index=dates, columns=range(N))
    headline = pd.Series(rng.normal(0.002, 0.02, size=T), index=dates)

    train, test = train_test_split_returns(returns_matrix, train_frac=0.6)
    assert len(train) + len(test) == T, "Train + test must cover every period exactly once"
    assert train.index.max() < test.index.min(), "Train must strictly precede test chronologically"
    print(f"Confirmed: {len(train)} train periods strictly precede {len(test)} test periods, no overlap.")

    result = out_of_sample_selection_validation(returns_matrix, headline, train_frac=0.6)
    print(f"\nTrain-period winner: variant {result['train_best_variant_id']} "
          f"(train Sharpe={result['train_best_sharpe']:.3f})")
    print(f"That SAME variant's out-of-sample Sharpe: {result['test_sharpe_of_train_best_variant']:.3f} "
          f"(rank {result['rank_of_train_best_in_test']} of {result['n_variants']} on test data)")
    assert result["train_best_variant_id"] == 0, \
        "With one genuinely-skilled variant this obviously good, the train-period winner should correctly identify it"
    assert result["rank_of_train_best_in_test"] <= 3, \
        "A genuinely persistent edge should still rank near the top out-of-sample, not collapse"
    print("\nConfirmed: a variant with a REAL, persistent edge is correctly identified in-sample AND "
          "continues to rank near the top out-of-sample -- the machinery recognizes genuine skill "
          "when it is actually present (a positive control for the overfitting-detection framework).")
