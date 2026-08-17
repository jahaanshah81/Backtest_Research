"""
overfitting_stats.py
----------------------
Phase 4: THE core differentiator of this project -- correcting for
backtest overfitting and multiple-testing/selection bias, following
Bailey & Lopez de Prado's Deflated Sharpe Ratio (DSR) and the
Combinatorially-Symmetric-Cross-Validation-based Probability of Backtest
Overfitting (PBO). Both formulas were VERIFIED (not guessed) during
planning against Wikipedia's dedicated "Deflated Sharpe ratio" page,
which cites Bailey & Lopez de Prado (2014), Journal of Portfolio
Management 40(5):94-107 (SSRN 2460551); the PBO/CSCV method is cited via
Bailey, Borwein, Lopez de Prado & Zhu, "Pseudo-Mathematics and Financial
Charlatanism," Notices of the AMS 61(5):458-471 (2014), and their full
paper "The Probability of Backtest Overfitting," Journal of Computational
Finance (2015/2016).

Why this matters (the point of the whole project): if a researcher tries
N candidate strategies and reports only the single best one's Sharpe
ratio, that Sharpe is inflated purely by SELECTION -- even N genuinely
skill-less (mean-zero) strategies will produce a best-of-N Sharpe that
looks statistically significant by a naive t-test. DSR corrects the
significance test for exactly this effect; PBO directly measures, via
resampling, how often the in-sample-best choice turns out to be a below-
median performer out-of-sample.

Mathematical definitions (Wikipedia "Deflated Sharpe ratio", verified)
-----------------------------------------------------------------------
False Strategy Theorem (expected max Sharpe ratio under N unskilled
trials, used to build the multiple-testing-corrected null SR0):
    SR0 = sqrt(V[SR_n]) * ((1-gamma)*Phi^-1(1 - 1/N) + gamma*Phi^-1(1 - 1/(N*e)))
    gamma  = Euler-Mascheroni constant (~0.5772)
    e      = Euler's number
    V[SR_n]= cross-sectional variance of the N observed trial Sharpe ratios

Deflated Sharpe Ratio:
    DSR = Phi( (SR* - SR0) * sqrt(T-1) / sqrt(1 - g3*SR0 + (g4-1)/4*SR0^2) )
    SR*    = the observed (non-annualized, per-period) Sharpe ratio of the
             strategy being tested (e.g. the naively-selected "best" one)
    g3, g4 = skewness and (regular, NOT excess -- normal distribution
             g4=3) kurtosis of the strategy's own per-period returns
    T      = number of return observations

Minimum Track Record Length (same source):
    MinTRL = 1 + (1 - g3*SR0 + (g4-1)/4*SR0^2) * (Phi^-1(DSR*) / (SR* - SR0))^2

Probability of Backtest Overfitting (CSCV), Bailey/Borwein/Lopez de
Prado/Zhu:
    1. Split the T x N matrix of trial returns into S contiguous blocks.
    2. For every way of choosing S/2 blocks as "in-sample" (IS) and the
       complementary S/2 as "out-of-sample" (OOS) -- C(S, S/2) combinations
       total:
         a. Find the strategy with the BEST in-sample Sharpe ratio.
         b. Find that SAME strategy's relative rank omega among all N
            strategies' OUT-OF-SAMPLE Sharpe ratios (omega near 1 = it was
            also one of the best OOS; omega near 0 = it was one of the
            worst OOS despite looking best in-sample).
         c. logit(omega) = ln(omega / (1 - omega)).
    3. PBO = fraction of combinations with logit(omega) < 0 -- i.e. the
       fraction of the time the in-sample-optimal choice turned out to be
       a BELOW-MEDIAN performer out-of-sample. PBO near 0.5 means in-sample
       selection carries no genuine out-of-sample information (pure luck);
       PBO near 0 means in-sample selection is a reliable guide to future
       performance (the ideal, rarely achieved in practice with many
       correlated trials).

Important caveat about PBO's own estimation variance (discovered while
validating this implementation, documented rather than hidden): the
C(S, S/2) combinations share overlapping blocks with each other (e.g. with
S=8, the IS-block-sets {0,1,2,3} and {0,1,2,4} share 3 of 4 blocks), so
they are HIGHLY CORRELATED, not independent looks at the true rate. A
SINGLE dataset's PBO point estimate can therefore deviate substantially
from its true expectation (empirically, single noise-realization PBO
estimates ranged from ~20% to ~90% in testing, even though the average
across many independent realizations converges to ~50% as theory
predicts). This is a real, known property of CSCV with a modest number of
blocks -- not a bug -- and is exactly why `__main__` below validates PBO
by averaging over many independent synthetic realizations rather than
trusting a single one, and why the report discusses this nuance when
interpreting the real strategy grid's single PBO estimate.
"""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER_MASCHERONI = 0.5772156649
E = np.e


def _sharpe(returns: np.ndarray, axis=0) -> np.ndarray:
    mu = returns.mean(axis=axis)
    sigma = returns.std(axis=axis, ddof=0)
    return np.divide(mu, sigma, out=np.zeros_like(mu, dtype=float), where=sigma > 1e-12)


def expected_max_sharpe(trial_sharpes: np.ndarray, n_override: int = None) -> float:
    """
    SR0: the False Strategy Theorem's expected maximum Sharpe ratio among
    `len(trial_sharpes)` trials, ASSUMING all trials have zero true skill
    -- i.e. how good the best-of-N should look purely by chance, given how
    dispersed the N observed trial Sharpes actually are.

    `n_override`: use a different N in the (1-gamma)*Phi^-1(1-1/N) +
    gamma*Phi^-1(1-1/(N*e)) term than `len(trial_sharpes)`, while still
    using the FULL trial_sharpes array's variance -- this is exactly what
    `effective_number_of_trials` needs: the raw trial count may overstate
    how many genuinely INDEPENDENT bets were actually made, if many trials
    are highly correlated with each other (e.g. similar factor weightings).
    """
    N = n_override if n_override is not None else len(trial_sharpes)
    if N <= 1:
        return 0.0
    var_sr = np.var(trial_sharpes, ddof=0)
    term = (1 - EULER_MASCHERONI) * norm.ppf(1 - 1.0 / N) + EULER_MASCHERONI * norm.ppf(1 - 1.0 / (N * E))
    return float(np.sqrt(var_sr) * term)


def deflated_sharpe_ratio(sr_star: float, trial_sharpes: np.ndarray, T: int,
                           skew: float = 0.0, kurtosis: float = 3.0, n_override: int = None) -> dict:
    """
    Computes the Deflated Sharpe Ratio for a strategy with observed
    (non-annualized) Sharpe `sr_star`, evaluated against `len(trial_sharpes)`
    total trials (INCLUDING itself) -- DSR is the probability that `sr_star`
    reflects genuine skill rather than being explainable by selection bias
    across that many trials.

    `kurtosis` uses the REGULAR (not excess) convention -- a normal
    distribution has kurtosis=3, which correctly collapses the (g4-1)/4
    term in the variance-of-SR formula to its textbook 0.5 coefficient.

    `n_override`: see `expected_max_sharpe` -- use an effective (rather
    than raw) trial count for the SR0 threshold.
    """
    sr0 = expected_max_sharpe(trial_sharpes, n_override=n_override)
    denom = np.sqrt(max(1 - skew * sr0 + (kurtosis - 1) / 4 * sr0 ** 2, 1e-12))
    z = (sr_star - sr0) * np.sqrt(T - 1) / denom
    dsr = float(norm.cdf(z))
    return {"dsr": dsr, "sr0": sr0, "sr_star": sr_star,
            "n_trials": n_override if n_override is not None else len(trial_sharpes), "z_stat": float(z)}


def minimum_track_record_length(sr_star: float, sr0: float, dsr_target: float = 0.95,
                                 skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """
    MinTRL: the minimum number of return observations needed for `sr_star`
    (tested against null `sr0`) to reach `dsr_target` confidence. Returns
    a (possibly non-integer) period count in the SAME frequency as
    `sr_star`/`sr0` were measured (e.g. trading days if using daily SRs).
    """
    if abs(sr_star - sr0) < 1e-12:
        return float("inf")
    variance_term = 1 - skew * sr0 + (kurtosis - 1) / 4 * sr0 ** 2
    return 1 + variance_term * (norm.ppf(dsr_target) / (sr_star - sr0)) ** 2


def effective_number_of_trials(returns_matrix: pd.DataFrame) -> dict:
    """
    DSR/PBO as implemented above treat all N trials as equally, fully
    independent -- but a grid of factor-weight variants is NOT: many
    variants share similar weightings and therefore highly CORRELATED
    return streams, so the number of genuinely INDEPENDENT "bets" actually
    made is smaller than the raw trial count N. This is an explicitly
    named nuance in the DSR literature (Wikipedia's "Deflated Sharpe
    ratio" page notes DSR accounts for "the number of trials, and their
    effective independence, often estimated through clustering").

    Uses a standard, simple closed-form approximation for the effective
    sample size of N correlated variables with average pairwise
    correlation rho: N_eff = N / (1 + (N-1)*rho). This is a standard
    formula for the effective number of independent observations/trials
    under uniform pairwise correlation (used e.g. for effective sample
    size adjustments in meta-analysis and multiple-testing correction).

    Returns
    -------
    dict: n_trials_raw, avg_pairwise_correlation, n_trials_effective.
    """
    corr = returns_matrix.corr().to_numpy()
    n = corr.shape[0]
    off_diagonal = corr[~np.eye(n, dtype=bool)]
    avg_corr = float(np.mean(off_diagonal))
    avg_corr_clipped = max(avg_corr, 0.0)  # a negative average correlation would inflate N_eff above N, which is not meaningful here
    n_eff = n / (1 + (n - 1) * avg_corr_clipped)
    return {"n_trials_raw": n, "avg_pairwise_correlation": avg_corr, "n_trials_effective": float(n_eff)}


def probability_of_backtest_overfitting(returns_matrix: pd.DataFrame, n_splits: int = 8) -> dict:
    """
    Combinatorially-Symmetric Cross-Validation (CSCV) estimate of the
    Probability of Backtest Overfitting. `n_splits` must be even; smaller
    values (e.g. 8 rather than the literature's common 16) are more
    appropriate for a modest sample length T (fewer, larger blocks each
    still contain enough periods for a meaningful Sharpe estimate) -- see
    module docstring.
    """
    if n_splits % 2 != 0:
        raise ValueError("n_splits must be even")
    values = returns_matrix.to_numpy()
    T, N = values.shape
    block_size = T // n_splits
    if block_size < 2:
        raise ValueError(f"Not enough periods ({T}) to split into {n_splits} usable blocks")
    usable_T = block_size * n_splits
    blocks = [values[i * block_size:(i + 1) * block_size] for i in range(n_splits)]

    half = n_splits // 2
    logits = []
    for combo in combinations(range(n_splits), half):
        is_idx = set(combo)
        oos_idx = set(range(n_splits)) - is_idx
        is_data = np.concatenate([blocks[i] for i in sorted(is_idx)], axis=0)
        oos_data = np.concatenate([blocks[i] for i in sorted(oos_idx)], axis=0)

        is_sharpe = _sharpe(is_data, axis=0)
        oos_sharpe = _sharpe(oos_data, axis=0)

        best_n = int(np.argmax(is_sharpe))
        # rank FROM THE BOTTOM: rank=N means best_n truly was the best performer OOS too.
        oos_rank = int((oos_sharpe < oos_sharpe[best_n]).sum()) + 1
        omega = oos_rank / (N + 1)
        omega = min(max(omega, 1e-6), 1 - 1e-6)  # guard the logit against exactly 0/1
        logits.append(np.log(omega / (1 - omega)))

    logits = np.array(logits)
    return {
        "pbo": float((logits < 0).mean()), "logits": logits, "n_combinations": len(logits),
        "n_splits": n_splits, "block_size": block_size, "usable_T": usable_T,
    }


# ══════════════════════════════════════════════════════════════════════════════
# CLI Sanity Check
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Three independent validations, each against a KNOWN reference (not
    just "does it run"):
      1. MinTRL reproduces the source paper's own worked numeric example
         almost exactly: an observed ANNUALIZED Sharpe of 0.95 (single
         trial, so SR0=0) needs ~3 years (~756 trading days) of DAILY
         returns to reach 95% DSR confidence.
      2. SR0 (expected max Sharpe under N unskilled trials) INCREASES
         monotonically with N -- more trials makes it mechanically easier
         for the best-of-N to look good by chance alone.
      3. PBO on genuinely random, zero-skill synthetic strategies should
         be close to 50% (no true out-of-sample information in the
         in-sample-best pick) -- BEFORE trusting the same machinery on
         the real strategy grid in run_experiment.py.
    Run from Project_3/src: python overfitting_stats.py
    """
    print("Overfitting-correction statistics sanity check\n" + "-" * 60)

    # --- Check 1: MinTRL worked example from the source paper ---
    annualized_sr = 0.95
    daily_sr = annualized_sr / np.sqrt(252)
    min_trl_days = minimum_track_record_length(daily_sr, sr0=0.0, dsr_target=0.95, skew=0.0, kurtosis=3.0)
    min_trl_years = min_trl_days / 252
    print(f"MinTRL for annualized SR*=0.95 (single trial, 95% confidence): "
          f"{min_trl_days:.1f} trading days ({min_trl_years:.2f} years)")
    assert abs(min_trl_years - 3.0) < 0.05, \
        f"Should match the source paper's own worked example of ~3.0 years, got {min_trl_years:.2f}"
    print("Confirmed: matches the source paper's own worked example (~3.0 years) almost exactly.")

    # --- Check 2: SR0 increases with N ---
    rng = np.random.default_rng(7)
    sr0_values = []
    for N in [5, 20, 50, 200]:
        trial_sharpes = rng.normal(0, 0.3, size=N)
        sr0_values.append(expected_max_sharpe(trial_sharpes))
    print(f"\nSR0 (expected max Sharpe under N unskilled trials) for N=[5,20,50,200]: "
          f"{[f'{v:.3f}' for v in sr0_values]}")
    assert all(sr0_values[i] <= sr0_values[i + 1] + 1e-9 for i in range(len(sr0_values) - 1)), \
        "SR0 should increase (or stay flat) with more trials"
    print("Confirmed: SR0 increases with the number of trials (more trials -> easier to look good by luck).")

    # --- Check on effective_number_of_trials: highly correlated trials should give N_eff << N ---
    T_corr = 150
    base_signal = rng.normal(0, 0.02, size=T_corr)
    # 40 near-duplicate variants (base signal + tiny idiosyncratic noise -- highly correlated)
    correlated_returns = pd.DataFrame({i: base_signal + rng.normal(0, 0.001, size=T_corr) for i in range(40)})
    eff_result_correlated = effective_number_of_trials(correlated_returns)
    print(f"\n40 HIGHLY CORRELATED variants: avg pairwise correlation = "
          f"{eff_result_correlated['avg_pairwise_correlation']:.3f}, "
          f"N_effective = {eff_result_correlated['n_trials_effective']:.1f} (raw N = 40)")
    assert eff_result_correlated["n_trials_effective"] < 5, \
        "40 near-duplicate (highly correlated) variants should have effective N close to 1, not 40"

    independent_returns = pd.DataFrame({i: rng.normal(0, 0.02, size=T_corr) for i in range(40)})
    eff_result_independent = effective_number_of_trials(independent_returns)
    print(f"40 GENUINELY INDEPENDENT variants: avg pairwise correlation = "
          f"{eff_result_independent['avg_pairwise_correlation']:.3f}, "
          f"N_effective = {eff_result_independent['n_trials_effective']:.1f} (raw N = 40)")
    assert eff_result_independent["n_trials_effective"] > 30, \
        "40 genuinely independent variants should have effective N close to 40, not artificially deflated"
    print("Confirmed: effective_number_of_trials correctly distinguishes near-duplicate variants "
          "(N_eff close to 1) from genuinely independent ones (N_eff close to the raw count).")

    # --- Check 3: PBO on pure noise should be near 50% ON AVERAGE ---
    # A SINGLE noise realization's PBO estimate has surprisingly high variance: the
    # C(n_splits, n_splits/2) combinations share overlapping blocks (e.g. combos
    # {0,1,2,3} and {0,1,2,4} share 3 of 4 blocks), so they are highly CORRELATED,
    # not independent looks at the true rate -- discovered empirically while building
    # this check (a single T=240,N=50 draw gave 84.3%, which looked like a bug at
    # first). Averaging across many INDEPENDENT noise realizations is the correct
    # way to validate the expectation; this is itself an honest, useful finding about
    # CSCV/PBO worth remembering when interpreting a single real backtest's PBO number
    # -- see report.md for the fuller discussion.
    T_noise, N_noise, n_realizations = 240, 30, 25
    pbo_estimates = []
    for _ in range(n_realizations):
        noise_returns = pd.DataFrame(rng.normal(0, 0.02, size=(T_noise, N_noise)))
        pbo_estimates.append(probability_of_backtest_overfitting(noise_returns, n_splits=8)["pbo"])
    pbo_estimates = np.array(pbo_estimates)
    print(f"\nPBO on {N_noise} genuinely random (zero-skill) strategies, T={T_noise}, "
          f"averaged over {n_realizations} INDEPENDENT noise realizations:")
    print(f"  mean = {pbo_estimates.mean():.1%}  (individual-realization std = {pbo_estimates.std():.1%}, "
          f"range [{pbo_estimates.min():.0%}, {pbo_estimates.max():.0%}])")
    assert 0.35 <= pbo_estimates.mean() <= 0.65, \
        f"Averaged over many independent noise realizations, PBO should be close to 50%, got {pbo_estimates.mean():.1%}"
    print("Confirmed: averaged over many independent realizations, PBO on pure noise is close to 50% "
          "(in-sample selection carries no genuine out-of-sample information when there is no real skill "
          "anywhere) -- the CSCV machinery is trustworthy before applying it to the real strategy grid. "
          "(Any SINGLE realization can deviate substantially from 50%, as shown above -- a real property "
          "of CSCV with a modest number of blocks, not a bug.)")

    # --- DSR demonstration on one of the noise realizations above ---
    trial_sharpes_noise = _sharpe(noise_returns.to_numpy(), axis=0)
    best_idx = int(np.argmax(trial_sharpes_noise))
    dsr_result = deflated_sharpe_ratio(trial_sharpes_noise[best_idx], trial_sharpes_noise, T_noise)
    print(f"\nBest-of-{N_noise} pure-noise Sharpe: {trial_sharpes_noise[best_idx]:.3f} "
          f"(naive in-sample 'winner') -> DSR = {dsr_result['dsr']:.1%}")
    print("(A low DSR here would correctly flag that this 'winning' Sharpe is well explained by "
          "chance alone across this many zero-skill trials -- exactly the failure mode DSR exists to catch.)")
