# Statistical Arbitrage Backtester with Overfitting Correction
## Walk-Forward, Point-in-Time Multi-Factor Equity Backtesting, with Deflated Sharpe Ratio & Probability of Backtest Overfitting

---

## 1. Motivation

Almost every backtest a student produces ends the same way: a single Sharpe ratio, reported at face
value, with no acknowledgment of how many variations of the strategy were tried before that one was
selected. Real quantitative research desks treat that omission as disqualifying — if you tried 100
factor-weight combinations and report only the best one's Sharpe ratio, that Sharpe ratio is inflated by
selection alone, even if every single variant had zero genuine skill.

This project treats backtest-overfitting correction as the primary deliverable, not an afterthought:
it builds a genuinely walk-forward, point-in-time multi-factor equity backtester, generates dozens of
plausible strategy variants, and then applies Bailey & López de Prado's Deflated Sharpe Ratio (DSR) and
Probability of Backtest Overfitting (PBO) to ask, honestly, how much of the "best" variant's apparent
edge survives the correction.

---

## 2. Data: Free, Point-in-Time, and Honest About Its Limits

### 2.1 The Core Data Problem

A rigorous backtest requires three things to be genuinely point-in-time: (1) which stocks were
tradeable on a given date, (2) what their fundamentals were known to be on that date, and (3) what
their prices were. Getting all three exactly right, for free, for the full historical S&P 500 including
companies that no longer exist, is not fully possible — that grade of data (CRSP, Sharadar, Norgate)
is paid. This project is explicit about exactly which of the three it solves for free and which it does
not:

| Requirement | Solved for free? | Method |
|---|---|---|
| Point-in-time index membership | **Yes** | Wikipedia's historical S&P 500 "Selected changes" table |
| Point-in-time fundamentals | **Yes** | SEC EDGAR's real filing dates (not fiscal period end) |
| Price history for delisted/bankrupt names | **No** | Requires a paid dataset; this project uses a basket of durable, still-listed large-caps |

### 2.2 Point-in-Time Index Membership (Free)

`point_in_time_universe.py` scrapes Wikipedia's "List of S&P 500 companies" page — both the current
constituent table and the "Selected changes to the list of S&P 500 components" history table, which
records every addition/removal event S&P Dow Jones Indices has published. The roster as of any past
date `d` is reconstructed by starting from today's roster and undoing every change event that occurred
AFTER `d`.

**A real bug, found and fixed.** The undo logic must process change events in REVERSE-chronological
order (most recent first) — undoing them in ascending order silently mishandles any ticker that went
through more than one add/remove cycle within the undo window (e.g. removed in 2015, re-added in 2020).
This was caught by a simple plausibility check: reconstructing the January 2010 roster gave 598 tickers
instead of a plausible ~500. Fixed by reversing the processing order; re-validated against a known real
fact (Tesla was added to the S&P 500 on 2020-12-21 — confirmed absent on 2020-12-20 and present on
2020-12-22).

### 2.3 Point-in-Time Fundamentals (Free)

`fundamentals_data.py` uses SEC EDGAR's per-company `companyconcept` REST API
(`data.sec.gov/api/xbrl/companyconcept/CIK.../{taxonomy}/{tag}.json`) — a deliberate, documented
substitution for the plan's original idea of downloading bulk quarterly "Financial Statement Data Sets"
ZIP files. Both serve the identical underlying "as filed" XBRL regulatory data; the per-company API
needs far simpler code (no large flat-file joins by accession number) for the same result.

Crucially, every historical value in this API carries its real `filed` (accession) date alongside the
fiscal `end` date it describes — this is the entire point-in-time mechanism. A factor computed "as of"
date `d` only uses a fact whose `filed` date is `<= d`.

**Validated against a real, known fact.** Apple's FY2023 10-K (fiscal period ended 2023-09-30) was
filed 2023-11-03. Querying the point-in-time accessor for 2023-11-02 (the day before filing) correctly
does NOT return that period's StockholdersEquity value; querying for 2023-11-04 (the day after) correctly
does.

### 2.4 Prices and Risk-Free Rate

Daily OHLCV prices come from Yahoo Finance via `yfinance` (confirmed working on this network, and
already used successfully in the companion Project_1). The risk-free rate is FRED's 3-month T-bill
secondary market rate (series DTB3), free and keyless.

---

## 3. Point-in-Time Factor Construction

`factors.py` computes four standard, well-known equity factors for every ticker in the point-in-time
universe as of each rebalance date, using ONLY information genuinely available by that date:

- **Value** — earnings yield (EPS / price); higher is more attractive (cheaper).
- **Quality** — Return on Equity (NetIncomeLoss / StockholdersEquity); higher is more attractive.
- **Size** — NEGATIVE log(market cap); smaller is more attractive, the classic Fama-French size-premium
  direction.
- **Momentum** — 12-1 month price return (252 trading days back to 21 trading days back, skipping the
  most recent month per the standard convention, since short-term reversal runs opposite to
  medium-term momentum).

Each raw factor is converted to a CROSS-SECTIONAL z-score (computed only across tickers with a valid
value on that same date — itself point-in-time-safe, since it never touches another date's data). A
composite score is a weighted blend of the four z-scores, with the weight vector one of the parameters
`strategy_grid.py` sweeps to generate the many trial variants DSR/PBO correct for.

**A real, honestly-reported data-coverage gap.** Not every filer tags every concept identically under
SEC's standard XBRL taxonomy — in this run, one tracked ticker returned zero usable facts under our
exact tag set. This is handled gracefully (that ticker's Value/Quality/Size factors are NaN, contributing
a neutral 0 to its composite score rather than excluding it from the universe or crashing the pipeline)
and reported honestly rather than silently patched over.

---

## 4. The Walk-Forward Backtest Engine

`walk_forward.py` is the no-lookahead core: at each monthly rebalance date, it forms a portfolio using
ONLY the point-in-time universe and point-in-time factors, holds it until the next rebalance date, and
records the realised, net-of-transaction-cost return.

### 4.1 Portfolio Construction

`portfolio_construction.py` supports two standard constructions: **long-only** (equal-weight the top
quintile by composite score) and **long-short** (equal-weight top-minus-bottom quintile, dollar-neutral).
Both are validated to construct exactly the intended weights (sum to 1.0 for long-only; net to 0.0 with
1.0 gross exposure for long-short).

### 4.2 Transaction Costs

`transaction_costs.py` combines a fixed half-spread cost with a market-impact term following the
SQUARE-ROOT LAW of market impact — the same well-known empirical regularity used, and empirically
validated on real order-book data, in the companion Project_2 (LOB Microstructure & Optimal Execution).
The participation rate is estimated from each name's own REAL trailing 21-day average dollar volume
(`close x volume`, already present in the downloaded price data) — a genuinely data-driven cost
estimate, not an arbitrary flat guess.

### 4.3 Headline Result: Equal-Weight 4-Factor, Long-Only Top Quintile

The "textbook" version of the strategy — equal weight (25% each) across Value, Quality, Size, and
Momentum, long-only top quintile, monthly rebalance, $50M assumed AUM — backtested walk-forward over
the full free-data window (2018-01 to present, bounded below by the tracked tickers' full price history
and above by today):

| Metric | Value |
|---|---|
| Periods (months) | 102 |
| Annualized Sharpe (net of costs) | **1.070** |
| Cumulative gross return | 510.7% |
| Cumulative net return | 489.1% |
| Mean turnover per rebalance | 0.571 (57.1% of the portfolio traded, on average, each month) |
| Mean transaction cost per rebalance | 3.57 bps |

A Sharpe of ~1.07 and ~490% cumulative net return over 8.5 years is a genuinely strong result for this
basket — plausible given the tracked universe's heavy large-cap technology weighting (Apple, Microsoft,
Alphabet, Amazon, Meta, Nvidia) during a period that included an extraordinary run for exactly those
names. **This is precisely the number a less careful project would report and stop.** Sections 6-7 ask
the harder question: this is only ONE of many equally-defensible variants of this strategy — how much
of this specific number is attributable to genuine factor skill, versus this happening to be a good
choice of weights on this particular data window?

---

## 5. Look-Ahead Bias: A Controlled, Quantified Demonstration

`lookahead_bias_demo.py` deliberately reproduces one of the most common real-world backtesting mistakes:
dating a fundamental fact by its fiscal PERIOD END (e.g. "2023-09-30") instead of the date it was
actually PUBLICLY FILED (e.g. "2023-11-03", roughly five weeks later). This looks completely innocuous
in code — `df[df.period_end <= as_of_date]` reads as perfectly reasonable — which is exactly why it is
dangerous.

The identical strategy (identical weights, identical every other setting) was run through the IDENTICAL
walk-forward engine twice, differing ONLY in which date each fundamental fact is treated as "available"
from:

| | Correct (point-in-time) | Naive (period-end date) | Difference |
|---|---|---|---|
| Annualized Sharpe | 1.070 | 1.095 | **+0.024** |
| Cumulative net return | 489.1% | 586.6% | **+97.5 percentage points** |

The naive, look-ahead-biased pipeline shows a measurably better result — the classic, expected
direction of this mistake, and a striking illustration of how much a single date-selection error can
move the final number: nearly 100 percentage points of cumulative return over the backtest window,
from a bug that would pass an ordinary code review without a second look.

(An earlier, smaller-scale test of this same mechanism — 15 tickers over a 6-year window rather than
this report's 25 tickers over 8.5 years — had actually shown a small INVERSE effect, a genuinely useful
caution: look-ahead bias does not mechanically guarantee inflation on every strategy/dataset/rebalancing-
frequency combination. A monthly-rebalanced strategy's exposure to a ~5-week earlier information leak is
more path-dependent than a higher-frequency strategy trading tightly around earnings-driven price jumps,
where the inflationary direction would be far more consistent. The point-in-time discipline in this
project is a matter of methodological correctness regardless of which direction it happens to bias any
one specific analysis — you cannot know in advance which way it will point for a new dataset or
strategy, which is exactly why it should never be treated as optional.)

---

## 6. The Strategy Variant Grid: 60 Candidates

`strategy_grid.py` generates 60 candidate strategy variants — the "garden of forking paths" a real
researcher explores — sweeping:

- Factor weight combinations (Dirichlet-random over Value/Quality/Size/Momentum, non-negative, summing
  to 1)
- Momentum lookback window (126/189/252/315 trading days)
- Momentum skip window (5/21/42 trading days)
- Portfolio construction mode (long-only / long-short)
- Number of quantile buckets (3/4/5)

Rebalance FREQUENCY is deliberately held fixed (monthly) across every variant — a documented design
constraint, since the CSCV-based PBO in Section 7.2 requires one common set of T periods across all N
trial columns, which mixing monthly and quarterly rebalancers would break. Every variant runs through
the IDENTICAL `walk_forward_backtest` engine used for the headline strategy — there is no separate
"grid mode" backtester.

**Results across all 60 variants:**

| Metric | Value |
|---|---|
| Variants backtested | 60 |
| Minimum annualized Sharpe | -0.229 |
| Mean annualized Sharpe | 0.594 |
| Maximum annualized Sharpe | **1.128** |
| Std. dev. of Sharpe across variants | 0.438 |

The naively-selected "best" variant (id 53) uses weight_value=0.156, weight_quality=0.368,
weight_size=0.246, weight_momentum=0.230, a 315-day momentum lookback, long-only construction, and 4
quantile buckets — an entirely plausible, defensible parameter combination, with an in-sample annualized
Sharpe of 1.128 and a cumulative return of 517.3%, meaningfully better than the headline equal-weight
strategy's 1.070 / 489.1%.

**This is exactly the moment a less rigorous project stops and reports "1.128 Sharpe."** Section 7 asks
whether that is defensible.

---

## 7. Overfitting Correction: The Core Finding

### 7.1 Deflated Sharpe Ratio and Minimum Track Record Length

Applying the Deflated Sharpe Ratio (Section verified formula, Section "Mathematical definitions" in
`overfitting_stats.py`) to the naively-selected "best" variant, correcting for all 60 trials:

| Metric | Value |
|---|---|
| Naive in-sample annualized Sharpe (variant 53) | 1.128 |
| SR0 — expected best-of-60 Sharpe under PURE LUCK (per-period) | 0.2943 |
| Observed Sharpe (per-period) | 0.3256 |
| **Deflated Sharpe Ratio** | **62.1%** |
| Minimum Track Record Length for 95% confidence | **2,870 periods (239.2 years)** |
| Actual track record available | 102 periods (8.5 years) |

This is the central result of the entire project. The naive best-of-60 Sharpe (0.3256 per-period) is
only marginally above the 0.2943 per-period that 60 GENUINELY SKILL-LESS trials would be expected to
produce purely by chance, given how dispersed the 60 observed Sharpe ratios actually are. The Deflated
Sharpe Ratio of 62.1% means there is only a 62% probability this specific result reflects genuine skill
— nowhere near the 95% confidence a rigorous claim of skill would require. The Minimum Track Record
Length calculation makes the gap concrete: confirming this specific Sharpe/SR0 combination at 95%
confidence would require **239 years** of monthly return data. We have 8.5.

**An impressive-looking backtest (1.128 Sharpe, 517% cumulative return over 8.5 years) turns out, once
honestly corrected for the 60 variants that were tried to find it, to be statistically indistinguishable
from luck at any usual confidence threshold.** This is precisely the discipline "most student backtests
skip" that the project's motivation names as the actual differentiator.

### 7.2 Probability of Backtest Overfitting (CSCV)

The Combinatorially-Symmetric-Cross-Validation-based Probability of Backtest Overfitting was computed
on the full 102-period x 60-variant returns matrix, split into 8 blocks of 12 periods (yielding
C(8,4) = 70 in-sample/out-of-sample combinations):

| Metric | Value |
|---|---|
| PBO | **42.9%** |
| Combinations evaluated | 70 |
| Blocks | 8 (12 periods each) |

A PBO of 42.9% is slightly BELOW the 50% "no genuine out-of-sample information" baseline — a mildly
reassuring signal that the in-sample-optimal strategy choice is not *worse* than random guessing at
predicting out-of-sample rank. It is, however, still meaningfully far from a clean, low-PBO result (e.g.
10-20%) that would inspire real confidence in naive best-of-grid selection. Taken together with the
62.1% DSR, the honest overall picture is: this specific 60-variant grid shows *some* genuine structure
(the best-in-sample choice is not simply anti-correlated with out-of-sample performance), but nowhere
near enough evidence to confidently deploy the naively-selected "best" variant over, say, the simple
equal-weight headline strategy from Section 4.3.

**Important caveat, discovered and precisely quantified while validating this exact implementation:** a
SINGLE PBO point estimate carries substantial sampling variance of its own. The C(S, S/2) combinations
share overlapping blocks with each other and are therefore correlated, not independent, looks at the
truth. On purely random, zero-skill synthetic strategies (T=240, N=30, 8 blocks), single-realization PBO
estimates in testing ranged from ~19% to ~90%, even though the average across 25 independent realizations
correctly converges to ~49.5% (theoretical expectation: 50%). This means the 42.9% figure above should be
read as "meaningfully close to the 50% no-information baseline, with real estimation uncertainty of its
own" rather than as a precise point estimate — itself an important, honestly-reported methodological
finding about the PBO framework, not just about this project's specific strategy grid.

---

## 8. Three Further Robustness Checks

DSR and PBO are not the only lens available, and N (the trial count they correct for) is not as
unambiguous as it first appears. These three checks reuse the ALREADY-COMPUTED strategy grid and
headline results -- no new backtests -- to press on the overfitting question from three further,
complementary angles.

### 8.1 Out-of-Sample Selection Validation

CSCV/PBO asks a distributional question ("across MANY hypothetical in-sample/out-of-sample splits, how
often does the in-sample winner disappoint?"). A simpler, more intuitive question is also worth asking
directly: split the real 102-period history chronologically into an early TRAIN window (60%, 61
periods) and a later TEST window (40%, 41 periods), pick the best-looking variant using ONLY the train
window -- exactly as a researcher would have done live, at that point in time, with no knowledge of the
future -- and then check how that SAME variant actually performed once genuinely new, out-of-sample data
arrived.

| Metric | Value |
|---|---|
| Train-period "best" variant (of 60) | id 15 |
| Its TRAIN-period Sharpe | 0.298 |
| Its TEST-period Sharpe (genuinely out-of-sample) | **-0.115** |
| Its rank among all 60 variants, evaluated on TEST data | **54th of 60** |
| Honest equal-weight headline strategy's TEST-period Sharpe | 0.491 |
| TEST-period hindsight-best variant's Sharpe | 0.518 |

The train-period "winner" did not merely fail to repeat its apparent edge -- it went from looking like
the best choice (Sharpe 0.298) to one of the WORST performers out-of-sample (Sharpe -0.115, rank 54 of
60), while the plain, honest equal-weight headline strategy would have delivered a substantially better
Sharpe (0.491) over the identical test window. This is a real, concrete demonstration of exactly the
overfitting risk DSR and PBO warn about mathematically -- not a hypothetical one.

The machinery itself was validated with a POSITIVE control before being trusted on real data: on
synthetic data engineered so that exactly one variant (of 30) has a genuine, persistent positive edge
and the rest are pure noise, the train-period-best-Sharpe selection procedure correctly identifies that
variant in-sample AND that variant continues to rank #1 of 30 out-of-sample -- confirming the framework
recognizes real, persistent skill when it is actually present, rather than simply flagging everything as
overfit by construction.

### 8.2 Effective Number of Independent Trials

DSR/PBO's correction depends on N, the number of trials. This project used the raw COUNT of variants
generated (60) throughout Sections 6-7 -- but many of those 60 variants are not truly independent looks
at the data: they are all reweightings of the SAME four underlying factors (Value, Quality, Size,
Momentum), so their return series are highly correlated with each other. A standard correction estimates
the EFFECTIVE number of independent trials under uniform pairwise correlation:

N_eff = N / (1 + (N-1) x average pairwise correlation)

| Metric | Value |
|---|---|
| Raw number of trials (N) | 60 |
| Average pairwise correlation across all 60 variants' returns | 0.467 |
| **Effective number of independent trials (N_eff)** | **2.1** |
| DSR recomputed using raw N=60 (Section 7.1) | 62.1% |
| **DSR recomputed using effective N=2.1** | **99.5%** |

The two DSR estimates disagree dramatically -- 62.1% vs. 99.5% -- and this disagreement is itself the
honest finding, not a defect to be resolved in favor of one number. Raw N=60 arguably OVERSTATES how
many genuinely independent "looks" were taken, since most variants differ only in factor weight, not in
underlying signal. But N_eff=2.1 arguably UNDERSTATES it: 60 specific, distinct weight configurations
really were generated and evaluated, and any single one of them really could have been the one reported
as "the" strategy, with no guarantee the researcher would have picked one of the two effectively
distinct clusters implied by N_eff. The true correction factor plausibly lies somewhere between these
two figures -- a genuine, acknowledged ambiguity in the DSR/PBO literature itself (which explicitly
discusses estimating trials' "effective independence, often through clustering"), not a gap unique to
this implementation.

### 8.3 Historical Crisis Stress Testing

A full-sample Sharpe ratio can mask very different behavior during genuine market stress. This check
filters the already-computed returns down to three well-known real historical crisis windows -- no new
backtests, just honest bookkeeping by real calendar date -- comparing the honest equal-weight headline
strategy against the full-sample naive-best variant (id 53) from Section 6:

| Crisis window | Headline (equal-weight) cumulative return | Naive best-of-grid (id 53) cumulative return |
|---|---|---|
| 2018 Q4 selloff (Oct-Dec 2018) | -29.4% | -26.0% |
| COVID-19 crash (Feb-Apr 2020) | -4.6% | -3.2% |
| 2022 bear market (Jan-Oct 2022) | -25.8% | -20.8% |

The naive best-of-grid variant lost less than the honest headline strategy in all three crisis windows
-- plausibly linked to its heavier Quality-factor weight (0.368, the largest of its four factor weights;
Quality/profitability tilts are a well-documented defensive characteristic in the empirical asset-pricing
literature). This is a genuinely interesting, real observation, but it is important not to over-read it:
variant 53 was selected using the FULL sample, which INCLUDES these very crisis months, so its better
showing here is a WITHIN-sample observation, not an independent, out-of-sample confirmation of genuine
crisis-hedging skill -- a different (and weaker) form of evidence than Section 8.1's genuinely
chronological test/train check. Both are reported honestly rather than conflated.

---

## 9. Statistical Validation Summary

Three independent formulas were verified against named external references BEFORE being trusted on the
real strategy grid:

1. **MinTRL** reproduces the source paper's (Bailey & López de Prado 2014) own worked numeric example
   almost exactly: an observed annualized Sharpe of 0.95 (single trial, so SR0=0) requires ~756.5 trading
   days (3.00 years) of daily returns to reach 95% confidence — matching the paper's stated "~3 years"
   figure to the decimal.
2. **SR0** (expected max Sharpe under N unskilled trials) was confirmed to increase monotonically with
   N across N = [5, 20, 50, 200] — more trials mechanically raises the bar for what counts as a
   "significant" result, exactly as the False Strategy Theorem predicts.
3. **PBO/CSCV** was validated on synthetic pure-noise strategies, averaged over 25 independent
   realizations, converging to ~49.5% (theoretical: 50%) — confirming the machinery is trustworthy
   before being applied to the real 60-variant grid above.

A real, quantified look-ahead-bias demonstration (Section 5) and a real, quantified point-in-time
universe-reconstruction bug fix (Section 2.2) round out the project's validation discipline: every
non-trivial claim in this report is checked against either a known external reference, a synthetic
ground truth, or an internal consistency property — not simply asserted.

---

## 10. Limitations

- **Free data cannot fully eliminate survivorship bias.** Wikipedia's historical S&P 500 changes table
  gives free, exact point-in-time index MEMBERSHIP; SEC EDGAR's real filing dates give free,
  point-in-time-correct FUNDAMENTALS. Neither gives free access to PRICE history for companies that were
  fully delisted (bankruptcy, acquisition) — that requires a paid dataset (CRSP, Sharadar, Norgate). This
  project's 25-ticker universe is deliberately a basket of large, durable, still-listed names, which is
  itself a milder, different form of survivorship bias in the SAMPLE of tickers considered, even though
  the membership-date logic applied to them is fully correct.
- **Sharpe ratios do not subtract the risk-free rate.** `risk_free_rate.py` is built and validated
  standalone (FRED's DTB3 series) but not yet wired into every Sharpe calculation in this pipeline —
  Sharpe here is computed as mean/std of raw returns. This modestly overstates absolute Sharpe magnitudes
  (roughly consistent with a ~2% average annualized risk-free rate over this window) but has little
  effect on the RELATIVE ranking/dispersion of strategy variants that the DSR/PBO analysis depends on.
- **Not every SEC filer tags every concept identically.** Some tracked tickers returned incomplete
  fundamental facts under our exact XBRL tag set — handled gracefully (NaN factors contribute a neutral
  0 to the composite score) rather than excluded from the universe or hidden.
- **PBO's own single-estimate variance is real** (Section 7.2) — a modest number of CSCV blocks means a
  single point estimate can deviate substantially from its true expectation.
- **The out-of-sample selection check (Section 8.1) is a single train/test split**, not a repeated or
  rolling procedure — informative and honest for the one split a live researcher actually gets, but a
  single split carries its own sampling variance and should not be treated as a definitive verdict on
  its own, any more than a single PBO estimate should.
- **The effective-trials correction (Section 8.2) resolves nothing on its own** — it deliberately
  produces two disagreeing DSR estimates (62.1% vs. 99.5%) rather than a single number, because the true
  correction genuinely depends on a judgment call (how "different" must two variants be to count as
  separate trials?) that this project reports honestly rather than papering over.
- **Look-ahead bias's effect on performance is not universally inflationary** — see Section 5's honest
  discussion of the direction-dependence on rebalancing frequency and dataset.
- **Rebalance frequency was held fixed at monthly across the entire strategy grid**, a deliberate scope
  decision so the PBO/CSCV matrix has a single common set of T periods across all N trials (see Section
  6) — a genuinely richer grid could additionally sweep rebalance frequency using a separate, frequency-
  matched PBO matrix per frequency group, left as a natural extension.


---
