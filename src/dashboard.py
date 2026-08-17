"""
dashboard.py
------------
Interactive analytics product for the Statistical Arbitrage Backtester
with Overfitting Correction project. Mirrors the house style established
by the companion Project_1/Project_2 dashboards: every tab surfaces
results with interactive Plotly charts, heavy computation is cached, and
the whole story -- from point-in-time data through the headline strategy
to the overfitting-correction reality check -- is explorable end to end.

Tabs
----
1. Overview               — headline pipeline picture, key numbers at a glance
2. Data Pipeline           — point-in-time universe construction, data coverage
3. Factor Construction     — interactive Value/Quality/Size/Momentum explorer
4. Walk-Forward Backtest   — headline strategy equity curve, turnover, cost
5. Look-Ahead Bias Demo    — correct vs. naive fundamentals dating, quantified
6. Strategy Grid Explorer  — the "garden of forking paths," Sharpe dispersion
7. Deflated Sharpe Ratio   — the core statistical correction, interactive
8. Backtest Overfitting    — CSCV/PBO logit distribution and interpretation
9. OOS Selection Check     — chronological train/test: did the "winner" keep winning?
10. Effective Trials       — correlation-adjusted trial count and its effect on DSR
11. Crisis Stress Test     — real historical crisis-window performance
12. Methodology & Notes    — assumptions, limitations, engineering notes

Run with:
    streamlit run src/dashboard.py
"""

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

sys.path.insert(0, os.path.dirname(__file__))
ROOT_DIR = os.path.join(os.path.dirname(__file__), "..")

from point_in_time_universe import fetch_and_cache_wikipedia_tables, get_universe
from price_data import load_or_download_prices
from fundamentals_data import load_cik_ticker_map, build_fundamentals_panel, build_fundamentals_index
from factors import build_price_index, compute_raw_factors, zscore_cross_section, composite_score
from walk_forward import generate_rebalance_dates, walk_forward_backtest, annualized_sharpe
from strategy_grid import generate_variant_grid, run_strategy_grid
from overfitting_stats import (expected_max_sharpe, deflated_sharpe_ratio, minimum_track_record_length,
                                probability_of_backtest_overfitting, effective_number_of_trials, _sharpe)
from lookahead_bias_demo import build_naive_fundamentals_index, compare_correct_vs_naive
from oos_selection_validation import out_of_sample_selection_validation
from stress_testing import run_stress_scenarios, CRISIS_WINDOWS
from run_experiment import TICKERS, START_DATE, END_DATE, N_VARIANTS, N_SPLITS_PBO, HEADLINE_WEIGHTS

# ══════════════════════════════════════════════════════════════════════════
# Page, theme, and constants
# ══════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Statistical Arbitrage Backtester with Overfitting Correction",
    page_icon="\U0001F4C9",
    layout="wide",
    initial_sidebar_state="collapsed",
)
pio.templates.default = "plotly_white"

COLOR = {"correct": "#59A14F", "naive": "#E15759", "value": "#4E79A7", "quality": "#F28E2B",
         "size": "#76B7B2", "momentum": "#E15759", "gross": "#4E79A7", "net": "#59A14F"}

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
      div[data-testid="stMetric"] {
          background: #F7F9FC; border: 1px solid #E3E8F0; border-radius: 10px;
          padding: 0.7rem 0.9rem 0.4rem 0.9rem;
      }
      div[data-testid="stMetricValue"] {font-size: 1.5rem;}
      .stTabs [data-baseweb="tab"] {padding: 8px 16px; border-radius: 8px 8px 0 0; font-weight: 600;}
      .banner {
          padding: 1.5rem 1.9rem; border-radius: 14px; margin-bottom: 1.1rem;
          background: linear-gradient(100deg, #1B2A41 0%, #234E70 55%, #2E7D89 100%);
          color: white;
      }
      .banner h1 {margin:0; font-size: 1.75rem;}
      .banner p {margin: 0.35rem 0 0 0; font-size: 1.0rem; opacity: 0.92; max-width: 970px;}
      .pill {
          display:inline-block; padding: 2px 10px; margin-right: 6px; border-radius: 999px;
          background: rgba(255,255,255,0.14); font-size: 0.78rem; font-weight: 600;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="banner">
      <span class="pill">Point-in-time S&amp;P 500 universe (free)</span>
      <span class="pill">SEC EDGAR filing-date-correct fundamentals</span>
      <span class="pill">Walk-forward, no-lookahead backtesting</span>
      <span class="pill">Realistic, volume-aware transaction costs</span>
      <span class="pill">Deflated Sharpe Ratio &amp; Probability of Backtest Overfitting</span>
      <h1>Statistical Arbitrage Backtester with Overfitting Correction</h1>
      <p>Most backtests report a single Sharpe ratio and stop. This project builds a genuinely
      point-in-time, walk-forward multi-factor equity backtester -- free of index-membership and
      fundamentals look-ahead bias -- and then asks the harder question almost nobody asks:
      after trying many candidate strategies, how much of the "best" one's apparent skill is just
      selection bias? The Deflated Sharpe Ratio and Probability of Backtest Overfitting
      (Bailey &amp; Lopez de Prado) answer that directly, with real numbers.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════
# Cached data loading & analytics
# ══════════════════════════════════════════════════════════════════════════


@st.cache_data(show_spinner="Loading point-in-time S&P 500 universe...")
def get_universe_data():
    return fetch_and_cache_wikipedia_tables()


@st.cache_data(show_spinner="Loading price data...")
def get_prices():
    return load_or_download_prices(TICKERS, start="2015-01-01")


@st.cache_data(show_spinner="Loading SEC EDGAR fundamentals...")
def get_fundamentals():
    cik_map = load_cik_ticker_map()
    panel = build_fundamentals_panel(TICKERS, cik_map)
    return panel


@st.cache_data(show_spinner="Building rebalance calendar...")
def get_calendar(_price_index, start, end):
    rebalance_dates = generate_rebalance_dates(_price_index, start, end, freq="M")
    constituents, changes = get_universe_data()
    universe_calendar = {d: (get_universe(d, constituents, changes) & set(TICKERS)) for d in rebalance_dates}
    return rebalance_dates, universe_calendar


@st.cache_data(show_spinner="Running the headline walk-forward backtest...")
def get_headline_backtest(_price_index, _fundamentals_index, _rebalance_dates, _universe_calendar,
                           weights_tuple, mode, n_quantiles):
    """Loads the pre-computed CSV for the exact default configuration (long_only, 5 quantiles,
    equal-weight); recomputes live only for other interactively-chosen configurations."""
    weights = dict(weights_tuple)
    default_path = os.path.join(ROOT_DIR, "results", "tables", "headline_strategy_returns.csv")
    if mode == "long_only" and n_quantiles == 5 and os.path.exists(default_path):
        return pd.read_csv(default_path, parse_dates=["date", "next_date"])
    return walk_forward_backtest(_rebalance_dates, _universe_calendar, _price_index, _fundamentals_index,
                                  weights, mode=mode, n_quantiles=n_quantiles)


@st.cache_data(show_spinner="Loading the look-ahead bias comparison...")
def get_lookahead_comparison(_price_index, _fundamentals_index, _naive_fundamentals_index,
                              _rebalance_dates, _universe_calendar, weights_tuple):
    """Loads pre-computed results from `run_experiment.py`'s Step 3 if available (this
    configuration never changes interactively), avoiding two full backtests on cold start."""
    correct_path = os.path.join(ROOT_DIR, "results", "tables", "lookahead_correct_returns.csv")
    naive_path = os.path.join(ROOT_DIR, "results", "tables", "lookahead_naive_returns.csv")
    summary_path = os.path.join(ROOT_DIR, "results", "tables", "lookahead_bias_comparison.csv")
    if os.path.exists(correct_path) and os.path.exists(naive_path) and os.path.exists(summary_path):
        correct_result = pd.read_csv(correct_path, parse_dates=["date", "next_date"])
        naive_result = pd.read_csv(naive_path, parse_dates=["date", "next_date"])
        summary = pd.read_csv(summary_path, index_col=0)["0"]
        return {
            "correct_result": correct_result, "naive_result": naive_result,
            "correct_sharpe": summary["correct_sharpe"], "naive_sharpe": summary["naive_sharpe"],
            "correct_cum_return": summary["correct_cum_return"], "naive_cum_return": summary["naive_cum_return"],
            "sharpe_inflation": summary["sharpe_inflation"], "cum_return_inflation": summary["cum_return_inflation"],
        }

    weights = dict(weights_tuple)
    return compare_correct_vs_naive(_rebalance_dates, _universe_calendar, _price_index,
                                     _fundamentals_index, _naive_fundamentals_index, weights,
                                     mode="long_only", n_quantiles=5)


@st.cache_data(show_spinner="Loading the strategy variant grid...")
def get_strategy_grid(_price_index, _fundamentals_index, _rebalance_dates, _universe_calendar,
                       n_variants, seed):
    """
    Loads the strategy grid's results from `results/tables/` (saved by
    `run_experiment.py`) if available, rather than recomputing all 60
    variants live -- a fresh Streamlit process has an empty cache, so
    live recomputation would repeat run_experiment.py's ~24-minute Step 4
    on every dashboard cold start. Falls back to live computation only if
    the pre-computed tables aren't present yet (e.g. before the first
    `run_experiment.py` run), keeping the module usable standalone.
    """
    returns_matrix_path = os.path.join(ROOT_DIR, "results", "tables", "strategy_grid_returns_matrix.csv")
    summary_path = os.path.join(ROOT_DIR, "results", "tables", "strategy_grid_summary.csv")
    if os.path.exists(returns_matrix_path) and os.path.exists(summary_path):
        returns_matrix = pd.read_csv(returns_matrix_path, index_col=0, parse_dates=True)
        returns_matrix.columns = returns_matrix.columns.astype(int)
        summary = pd.read_csv(summary_path)
        return returns_matrix, summary

    variants = generate_variant_grid(n_variants=n_variants, seed=seed)
    returns_matrix, summary = run_strategy_grid(variants, _rebalance_dates, _universe_calendar,
                                                 _price_index, _fundamentals_index, verbose=False)
    return returns_matrix, summary


def fmt(x, decimals=3):
    try:
        return f"{x:,.{decimals}f}"
    except Exception:
        return str(x)


# Preload core data (cached, so cheap on rerun)
constituents, changes = get_universe_data()
prices = get_prices()
price_index = build_price_index(prices)
fundamentals_panel = get_fundamentals()
fundamentals_index = build_fundamentals_index(fundamentals_panel)
naive_fundamentals_index = build_naive_fundamentals_index(fundamentals_panel)
rebalance_dates, universe_calendar = get_calendar(price_index, START_DATE, END_DATE)

# ══════════════════════════════════════════════════════════════════════════
# Tabs
# ══════════════════════════════════════════════════════════════════════════

tab_overview, tab_pipeline, tab_factors, tab_backtest, tab_lookahead, \
    tab_grid, tab_dsr, tab_pbo, tab_oos, tab_efftrials, tab_stress, tab_notes = st.tabs([
        "\U0001F3E0  Overview", "\U0001F4E1  Data Pipeline", "\U0001F52C  Factor Construction",
        "\U0001F4CA  Walk-Forward Backtest", "\u23F0  Look-Ahead Bias Demo",
        "\U0001F333  Strategy Grid Explorer", "\U0001F4C9  Deflated Sharpe Ratio",
        "\u26A0\uFE0F  Backtest Overfitting", "\U0001F52E  OOS Selection Check",
        "\U0001F517  Effective Trials", "\U0001F4C9  Crisis Stress Test", "\U0001F4C4  Methodology & Notes",
    ])

# ─────────────────────────────────────────────────────────────────────────
# TAB 1 — Overview
# ─────────────────────────────────────────────────────────────────────────
with tab_overview:
    st.markdown("#### The pipeline, in one picture")
    steps = [
        ("1. Point-in-time data", "S&P 500 membership reconstructed from Wikipedia's historical changes table; SEC EDGAR fundamentals dated by real FILING date, not fiscal period end"),
        ("2. Walk-forward backtest", "At each monthly rebalance, forms a portfolio using ONLY information genuinely available by that date, holds to the next rebalance, nets out realistic transaction costs"),
        ("3. Many candidate variants", "Sweeps factor weights, momentum windows, and portfolio construction across dozens of plausible strategies -- the 'garden of forking paths' a real researcher explores"),
        ("4. Overfitting correction", "Deflated Sharpe Ratio and Probability of Backtest Overfitting ask: after trying this many variants, does the 'best' one actually reflect skill?"),
    ]
    for col, (title, desc) in zip(st.columns(4), steps):
        col.info(f"**{title}**\n\n{desc}")

    st.markdown("#### Universe & data coverage")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tickers tracked", f"{len(TICKERS)}")
    c2.metric("S&P 500 historical changes", f"{len(changes):,}", f"since {changes['date'].min().year}")
    c3.metric("Rebalance dates", f"{len(rebalance_dates)}")
    c4.metric("Backtest window", f"{START_DATE[:4]}\u2013{END_DATE[:4]}")

    st.markdown("#### Headline finding")
    headline = get_headline_backtest(price_index, fundamentals_index, rebalance_dates, universe_calendar,
                                      tuple(HEADLINE_WEIGHTS.items()), "long_only", 5)
    if not headline.empty:
        sharpe = annualized_sharpe(headline["net_return"])
        cum_net = float((1 + headline["net_return"]).prod() - 1)
        m1, m2, m3 = st.columns(3)
        m1.metric("Headline strategy Sharpe (net)", fmt(sharpe, 3))
        m2.metric("Cumulative net return", f"{cum_net:.1%}")
        m3.metric("Mean transaction cost / rebalance", f"{headline['cost_bps'].mean():.2f} bps")
    st.info(
        "This is only the equal-weight, textbook version of the strategy. The **Strategy Grid Explorer** "
        "and **Deflated Sharpe Ratio** tabs show what happens once you honestly account for having tried "
        "many variants and picked the best one -- the actual point of this project."
    )

# ─────────────────────────────────────────────────────────────────────────
# TAB 2 — Data Pipeline
# ─────────────────────────────────────────────────────────────────────────
with tab_pipeline:
    st.markdown("#### Point-in-time S&P 500 universe reconstruction")
    st.caption(
        "A backtest that simply applies TODAY's S&P 500 list to the entire history is survivorship "
        "biased -- it 'knows' which companies turned out to still be large and successful enough to "
        "remain in the index today. This universe is reconstructed by undoing every historical "
        "addition/removal event (scraped from Wikipedia), so each rebalance date only trades tickers "
        "that were GENUINELY index members on that date."
    )
    universe_sizes = pd.DataFrame([{"date": d, "universe_size": len(u)} for d, u in universe_calendar.items()])
    fig_universe = go.Figure()
    fig_universe.add_trace(go.Scatter(x=universe_sizes["date"], y=universe_sizes["universe_size"],
                                       mode="lines+markers", line=dict(color="#234E70")))
    fig_universe.update_layout(height=320, xaxis_title="Rebalance date",
                                yaxis_title=f"Point-in-time universe size (of our {len(TICKERS)}-ticker basket)")
    st.plotly_chart(fig_universe, width='stretch')
    st.caption(
        f"Every one of our {len(TICKERS)} tracked tickers has been a genuine S&P 500 member for "
        f"essentially this whole window (large, long-established companies) -- the point-in-time "
        f"membership machinery matters more for a wider universe including names that joined/left more "
        f"recently; it is validated independently in `point_in_time_universe.py`'s own test suite "
        f"(e.g. confirms Tesla is correctly absent/present exactly bracketing its real 2020-12-21 addition)."
    )

    st.markdown("#### SEC EDGAR fundamentals coverage")
    coverage = fundamentals_panel.groupby(["ticker", "tag"]).size().unstack(fill_value=0)
    st.dataframe(coverage, width='stretch')
    zero_coverage = [t for t in TICKERS if t not in fundamentals_panel["ticker"].unique()]
    if zero_coverage:
        st.warning(
            f"**{', '.join(zero_coverage)}** returned zero fundamental facts under our exact tag set "
            f"({', '.join(sorted(fundamentals_panel['tag'].unique()) if not fundamentals_panel.empty else [])}). "
            "Not every real filer tags every concept identically -- handled gracefully (that ticker's "
            "Value/Quality/Size factors are NaN and contribute a neutral 0 to its composite score via "
            "`factors.composite_score`'s `fillna(0)`), not silently papered over or excluded from the universe."
        )

# ─────────────────────────────────────────────────────────────────────────
# TAB 3 — Factor Construction
# ─────────────────────────────────────────────────────────────────────────
with tab_factors:
    st.markdown("#### Interactive point-in-time factor explorer")
    st.caption(
        "Pick any historical rebalance date: every value shown is computed using ONLY information "
        "that was genuinely available by that date (prices up to it, and fundamentals whose real SEC "
        "filing date is on or before it)."
    )
    date_options = [d.date() for d in rebalance_dates]
    chosen_date = st.select_slider("Rebalance date", options=date_options, value=date_options[-1])
    chosen_ts = pd.Timestamp(chosen_date)

    universe = universe_calendar.get(chosen_ts, set())
    raw = compute_raw_factors(chosen_ts, universe, price_index, fundamentals_index, fundamentals_lag_days=1)
    if raw.empty:
        st.warning("No data available for this date yet.")
    else:
        zscored = zscore_cross_section(raw, ["value", "quality", "size", "momentum"])
        st.dataframe(raw.style.format(precision=4), width='stretch')

        fig_z = go.Figure()
        for factor, color in [("value", COLOR["value"]), ("quality", COLOR["quality"]),
                               ("size", COLOR["size"]), ("momentum", COLOR["momentum"])]:
            fig_z.add_trace(go.Box(y=zscored[factor], name=factor.capitalize(), marker_color=color))
        fig_z.update_layout(height=380, yaxis_title="Cross-sectional z-score",
                             title=f"Factor z-score distributions as of {chosen_date}")
        st.plotly_chart(fig_z, width='stretch')

        weight_cols = st.columns(4)
        w_value = weight_cols[0].slider("Value weight", 0.0, 1.0, 0.25, key="fw_value")
        w_quality = weight_cols[1].slider("Quality weight", 0.0, 1.0, 0.25, key="fw_quality")
        w_size = weight_cols[2].slider("Size weight", 0.0, 1.0, 0.25, key="fw_size")
        w_momentum = weight_cols[3].slider("Momentum weight", 0.0, 1.0, 0.25, key="fw_momentum")
        total_w = w_value + w_quality + w_size + w_momentum
        weights = {"value": w_value / total_w if total_w > 0 else 0, "quality": w_quality / total_w if total_w > 0 else 0,
                   "size": w_size / total_w if total_w > 0 else 0, "momentum": w_momentum / total_w if total_w > 0 else 0}
        comp = composite_score(zscored, weights)
        ranked = comp.sort_values(ascending=False).to_frame("composite_score")
        st.markdown("##### Resulting composite ranking (this date's top quintile would be the long portfolio)")
        st.dataframe(ranked.style.format(precision=4), width='stretch')

# ─────────────────────────────────────────────────────────────────────────
# TAB 4 — Walk-Forward Backtest
# ─────────────────────────────────────────────────────────────────────────
with tab_backtest:
    st.markdown("#### Headline strategy: walk-forward, net of realistic transaction costs")
    st.caption(
        "Equal-weight blend of Value, Quality, Size, and Momentum, long-only top quintile, monthly "
        "rebalance. Every period's portfolio is formed using only that date's genuinely available "
        "information, then held until the next rebalance -- this IS the walk-forward discipline."
    )
    bt1, bt2, bt3 = st.columns(3)
    mode = bt1.selectbox("Portfolio construction", ["long_only", "long_short"], key="bt_mode")
    n_quantiles = bt2.select_slider("Number of quantile buckets", options=[3, 4, 5], value=5, key="bt_nq")

    result = get_headline_backtest(price_index, fundamentals_index, rebalance_dates, universe_calendar,
                                    tuple(HEADLINE_WEIGHTS.items()), mode, n_quantiles)
    if result.empty:
        st.warning("Not enough data for this configuration yet.")
    else:
        cum_gross = (1 + result["gross_return"]).cumprod()
        cum_net = (1 + result["net_return"]).cumprod()
        fig_curve = go.Figure()
        fig_curve.add_trace(go.Scatter(x=result["next_date"], y=cum_gross, mode="lines",
                                        name="Gross (before costs)", line=dict(color=COLOR["gross"], dash="dot")))
        fig_curve.add_trace(go.Scatter(x=result["next_date"], y=cum_net, mode="lines",
                                        name="Net (after costs)", line=dict(color=COLOR["net"], width=3)))
        fig_curve.update_layout(height=420, yaxis_title="Cumulative growth of $1", xaxis_title="Date",
                                 legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig_curve, width='stretch')

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Annualized Sharpe (net)", fmt(annualized_sharpe(result["net_return"]), 3))
        m2.metric("Cumulative net return", f"{(cum_net.iloc[-1]-1):.1%}")
        m3.metric("Mean turnover / rebalance", fmt(result["turnover"].mean(), 3))
        m4.metric("Mean cost / rebalance", f"{result['cost_bps'].mean():.2f} bps")

        fig_turnover = px.bar(result, x="next_date", y="turnover", title="Turnover per rebalance",
                               color_discrete_sequence=["#234E70"], height=280)
        st.plotly_chart(fig_turnover, width='stretch')

# ─────────────────────────────────────────────────────────────────────────
# TAB 5 — Look-Ahead Bias Demo
# ─────────────────────────────────────────────────────────────────────────
with tab_lookahead:
    st.markdown("#### How much does a common look-ahead-bias mistake change the answer?")
    st.caption(
        "One of the most common real backtesting mistakes: dating a fundamental fact by its fiscal "
        "PERIOD END (e.g. '2023-09-30') instead of the date it was actually PUBLICLY FILED "
        "(e.g. '2023-11-03', ~5 weeks later). It looks completely innocuous in code. This tab runs the "
        "IDENTICAL strategy through the IDENTICAL engine twice -- once correctly, once with this exact bug."
    )
    comparison = get_lookahead_comparison(price_index, fundamentals_index, naive_fundamentals_index,
                                          rebalance_dates, universe_calendar, tuple(HEADLINE_WEIGHTS.items()))

    c1, c2 = st.columns(2)
    c1.metric("Correct (point-in-time) Sharpe", fmt(comparison["correct_sharpe"], 3))
    c2.metric("Naive (look-ahead-biased) Sharpe", fmt(comparison["naive_sharpe"], 3),
              f"{comparison['sharpe_inflation']:+.3f}")

    correct_curve = (1 + comparison["correct_result"]["net_return"]).cumprod()
    naive_curve = (1 + comparison["naive_result"]["net_return"]).cumprod()
    fig_la = go.Figure()
    fig_la.add_trace(go.Scatter(x=comparison["correct_result"]["next_date"], y=correct_curve,
                                 mode="lines", name="Correct (filing-date-aware)",
                                 line=dict(color=COLOR["correct"], width=3)))
    fig_la.add_trace(go.Scatter(x=comparison["naive_result"]["next_date"], y=naive_curve,
                                 mode="lines", name="Naive (period-end-date, look-ahead-biased)",
                                 line=dict(color=COLOR["naive"], dash="dash")))
    fig_la.update_layout(height=400, yaxis_title="Cumulative growth of $1",
                          legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig_la, width='stretch')

    if comparison["sharpe_inflation"] > 0:
        st.warning(
            f"In this run, the look-ahead-biased version looks **better** by {comparison['sharpe_inflation']:.3f} "
            "Sharpe -- the classic, expected direction of the mistake."
        )
    else:
        st.info(
            f"In this run, the look-ahead-biased version actually looks **slightly worse** "
            f"({comparison['sharpe_inflation']:+.3f} Sharpe) -- a genuinely useful, non-obvious finding: "
            "look-ahead bias does not universally inflate every strategy's apparent performance on every "
            "dataset. For a MONTHLY-rebalanced strategy, shifting a fact's availability ~5 weeks earlier "
            "doesn't always land on the 'right side' of the next trade; for a higher-frequency strategy "
            "trading tightly around earnings-driven price jumps, the inflationary direction would likely "
            "be far more consistent. The methodological point stands regardless of sign: even a small, "
            "innocuous-looking date-selection bug measurably changes the answer, and you cannot know in "
            "advance which direction it will bias any GIVEN future analysis -- which is exactly why point-in-time "
            "discipline should be a matter of process, not something checked only when the bias happens to look bad."
        )

# ─────────────────────────────────────────────────────────────────────────
# TAB 6 — Strategy Grid Explorer
# ─────────────────────────────────────────────────────────────────────────
with tab_grid:
    st.markdown("#### The 'garden of forking paths': many candidate strategies")
    st.caption(
        f"{N_VARIANTS} candidate strategies, sweeping factor weight combinations, momentum lookback/skip "
        "windows, portfolio construction mode, and quantile count -- every plausible variant a real "
        "researcher might try, all run through the IDENTICAL walk-forward engine used elsewhere in this "
        "dashboard. This is the raw material the next two tabs correct for selection bias."
    )
    returns_matrix, grid_summary = get_strategy_grid(price_index, fundamentals_index, rebalance_dates,
                                                       universe_calendar, N_VARIANTS, 42)

    fig_dist = px.histogram(grid_summary, x="sharpe", nbins=20, color_discrete_sequence=["#234E70"],
                             labels={"sharpe": "Annualized Sharpe ratio"}, height=380,
                             title="Sharpe ratio distribution across all candidate variants")
    fig_dist.add_vline(x=grid_summary["sharpe"].max(), line_color="#E15759", line_dash="dash",
                        annotation_text="naive 'best' pick")
    st.plotly_chart(fig_dist, width='stretch')

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Variants tested", f"{len(grid_summary)}")
    m2.metric("Best Sharpe", fmt(grid_summary["sharpe"].max(), 3))
    m3.metric("Mean Sharpe", fmt(grid_summary["sharpe"].mean(), 3))
    m4.metric("Worst Sharpe", fmt(grid_summary["sharpe"].min(), 3))

    st.markdown("##### Does any single factor's weight predict a variant's Sharpe?")
    factor_choice = st.selectbox("Factor", ["weight_value", "weight_quality", "weight_size", "weight_momentum"])
    fig_scatter = px.scatter(grid_summary, x=factor_choice, y="sharpe", color="mode",
                              trendline="ols", height=380,
                              labels={factor_choice: factor_choice.replace("weight_", "").capitalize() + " weight"})
    st.plotly_chart(fig_scatter, width='stretch')
    st.caption(
        "A weak or noisy relationship here is EXPECTED and itself informative -- if one factor weight "
        "obviously dominated, the 'many variants' wouldn't be testing anything interesting."
    )

    st.markdown("##### Full variant leaderboard")
    st.dataframe(grid_summary.style.format(precision=4), width='stretch', height=300)

# ─────────────────────────────────────────────────────────────────────────
# TAB 7 — Deflated Sharpe Ratio
# ─────────────────────────────────────────────────────────────────────────
with tab_dsr:
    st.markdown("#### Deflated Sharpe Ratio: is the 'best' variant actually skillful?")
    st.caption(
        "Bailey & Lopez de Prado (2014). Even N genuinely SKILL-LESS strategies will produce a best-of-N "
        "Sharpe ratio that looks good purely by chance -- more trials mechanically raises the bar. DSR "
        "answers: what is the probability this specific observed Sharpe reflects genuine skill, given "
        "how many variants were actually tried and how dispersed their results were?"
    )
    returns_matrix, grid_summary = get_strategy_grid(price_index, fundamentals_index, rebalance_dates,
                                                       universe_calendar, N_VARIANTS, 42)
    # DSR requires SR* and the trial-Sharpe distribution in the SAME (per-period) units;
    # grid_summary["sharpe"] is ANNUALIZED (x sqrt(12)), so convert back to per-period here
    # -- matching best_sharpe_period, which is computed directly from monthly returns below.
    trial_sharpes_annualized = grid_summary.set_index("variant_id")["sharpe"].reindex(returns_matrix.columns).to_numpy()
    trial_sharpes = trial_sharpes_annualized / np.sqrt(12)
    best_col = grid_summary.iloc[0]["variant_id"]
    best_returns = returns_matrix[best_col].to_numpy()
    T = len(best_returns)
    best_sharpe_period = best_returns.mean() / best_returns.std(ddof=0)

    n_trials_slider = st.slider("Number of trials to correct for (try fewer -- as if you'd only tested 1)",
                                 1, len(trial_sharpes), len(trial_sharpes))
    sr0 = expected_max_sharpe(trial_sharpes[:n_trials_slider]) if n_trials_slider > 1 else 0.0
    dsr_result = deflated_sharpe_ratio(best_sharpe_period, trial_sharpes[:n_trials_slider], T)

    m1, m2, m3 = st.columns(3)
    m1.metric("Naive in-sample Sharpe (annualized)", fmt(grid_summary.iloc[0]["sharpe"], 3))
    m2.metric("SR0 (expected best-of-N under pure luck)", fmt(sr0, 4))
    m3.metric("Deflated Sharpe Ratio", f"{dsr_result['dsr']:.1%}")

    n_range = np.arange(1, len(trial_sharpes) + 1)
    sr0_curve = [expected_max_sharpe(trial_sharpes[:n]) if n > 1 else 0.0 for n in n_range]
    dsr_curve = [deflated_sharpe_ratio(best_sharpe_period, trial_sharpes[:n], T)["dsr"] for n in n_range]
    fig_dsr = go.Figure()
    fig_dsr.add_trace(go.Scatter(x=n_range, y=dsr_curve, mode="lines+markers", line=dict(color="#234E70")))
    fig_dsr.add_hline(y=0.95, line_dash="dot", line_color="gray", annotation_text="95% confidence")
    fig_dsr.update_layout(height=380, xaxis_title="Number of trials corrected for",
                           yaxis_title="Deflated Sharpe Ratio", yaxis_range=[0, 1.02],
                           title="How DSR degrades as more honestly-disclosed trials are corrected for")
    st.plotly_chart(fig_dsr, width='stretch')

    min_trl = minimum_track_record_length(best_sharpe_period, dsr_result["sr0"], dsr_target=0.95)
    st.info(
        f"Minimum track record length for 95% confidence at this Sharpe (vs. this SR0): "
        f"**{min_trl:.0f} periods ({min_trl/12:.1f} years)** of monthly data -- we currently have "
        f"{T} periods ({T/12:.1f} years)."
    )

# ─────────────────────────────────────────────────────────────────────────
# TAB 8 — Backtest Overfitting (PBO)
# ─────────────────────────────────────────────────────────────────────────
with tab_pbo:
    st.markdown("#### Probability of Backtest Overfitting (CSCV)")
    st.caption(
        "Bailey, Borwein, Lopez de Prado & Zhu. Splits the T x N matrix of ALL variants' returns into "
        "blocks, and for every way of choosing half as 'in-sample' and half as 'out-of-sample', asks: "
        "did the strategy that LOOKED best in-sample also perform above the out-of-sample median? "
        "PBO = the fraction of the time it did NOT."
    )
    returns_matrix, grid_summary = get_strategy_grid(price_index, fundamentals_index, rebalance_dates,
                                                       universe_calendar, N_VARIANTS, 42)
    n_splits = st.select_slider("Number of CSCV blocks", options=[4, 6, 8, 10], value=N_SPLITS_PBO)
    pbo_result = probability_of_backtest_overfitting(returns_matrix, n_splits=n_splits)

    m1, m2, m3 = st.columns(3)
    m1.metric("Probability of Backtest Overfitting", f"{pbo_result['pbo']:.1%}")
    m2.metric("CSCV combinations evaluated", f"{pbo_result['n_combinations']}")
    m3.metric("Periods per block", f"{pbo_result['block_size']}")

    fig_logit = px.histogram(x=pbo_result["logits"], nbins=30, color_discrete_sequence=["#234E70"],
                              labels={"x": "logit(\u03c9) -- in-sample-best strategy's OOS rank"}, height=380,
                              title="Distribution of the in-sample-optimal strategy's out-of-sample logit-rank")
    fig_logit.add_vline(x=0, line_color="#E15759", line_dash="dash",
                         annotation_text="logit=0 (OOS median)")
    st.plotly_chart(fig_logit, width='stretch')

    if pbo_result["pbo"] > 0.5:
        st.warning(
            f"PBO = {pbo_result['pbo']:.1%}: more than half the time, the in-sample-optimal strategy choice "
            "was a BELOW-MEDIAN out-of-sample performer. This is real evidence of overfitting risk in "
            "naive best-of-grid strategy selection -- exactly the discipline most student projects skip."
        )
    else:
        st.success(
            f"PBO = {pbo_result['pbo']:.1%}: less than half the time, the in-sample-optimal strategy choice "
            "was a below-median out-of-sample performer -- a comparatively reassuring (though not "
            "conclusive) result for this specific grid."
        )
    st.info(
        "**Important caveat, discovered while validating this exact implementation:** a SINGLE PBO "
        "estimate has surprisingly high variance -- the CSCV combinations overlap/share blocks with each "
        "other, so they are correlated, not independent looks at the truth. On purely random, zero-skill "
        "synthetic strategies, single-realization PBO estimates ranged from ~19% to ~90% in testing, even "
        "though the average across many independent realizations correctly converges to ~50%. Interpret "
        "any single PBO number (including this one) with appropriate humility about its own sampling "
        "uncertainty -- see Methodology & Notes."
    )

# ─────────────────────────────────────────────────────────────────────────
# TAB 9 — Out-of-Sample Selection Check
# ─────────────────────────────────────────────────────────────────────────
with tab_oos:
    st.markdown("#### If you had picked the 'best' variant live, would it have kept working?")
    st.caption(
        "A different, more intuitive statistical lens than CSCV/PBO, on the exact same underlying data: "
        "split the real history into an early TRAIN window and a later TEST window, pick the best-looking "
        "variant using ONLY the train window (exactly as a researcher would have done live, at that point "
        "in time), then check how that SAME variant actually performed once genuinely new, out-of-sample "
        "data arrived."
    )
    returns_matrix, grid_summary = get_strategy_grid(price_index, fundamentals_index, rebalance_dates,
                                                       universe_calendar, N_VARIANTS, 42)
    headline_result = get_headline_backtest(price_index, fundamentals_index, rebalance_dates, universe_calendar,
                                             tuple(HEADLINE_WEIGHTS.items()), "long_only", 5)
    headline_returns = headline_result.set_index("date")["net_return"]

    train_frac = st.slider("Train-window fraction", 0.4, 0.8, 0.6, 0.05)
    oos_result = out_of_sample_selection_validation(returns_matrix, headline_returns, train_frac=train_frac)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Train-period 'best' variant", f"id {oos_result['train_best_variant_id']}")
    m2.metric("...its train-period Sharpe", fmt(oos_result["train_best_sharpe"], 3))
    m3.metric("...its TEST-period Sharpe", fmt(oos_result["test_sharpe_of_train_best_variant"], 3))
    m4.metric("...its TEST-period rank", f"{oos_result['rank_of_train_best_in_test']} of {oos_result['n_variants']}")

    fig_oos = go.Figure(go.Bar(
        x=["Train-period 'winner'<br>(train Sharpe)", "Train-period 'winner'<br>(TEST Sharpe)",
           "Honest headline strategy<br>(TEST Sharpe)", "TEST-period hindsight best<br>(TEST Sharpe)"],
        y=[oos_result["train_best_sharpe"], oos_result["test_sharpe_of_train_best_variant"],
           oos_result["headline_equal_weight_test_sharpe"], oos_result["test_best_sharpe_hindsight"]],
        marker_color=["#F28E2B", "#E15759", "#59A14F", "#234E70"],
    ))
    fig_oos.update_layout(height=380, yaxis_title="Sharpe ratio",
                           title="Did the in-sample 'winner' actually keep winning out-of-sample?")
    st.plotly_chart(fig_oos, width='stretch')

    if oos_result["train_best_beat_headline_oos"]:
        st.success(
            f"The train-period 'winner' (variant {oos_result['train_best_variant_id']}) beat the honest "
            f"headline strategy out-of-sample ({oos_result['test_sharpe_of_train_best_variant']:.3f} vs. "
            f"{oos_result['headline_equal_weight_test_sharpe']:.3f} Sharpe) -- a reassuring sign for this "
            "specific train/test split, though a single split should not be over-interpreted."
        )
    else:
        st.warning(
            f"The train-period 'winner' (variant {oos_result['train_best_variant_id']}, train Sharpe="
            f"{oos_result['train_best_sharpe']:.3f}) actually UNDERPERFORMED the honest headline strategy "
            f"out-of-sample ({oos_result['test_sharpe_of_train_best_variant']:.3f} vs. "
            f"{oos_result['headline_equal_weight_test_sharpe']:.3f} Sharpe), ranking "
            f"{oos_result['rank_of_train_best_in_test']} of {oos_result['n_variants']} on genuinely new "
            "data -- a real, live demonstration of exactly the overfitting risk DSR/PBO warn about "
            "mathematically. Naive in-sample strategy selection is not a reliable guide to future performance."
        )
    st.info(
        "This is a DIFFERENT statistical question than CSCV/PBO: PBO asks 'across MANY hypothetical "
        "in-sample/out-of-sample splits, how often does the in-sample winner disappoint?' (a distribution). "
        "This tab asks the single, concrete, chronologically-honest question: 'for THIS ONE REAL split -- "
        "the only one a live researcher actually gets -- what happened?' Both lenses are valuable and "
        "can legitimately disagree on any one split."
    )

# ─────────────────────────────────────────────────────────────────────────
# TAB 10 — Effective Number of Trials
# ─────────────────────────────────────────────────────────────────────────
with tab_efftrials:
    st.markdown("#### How many of the 60 'trials' are actually independent?")
    st.caption(
        "DSR/PBO's N is the raw COUNT of variants tried -- but many strategy variants in this grid are "
        "just slightly-reweighted combinations of the SAME four underlying factors, so their returns are "
        "highly correlated. A standard correction estimates the EFFECTIVE number of independent trials: "
        "N_eff = N / (1 + (N-1) x average pairwise correlation)."
    )
    returns_matrix, grid_summary = get_strategy_grid(price_index, fundamentals_index, rebalance_dates,
                                                       universe_calendar, N_VARIANTS, 42)
    eff_result = effective_number_of_trials(returns_matrix)

    m1, m2, m3 = st.columns(3)
    m1.metric("Raw number of trials (N)", f"{eff_result['n_trials_raw']}")
    m2.metric("Average pairwise correlation", fmt(eff_result["avg_pairwise_correlation"], 3))
    m3.metric("Effective number of trials (N_eff)", fmt(eff_result["n_trials_effective"], 1))

    corr = returns_matrix.corr()
    offdiag = corr.to_numpy()[np.triu_indices(len(corr), k=1)]
    fig_corr = px.histogram(x=offdiag, nbins=30, color_discrete_sequence=["#234E70"],
                             labels={"x": "Pairwise correlation between two variants' return series"},
                             height=360,
                             title="Distribution of pairwise correlations across all variant pairs")
    fig_corr.add_vline(x=eff_result["avg_pairwise_correlation"], line_color="#E15759", line_dash="dash",
                        annotation_text="average")
    st.plotly_chart(fig_corr, width='stretch')

    # Recompute DSR using the effective (rather than raw) trial count, holding the
    # observed best Sharpe and T fixed -- isolating the effect of the N correction alone.
    trial_sharpes_annualized = grid_summary.set_index("variant_id")["sharpe"].reindex(returns_matrix.columns).to_numpy()
    trial_sharpes = trial_sharpes_annualized / np.sqrt(12)
    best_col = grid_summary.iloc[0]["variant_id"]
    best_returns = returns_matrix[best_col].to_numpy()
    T = len(best_returns)
    best_sharpe_period = best_returns.mean() / best_returns.std(ddof=0)

    dsr_raw = deflated_sharpe_ratio(best_sharpe_period, trial_sharpes, T)
    dsr_eff = deflated_sharpe_ratio(best_sharpe_period, trial_sharpes, T, n_override=eff_result["n_trials_effective"])

    c1, c2 = st.columns(2)
    c1.metric(f"DSR using raw N = {eff_result['n_trials_raw']}", f"{dsr_raw['dsr']:.1%}")
    c2.metric(f"DSR using effective N = {eff_result['n_trials_effective']:.1f}", f"{dsr_eff['dsr']:.1%}")

    st.info(
        f"The two DSR estimates disagree substantially ({dsr_raw['dsr']:.1%} vs. {dsr_eff['dsr']:.1%}) -- "
        "and BOTH are defensible. Raw N=60 arguably OVERSTATES how many genuinely independent 'looks' were "
        "taken (most variants differ only in weight, not in underlying signal), but N_eff arguably "
        "UNDERSTATES it (60 SPECIFIC, distinct weight configurations really were tried, and any one of "
        "them really could have been reported as 'the' strategy). The honest conclusion is that the true "
        "correction factor lies somewhere between these two numbers -- a genuine, acknowledged ambiguity "
        "in the DSR/PBO literature itself (which explicitly discusses estimating trials' 'effective "
        "independence, often through clustering'), not a gap unique to this project."
    )

# ─────────────────────────────────────────────────────────────────────────
# TAB 11 — Crisis Stress Test
# ─────────────────────────────────────────────────────────────────────────
with tab_stress:
    st.markdown("#### How did these strategies actually perform during real historical crises?")
    st.caption(
        "A full-sample Sharpe ratio can mask very different behavior during genuine market stress. This "
        "tab filters the ALREADY-COMPUTED strategy returns down to three well-known historical crisis "
        "windows -- no new backtests, just honest bookkeeping by real calendar date."
    )
    returns_matrix, grid_summary = get_strategy_grid(price_index, fundamentals_index, rebalance_dates,
                                                       universe_calendar, N_VARIANTS, 42)
    headline_result = get_headline_backtest(price_index, fundamentals_index, rebalance_dates, universe_calendar,
                                             tuple(HEADLINE_WEIGHTS.items()), "long_only", 5)
    headline_series = headline_result.set_index("next_date")["net_return"]

    best_id = grid_summary.iloc[0]["variant_id"]
    best_series = returns_matrix[best_id]
    # returns_matrix is indexed by period-START date; remap to period-END ("next_date")
    # so crisis-window filtering reflects when each return was actually REALIZED.
    next_date_by_start = headline_result.set_index("date")["next_date"]
    best_series = best_series.rename(index=lambda d: next_date_by_start.get(d, pd.NaT)).dropna()
    best_series.index = pd.to_datetime(best_series.index)

    stress_result = run_stress_scenarios({"Headline (equal-weight)": headline_series,
                                           f"Naive best-of-grid (id={best_id})": best_series})

    fig_stress = px.bar(stress_result, x="crisis_window", y="cumulative_return", color="strategy",
                         barmode="group", height=400,
                         labels={"cumulative_return": "Cumulative return during window", "crisis_window": "Crisis window"},
                         color_discrete_sequence=["#E15759", "#234E70"])
    fig_stress.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig_stress, width='stretch')

    st.dataframe(
        stress_result.style.format({"cumulative_return": "{:.2%}", "worst_period_return": "{:.2%}",
                                     "mean_period_return": "{:.2%}"}),
        width='stretch', height=250,
    )

    st.info(
        "This uses the FULL-SAMPLE naive-best variant (the same one from the Strategy Grid Explorer and "
        "Deflated Sharpe Ratio tabs) -- a DIFFERENT question than the OOS Selection Check tab, which uses "
        "a TRAIN-ONLY selected variant. A variant chosen using the full sample (which includes these very "
        "crisis months) showing a defensive tilt here is a WITHIN-sample observation, not an independent "
        "out-of-sample confirmation of genuine crisis-hedging skill -- interpret accordingly."
    )

# ─────────────────────────────────────────────────────────────────────────
# TAB 12 — Methodology & Notes
# ─────────────────────────────────────────────────────────────────────────
with tab_notes:
    st.markdown("""
#### Key methodological choices (and honest limitations)

**Free data cannot fully eliminate survivorship bias -- only index-membership and fundamentals
look-ahead bias.** Wikipedia's historical S&P 500 changes table lets us reconstruct exact point-in-time
index MEMBERSHIP for free, and SEC EDGAR's real filing dates let us respect fundamentals look-ahead
bias for free. Neither, however, gives free access to PRICE history for companies that were fully
delisted (bankruptcy, acquisition) -- that requires a paid dataset (CRSP, Sharadar, Norgate). This is
stated explicitly rather than glossed over: our tracked universe is deliberately a basket of large,
durable, still-listed names, which is itself a (different, milder) form of survivorship bias in the
SAMPLE of tickers considered, even though the MEMBERSHIP-DATE logic applied to them is fully correct.

**A deliberate implementation substitution, documented not hidden.** The original plan sketch mentioned
SEC's bulk quarterly "Financial Statement Data Sets" ZIP files; this build instead uses SEC's
per-company `companyconcept` REST API, which serves the IDENTICAL underlying "as filed" XBRL data with
the same point-in-time `filed` field, with much simpler, more maintainable code.

**A real bug, found and fixed during development.** `point_in_time_universe.py`'s membership
reconstruction initially undid historical change events in ASCENDING chronological order, which
silently mishandles any ticker that went through more than one add/remove cycle within the undo window
(e.g. removed in 2015, re-added in 2020) -- a 2010 universe-size sanity check (598 vs. an expected ~500)
caught this before it could contaminate any downstream result. Fixed by undoing events in
REVERSE-chronological order (most recent first), like unwinding a stack.

**PBO's own estimation variance is real and worth internalizing.** A single CSCV/PBO point estimate can
deviate substantially from its true expectation, because the C(S, S/2) combinations share overlapping
blocks and are therefore correlated rather than independent. This was discovered and precisely quantified
while validating this module's own implementation (see `overfitting_stats.py`'s docstring and `__main__`).

**Transaction costs are estimated from real trailing dollar volume, not a flat guess.** A square-root-law
market-impact term (the same well-known empirical regularity used, and validated on real order-book data,
in the companion Project_2) is combined with a fixed half-spread estimate, using each name's own real
trailing 21-day average dollar volume (yfinance close x volume) to size the impact term.

**Look-ahead bias's effect is not guaranteed to inflate every result.** The Look-Ahead Bias Demo tab
shows this project's OWN measured direction honestly, whichever way it happens to point on this specific
dataset/window -- the discipline of eliminating it is about methodological correctness, not about
guaranteeing a particular before/after story.

#### Three further enhancements (post-launch)
- **OOS Selection Check.** A genuinely chronological train/test validation of the strategy-SELECTION
  process itself, complementing CSCV/PBO with a simpler question: the train-period "best" variant
  (id=15, train Sharpe 0.298) actually ranked 54th of 60 out-of-sample (test Sharpe -0.115) -- a real,
  concrete demonstration of exactly the overfitting risk DSR/PBO warn about mathematically, on this
  project's own real data and its own real "best" pick.
- **Effective Number of Trials.** Many of the 60 grid variants are highly correlated (average pairwise
  correlation 0.467, since they all reweight the SAME four factors), giving an effective trial count of
  only ~2.1 rather than 60 -- which shifts DSR from 62.1% (raw N) to 99.5% (effective N). Both numbers
  are shown side by side rather than picking one, since the true correction genuinely lies between them.
- **Crisis Stress Test.** Filters the already-computed returns down to three real historical crisis
  windows (2018 Q4 selloff, COVID-19 crash, 2022 bear market) -- revealing that the full-sample
  naive-best variant happened to lose less than the honest headline strategy in all three, plausibly
  linked to its heavier Quality-factor tilt, though this is a within-sample observation, not an
  independent confirmation of genuine crisis-hedging skill.

#### Engineering notes
- Every DSR/MinTRL/PBO formula was independently verified against a named external reference before
  being trusted: DSR/MinTRL against Wikipedia's dedicated "Deflated Sharpe ratio" page (itself citing
  Bailey & Lopez de Prado 2014), with MinTRL's implementation reproducing the source paper's own worked
  numeric example (annualized SR*=0.95 -> ~3.0 years) to within rounding.
- PBO/CSCV was validated on synthetic pure-noise strategies BEFORE being trusted on the real strategy
  grid, averaged over many independent realizations (not a single one, given the variance property
  above) to confirm convergence to the theoretically-expected ~50%.
- The walk-forward engine's point-in-time discipline is spot-checked directly: every ticker traded on
  every rebalance date is asserted to be a genuine point-in-time S&P 500 member on that exact date.
- The look-ahead-bias demonstration reuses the IDENTICAL walk-forward engine for both the correct and
  naive runs (via a pluggable `raw_factors_fn` argument), rather than a separately-maintained "buggy
  copy" that could silently drift from the real engine over time.
- The OOS Selection Check's machinery was validated with a POSITIVE control: on synthetic data with one
  genuinely-skilled variant, that variant is correctly identified as the train-period winner AND
  continues to rank #1 out-of-sample -- confirming the framework recognizes real skill when present,
  not just overfitting when absent.

#### Data
Wikipedia (S&P 500 point-in-time membership), SEC EDGAR (company fundamentals, real filing dates),
Yahoo Finance via `yfinance` (daily OHLCV prices), FRED (risk-free rate). See `README.md` and
`report/report.md` for the full technical write-up.
""")
