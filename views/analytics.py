"""Review measured token usage and saved offline evaluation results."""

import sqlite3

import pandas as pd
import streamlit as st

from src.live_summary import read_pilot_summary
from src.predictor import ROOT
from src.storage import read_analytics
from src.ui_charts import history_comparison


MODEL_NAMES = {
    "dummy": "Training mean",
    "simple_linear": "Simple linear regression",
    "multiple_linear": "Multiple linear regression",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
}

st.html(ROOT / "assets/workspace.css")
st.html("""
    <header class="workspace-header">
        <p class="brand-label">TokenLens AI</p>
        <h1>Analytics</h1>
        <p class="subtitle">Review saved forecasts, measured usage, and offline model evaluations.</p>
    </header>
""")
home_nav, forecast_nav = st.columns(2)
if home_nav.button("Home", key="analytics_home", use_container_width=True):
    st.switch_page("views/home.py")
if forecast_nav.button("Forecast", key="analytics_forecast", use_container_width=True):
    st.switch_page("views/forecast.py")

st.subheader("Request activity")
try:
    summary, history = read_analytics()
except (OSError, sqlite3.Error):
    st.error("The local usage database could not be read.")
else:
    requests, error, tokens = st.columns(3)
    requests.metric("Total requests", f"{summary['forecasts']:,}", border=True, help="Saved forecast requests.")
    mae = summary["mae"]
    error.metric("Natural-length MAE", f"{mae:,.1f} tokens" if mae is not None else "Unavailable", border=True)
    tokens.metric("Total measured tokens", f"{summary['tokens']:,}", border=True, help="Actual input and output tokens.")
    st.caption(f"{summary['generations']:,} measured · {summary['error_count']:,} eligible for natural-length MAE · "
               f"{summary['capped']:,} capped or likely capped · {summary['unknown']:,} unconfirmed stops · "
               f"{summary['input_mismatches']:,} input-count mismatches")
    if summary["capped"]:
        st.caption(f"Capped-response MAE against observed outputs · {summary['capped_mae']:,.1f} tokens. "
                   "This operational metric includes likely cap hits and input-token mismatches.")

    st.subheader("Forecasts versus measured outputs")
    if history:
        frame = pd.DataFrame(history, columns=["Generation", "Recorded (UTC)", "Forecast", "Actual",
                                              "Comparable input", "Stop status", "Input token difference",
                                              "Local input tokens", "Provider input tokens", "Provider finish reason",
                                              "Finish metadata"])
        st.altair_chart(history_comparison(frame))
        with st.expander("Recent generation details"):
            details = frame.copy()
            details["Stop status"] = details["Stop status"].replace({
                "cap_hit": "Likely truncation", "limit": "Confirmed truncation", "unknown": "Unconfirmed",
                "stop": "Confirmed natural finish", "eos": "Confirmed natural finish", "word": "Stop sequence",
            })
            st.dataframe(details.sort_values("Generation", ascending=False), hide_index=True)
        st.caption("Latest 100 saved completions. Charts include cap hits and input-token mismatches. "
                   "These operational measurements do not establish independent live accuracy.")
    else:
        st.info("No measured generations yet. Forecast requests are counted as soon as they are saved.")

with st.container(border=True, key="live_pilot_summary"):
    st.subheader("Live evaluation pilot")
    try:
        pilot = read_pilot_summary()
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("The saved pilot aggregate could not be read.")
    else:
        if pilot is None:
            st.info("No saved live pilot summary is available on this installation.")
        else:
            cohort = pilot["diagnostic"]
            st.caption(f"{pilot['completed']} responses · {pilot['prompts']} prompts · "
                       "Separate from the SQLite request history above.")
            if cohort["observations"]:
                st.markdown(f"**Diagnostic results · {cohort['observations']} below-cap responses with unconfirmed finishes**")
                mae_col, rmse_col, median_col = st.columns(3)
                mae_col.metric("Diagnostic MAE", f"{cohort['mae']:,.2f} tokens", border=True)
                rmse_col.metric("RMSE", f"{cohort['rmse']:,.2f} tokens", border=True)
                median_col.metric("Median absolute error", f"{cohort['median_absolute_error']:,.2f} tokens", border=True)
                st.write(f"Exploratory interval coverage · 80% interval **{cohort['coverage_80_pct']:g}%** · "
                         f"90% interval **{cohort['coverage_90_pct']:g}%**")
            st.caption(f"Finish status · {pilot['confirmed_truncation_pct']:g}% confirmed truncation · "
                       f"{pilot['likely_cap_hit_pct']:g}% likely truncation · {pilot['unconfirmed_stop_pct']:g}% unconfirmed. "
                       f"Input-token mismatches · {pilot['tokenizer_mismatch_pct']:g}%.")
            st.info(f"Natural-length eligibility · {pilot['eligible_responses']} responses and "
                    f"{pilot['eligible_means']} complete prompt groups. "
                    "These diagnostics do not establish independently validated accuracy or interval coverage.")

st.subheader("Offline model comparison")
try:
    results = pd.read_csv(ROOT / "reports/test_model_comparison.csv")
    table = results[["model", "mae", "rmse", "r2"]].copy()
    optimized = pd.read_csv(ROOT / "reports/optimization_comparison.csv")
    frozen, = optimized.loc[optimized["model"] == "xgboost_tfidf",
                            ["validation_mae", "validation_rmse", "validation_r2"]].itertuples(index=False, name=None)
except (OSError, KeyError, ValueError):
    st.info("Saved evaluation results are unavailable.")
else:
    st.caption("Phase 06 · Six original regressors on the official CASTILLO test sample.")
    table["model"] = table["model"].map(MODEL_NAMES).fillna(table["model"])
    table.columns = ["Model", "MAE (tokens)", "RMSE (tokens)", "R²"]
    table = table.sort_values("MAE (tokens)")
    st.dataframe(table, hide_index=True, column_config={
        "MAE (tokens)": st.column_config.NumberColumn(format="%.2f"),
        "RMSE (tokens)": st.column_config.NumberColumn(format="%.2f"),
        "R²": st.column_config.NumberColumn(format="%.4f"),
    })
    st.caption(f"Active frozen model · XGBoost + TF-IDF · Phase 06B development validation · "
               f"MAE {frozen[0]:.2f} tokens · RMSE {frozen[1]:.2f} tokens · R² {frozen[2]:.4f}. "
               "This partition informed model selection.")
