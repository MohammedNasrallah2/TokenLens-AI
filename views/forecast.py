"""Forecast tokens locally and optionally generate a measured response."""

import os
import sqlite3
from decimal import Decimal

import pandas as pd
import streamlit as st

from src.cloud_provider import estimate_cost, generation_provider, generation_provider_name
from src.llm_provider import ProviderError
from src.predictor import LLAMA_LABEL, LLAMA_SETTINGS, MODEL_LABEL, ROOT, SETTINGS, get_predictor
from src.response_markdown import render_response
from src.storage import save_forecast, save_generation
from src.ui_charts import token_comparison


MODEL_NAMES = {
    LLAMA_LABEL: "Llama 3.3 70B Instruct · Cloudflare FP8",
    MODEL_LABEL: "Mistral 7B Instruct v0.3",
}

st.html(ROOT / "assets/workspace.css")
st.html("""
    <header class="workspace-header">
        <p class="brand-label">TokenLens AI</p>
        <h1>Forecast</h1>
        <p class="subtitle">Estimate token usage before requesting a response.</p>
    </header>
""")
home_nav, analytics_nav = st.columns(2)
if home_nav.button("Home", key="forecast_home", use_container_width=True):
    st.switch_page("views/home.py")
if analytics_nav.button("Analytics Dashboard", key="forecast_analytics", use_container_width=True):
    st.switch_page("views/analytics.py")

try:
    configured_provider = generation_provider_name(default="cloudflare")
except ProviderError:
    configured_provider = None

model_label = st.selectbox(
    "Model", list(MODEL_NAMES), format_func=MODEL_NAMES.get,
    index=1 if configured_provider in ("local", "featherless") else 0,
)
is_llama = model_label == LLAMA_LABEL
provider_name = "cloudflare" if is_llama else ("featherless" if configured_provider == "featherless" else "local")
settings = LLAMA_SETTINGS if is_llama else SETTINGS

with st.container(border=True, key="forecast_input"):
    prompt = st.text_area("Prompt", max_chars=24_000, height=160,
                          placeholder="Enter the prompt you want to forecast.")
    with st.expander("Generation settings"):
        cap = st.number_input("Output token cap", min_value=1, max_value=1024, value=256)
        st.caption(f"Fixed CASTILLO settings · Temperature {settings['temp']:g} · "
                   f"Top-k {settings['top_k']} · Top-p {settings['top_p']:g}")
        st.caption("The cap limits generation. The experimental forecast is independent of this setting.")
    predict = st.button("Predict", type="primary", key="predict_tokens")

if predict:
    st.session_state.pop("token_forecast", None)
    st.session_state.pop("token_generation", None)
    if not prompt.strip():
        st.error("Enter a prompt before predicting.")
    else:
        try:
            with st.spinner("Forecasting…"):
                forecast = get_predictor(model_label).forecast(prompt)
                st.session_state["token_forecast"] = (forecast, save_forecast(forecast))
        except (OSError, ValueError, sqlite3.Error) as error:
            st.error(str(error))

saved = st.session_state.get("token_forecast")
if saved and (saved[0].prompt != prompt or saved[0].model_label != model_label):
    st.session_state.pop("token_forecast", None)
    st.session_state.pop("token_generation", None)
    st.info("Predict again after changing the prompt or model.")
elif not saved:
    st.caption("Enter a prompt to predict token usage offline. Live accuracy and interval coverage are unvalidated.")
else:
    forecast, forecast_id = saved
    if provider_name == "cloudflare":
        cost = "$0 within free quota"
        cost_help = "Requires Workers Free and remaining daily allocation. Account billing status is operator-confirmed."
    elif provider_name == "featherless":
        cost = f"${estimate_cost(forecast.input_tokens, Decimal(str(min(forecast.expected, cap)))):.6f}"
        cost_help = "Published Featherless usage estimate at the forecast length up to the cap, excluding plan fees. This dashboard keeps Featherless forecast-only."
    else:
        cost = "Local inference"
        cost_help = "No provider charge. Hardware and electricity costs are unavailable."

    st.subheader("Experimental forecast")
    inputs, outputs, estimate = st.columns(3)
    inputs.metric("Input tokens", f"{forecast.input_tokens:,}", border=True, help="Includes chat formatting.")
    outputs.metric("Expected output tokens", f"{forecast.expected:,.1f}", border=True)
    estimate.metric("Estimated cost", cost, border=True, help=cost_help)
    expected_col, individual_col = st.columns(2)
    for column, target, title in (
        (expected_col, "output_mean", "Expected length"),
        (individual_col, "individual_completion", "Individual response"),
    ):
        with column.container(border=True):
            st.markdown(f"**{title}**")
            for level, bounds in forecast.intervals[target].items():
                st.write(f"{float(level):.0%} interval · {bounds['lower']:,.0f}–{bounds['upper']:,.0f} tokens")
            if any(bounds["fallback"] for bounds in forecast.intervals[target].values()):
                st.caption("Pooled calibration")
    st.caption("Exploratory intervals. Live accuracy and coverage are unvalidated.")

    with st.container(border=True, key="generation_panel"):
        st.subheader("Generate a response")
        approval_key = f"approve_generation_{forecast_id}_{cap}_{provider_name}"
        free_ready = True
        options = {}
        if provider_name == "cloudflare":
            free_confirmed = os.getenv("TOKENLENS_CLOUDFLARE_FREE_PLAN") == "1"
            credentials_set = all(os.getenv(name, "").strip() for name in (
                "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN",
            ))
            free_ready = free_confirmed and credentials_set
            if not credentials_set:
                st.info("Cloudflare credentials are missing. Forecasting still works offline.")
            elif not free_confirmed:
                st.info("Confirm Workers Free in the Cloudflare dashboard and set TOKENLENS_CLOUDFLARE_FREE_PLAN=1 to enable generation.")
            approved = st.checkbox("I confirm this is a Workers Free account and approve sending this prompt to Cloudflare.",
                                   key=approval_key, disabled=not free_ready)
            options["cloud_approved"] = approved
        elif provider_name == "featherless":
            approved = False
            st.info("Featherless is forecast-only here. Select Cloudflare Llama 3.3 for Workers Free generation.")
        else:
            approved = st.checkbox("I approve running local generation for this prompt.", key=approval_key)

        if st.button("Generate Response", key="generate_response", disabled=not (approved and free_ready)):
            st.session_state.pop("token_generation", None)
            if approved and free_ready:
                try:
                    with st.spinner("Generating response…"):
                        provider = generation_provider(name=provider_name)
                        generation = provider.generate(forecast, requested=True, max_output=cap, **options)
                        errors = save_generation(forecast_id, generation)
                    st.session_state["token_generation"] = (generation, errors, cap)
                except (ProviderError, OSError, sqlite3.Error) as error:
                    st.error(str(error))

    if completed := st.session_state.get("token_generation"):
        generation, (absolute, percent), measured_cap = completed
        st.subheader("Generated response")
        with st.container(border=True, key="response_panel"):
            message = generation.text if generation.text.strip() else "The provider returned an empty response."
            st.html(render_response(message))
        actual_in, actual_out, latency = st.columns(3)
        actual_in.metric("Actual input tokens", f"{generation.input_tokens:,}", border=True)
        actual_out.metric("Actual output tokens", f"{generation.output_tokens:,}", border=True)
        latency.metric("Measured latency", f"{generation.seconds:.2f} s", border=True)
        percent_label = f"{percent:.1f}%" if percent is not None else "unavailable for zero output"
        st.write(f"Observed absolute error **{absolute:,.1f} tokens** · Percentage error **{percent_label}**")
        st.altair_chart(token_comparison(pd.DataFrame({"Series": ["Forecast", "Actual"], "Tokens": [
            forecast.expected, generation.output_tokens
        ]})))
        if generation.stop_reason == "limit":
            st.warning("Confirmed truncation · The provider reported a generation length limit.")
        elif generation.stop_reason == "cap_hit":
            st.warning(f"Likely truncation · Output reached the {measured_cap:,}-token cap without a confirmed finish.")
        elif generation.stop_reason in ("stop", "eos"):
            st.caption("Confirmed natural finish")
        else:
            st.caption("Unconfirmed finish · The provider gave no recognized natural-stop or length-limit signal.")
        if finish := generation.provider.get("provider_finish_reason"):
            st.caption(f"Provider finish reason · {finish}")
        if not generation.comparable_input:
            delta = generation.input_tokens - forecast.input_tokens
            detail = f"Runtime input differs from the forecast ({delta:+,} tokens)." if delta else (
                "The runtime flagged the input as non-comparable."
            )
            st.warning(detail + " This measurement is excluded from natural-length error.")
        if (cost := generation.provider.get("usage_cost_usd")) is not None:
            st.caption(f"Provider-reported charge · ${cost:.6f}")
    else:
        st.caption("No measured response for this forecast yet.")
