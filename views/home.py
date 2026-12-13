from base64 import b64encode
from pathlib import Path

import streamlit as st


logo_path = Path(__file__).resolve().parents[1] / "assets" / "logo.svg"
logo_data = b64encode(logo_path.read_bytes()).decode("ascii")

st.html(
    f"""
    <section class="hero" aria-labelledby="project-name">
        <div class="logo-stage" aria-hidden="true">
            <span class="orbit orbit-outer">
                <span class="star star-left"></span>
                <span class="star star-right"></span>
            </span>
            <span class="orbit orbit-inner"></span>
            <div class="brand-mark">
                <img src="data:image/svg+xml;base64,{logo_data}" alt="">
            </div>
        </div>
        <h1 id="project-name">TokenLens <span>AI</span></h1>
        <p class="tagline">Predict smarter. Generate efficiently.</p>
        <p class="subtitle">Forecast LLM token usage before generation.</p>
    </section>
    """
)

if st.button("Get Started", key="get_started", type="primary"):
    st.switch_page("views/forecast.py")

st.html(
    """
    <ul class="feature-grid" aria-label="Features">
        <li class="feature-card"><span class="feature-icon token-icon" aria-hidden="true"></span>Token Forecasting</li>
        <li class="feature-card"><span class="feature-icon cost-icon" aria-hidden="true">$</span>Cost Estimation</li>
        <li class="feature-card"><span class="feature-icon model-icon" aria-hidden="true">✓</span>ML Model Evaluation</li>
    </ul>
    """
)
