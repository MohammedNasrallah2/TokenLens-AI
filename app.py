from pathlib import Path

import streamlit as st


ASSETS = Path(__file__).resolve().parent / "assets"

st.set_page_config(page_title="TokenLens AI", layout="wide")
st.html(ASSETS / "styles.css")

home = st.Page("views/home.py", title="TokenLens AI", default=True)
forecast = st.Page("views/forecast.py", title="Forecast · TokenLens AI", url_path="forecast")
analytics = st.Page("views/analytics.py", title="Analytics · TokenLens AI", url_path="analytics")
st.navigation([home, forecast, analytics], position="hidden").run()
