"""Consistent token comparisons for forecast and analytics pages."""

import altair as alt


PALETTE = alt.Scale(domain=["Forecast", "Actual"], range=["#8bd5ff", "#c6a0ff"])
TOKENS = alt.Y("Tokens:Q", title="Output tokens", scale=alt.Scale(zero=True))


def token_comparison(frame):
    return alt.Chart(frame).mark_bar(cornerRadiusEnd=5).encode(
        x=alt.X("Series:N", title=None, sort=["Forecast", "Actual"], axis=alt.Axis(labelAngle=0)),
        y=TOKENS,
        color=alt.Color("Series:N", scale=PALETTE, legend=None),
        tooltip=["Series:N", alt.Tooltip("Tokens:Q", format=",.1f")],
    ).properties(height=230)


def history_comparison(frame):
    return alt.Chart(frame).transform_fold(
        ["Forecast", "Actual"], as_=["Series", "Tokens"]
    ).mark_line(point=True).encode(
        x=alt.X("Generation:O", title="Generation ID", axis=alt.Axis(labelOverlap="greedy")),
        y=TOKENS,
        color=alt.Color("Series:N", scale=PALETTE, title=None),
        tooltip=["Generation:O", "Series:N", alt.Tooltip("Tokens:Q", format=",.1f")],
    ).properties(height=270)
