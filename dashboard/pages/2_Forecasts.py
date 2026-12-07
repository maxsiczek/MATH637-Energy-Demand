"""
Model forecasts page (Step 5, updated for contract v0.3).

Contract requirement: "Model forecasts with a display horizon adjustable from
1 hour to 1 week."

Every round has two runs (contract Section 5): the team's model and
'baseline-week'. The page shows the model run, with the baseline as a thin grey
line so every forecast is seen against the benchmark, and marks the 6 h and 24 h
values that were sent to the API.

Data comes only from data.py.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import (BASELINE_VERSION, BUILDING_COLORS, BUILDING_NAMES, BUILDINGS, list_forecast_runs,
                  load_accepted_vs_actual, load_forecast_run, load_observations)
from ui import page_setup, stat

page_setup("Model forecasts")
st.title("Model forecasts")
st.caption("The team model's forecasts, 1 hour to 1 week ahead, against the same-time-last-week "
           "baseline. Only the 6 h and 24 h values marked ★ were sent to the API.")

runs = list_forecast_runs()
if runs.empty:
    st.info("No model forecasts yet. They will appear here once the forecasting job runs.")
    st.stop()

accepted = load_accepted_vs_actual()
sent = set(zip(accepted["origin_time"], accepted["model_version"])) if not accepted.empty else set()

# One entry per round: its model run(s); a round with only a baseline run (the model
# failed) shows the baseline run itself.
model_times = set(runs.loc[~runs["is_baseline"], "run_time_utc"])
choices = runs[~runs["is_baseline"] | ~runs["run_time_utc"].isin(model_times)].reset_index(drop=True)


def run_label(i):
    r = choices.iloc[i]
    tags = []
    if (r.run_time_utc, r.model_version) in sent:
        tags.append("sent to API")
    if r.is_baseline:
        tags.append("baseline only")
    return f"{r.run_time_utc:%d %b %H:%M} UTC · {r.model_version}" + (f" · {', '.join(tags)}" if tags else "")


# --- Controls ----------------------------------------------------------------
if "horizon" not in st.session_state:
    st.session_state["horizon"] = 48


def set_horizon(h):
    st.session_state["horizon"] = h


c1, c2 = st.columns([1.2, 2.2])
with c1:
    building = st.selectbox("Building", BUILDINGS, format_func=lambda b: BUILDING_NAMES[b])
with c2:
    choice = st.selectbox("Forecast run (round origin · model)", range(len(choices)), format_func=run_label,
                          help="Newest first. Pick an older run to compare its forecast with what happened.")

q = st.columns([1, 1, 1, 1, 6])
for col, (label, h) in zip(q, [("6 h", 6), ("24 h", 24), ("3 days", 72), ("1 week", 168)]):
    # The preset matching the current horizon is highlighted
    col.button(label, on_click=set_horizon, args=(h,), width="stretch",
               type="primary" if st.session_state["horizon"] == h else "secondary")
horizon = st.slider("Forecast horizon (hours ahead)", min_value=1, max_value=168, key="horizon",
                    help="1 = next hour, 24 = one day, 168 = one week")
history_days = st.radio("History shown before the forecast", [1, 3, 7], index=1, horizontal=True,
                        format_func=lambda d: f"{d} day" + ("s" if d > 1 else ""))

run = choices.iloc[choice]
run_time, version = run["run_time_utc"], run["model_version"]

# --- Data --------------------------------------------------------------------
fc = load_forecast_run(run_time, version)
fc = fc[(fc["building_id"] == building) & (fc["horizon_hours"] <= horizon)]
if fc.empty:
    st.info(f"This run has no forecast for {BUILDING_NAMES[building]}.")
    st.stop()

base = pd.DataFrame()
if version != BASELINE_VERSION:
    base = load_forecast_run(run_time, BASELINE_VERSION)
    base = base[(base["building_id"] == building) & (base["horizon_hours"] <= horizon)]

obs = load_observations()
obs = obs[obs["building_id"] == building]
window_start = run_time - pd.Timedelta(days=history_days)
actual = obs[(obs["timestamp_utc"] >= window_start) & (obs["timestamp_utc"] <= fc["target_time_utc"].max())]
sent_here = accepted[(accepted["origin_time"] == run_time) & (accepted["model_version"] == version)
                     & (accepted["building_id"] == building) & (accepted["horizon_hours"] <= horizon)]

has_band = {"lower", "upper"}.issubset(fc.columns) and fc[["lower", "upper"]].notna().all().all()
color = BUILDING_COLORS[building]

# --- Chart -------------------------------------------------------------------
fig = go.Figure()
# Light shading over the forecast window, so history and forecast are easy to tell apart
fig.add_vrect(x0=run_time, x1=fc["target_time_utc"].max(), fillcolor="#5b9bd5", opacity=0.07,
              line_width=0, layer="below")
if has_band and st.checkbox("Show uncertainty band", value=True):
    fig.add_trace(go.Scatter(x=fc["target_time_utc"], y=fc["upper"], mode="lines",
                             line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=fc["target_time_utc"], y=fc["lower"], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(120,120,120,0.16)",
                             name="Uncertainty band", hoverinfo="skip"))
fig.add_trace(go.Scatter(x=actual["timestamp_utc"], y=actual["demand_kw"], mode="lines",
                         name="Actual demand", line=dict(color="#444444", width=1.6),
                         hovertemplate="Actual: %{y:.1f} kW<extra></extra>"))
if not base.empty:
    fig.add_trace(go.Scatter(x=base["target_time_utc"], y=base["demand_kw"], mode="lines",
                             name="Baseline: same time last week", line=dict(color="#a0a0a0", width=1.2),
                             hovertemplate="Baseline: %{y:.1f} kW<extra></extra>"))
fig.add_trace(go.Scatter(x=fc["target_time_utc"], y=fc["demand_kw"], mode="lines",
                         name=f"Forecast ({version})", line=dict(color=color, width=2.4, dash="dash"),
                         customdata=fc["horizon_hours"],
                         hovertemplate="Forecast: %{y:.1f} kW (%{customdata} h ahead)<extra></extra>"))
if not sent_here.empty:
    fig.add_trace(go.Scatter(x=sent_here["target_time_utc"], y=sent_here["forecast_kw"], mode="markers",
                             name="★ Sent to API (6 h, 24 h)",
                             marker=dict(symbol="star", size=14, color=color, line=dict(color="#222222", width=1)),
                             customdata=sent_here["horizon_hours"],
                             hovertemplate="Sent to API, %{customdata} h: %{y:.1f} kW<extra></extra>"))
fig.add_shape(type="line", x0=run_time, x1=run_time, y0=0, y1=1, yref="paper",
              line=dict(color="#888888", width=1, dash="dot"))
fig.add_annotation(x=run_time, y=1, yref="paper", text="Round origin → forecast", showarrow=False,
                   xanchor="left", yanchor="bottom", font=dict(size=11, color="#666666"))
fig.update_layout(height=480, hovermode="x unified", margin=dict(l=10, r=10, t=30, b=10),
                  xaxis_title="Time (UTC)", yaxis_title="Demand (kW)",
                  legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0))
st.plotly_chart(fig, width="stretch")

# --- Key numbers -------------------------------------------------------------
m1, m2, m3 = st.columns(3)
stat(m1, "Round origin", f"{run_time:%d %b %H:%M} UTC",
     f"model {version}" + (" · sent to API" if (run_time, version) in sent else ""))
if fc["demand_kw"].notna().any():
    peak = fc.loc[fc["demand_kw"].idxmax()]
    stat(m2, f"Forecast peak in next {horizon} h", f"{peak['demand_kw']:.0f} kW",
         f"at {peak['target_time_utc']:%a %d %b %H:%M} UTC")
else:
    stat(m2, f"Forecast peak in next {horizon} h", "No values")

scorable = obs[(obs["scorable"] != False) & obs["demand_kw"].notna()]   # noqa: E712
act = scorable[["timestamp_utc", "demand_kw"]].rename(columns={"timestamp_utc": "target_time_utc",
                                                               "demand_kw": "actual_kw"})
scored = fc.merge(act, on="target_time_utc", how="inner")
if scored.empty:
    stat(m3, "Error so far", "Not yet observed", "pick an older run to compare it with what happened")
else:
    mae = (scored["demand_kw"] - scored["actual_kw"]).abs().mean()
    detail = f"from {len(scored)} of {len(fc)} forecast hours"
    if not base.empty:
        b = base.merge(act, on="target_time_utc", how="inner")
        b = b[b["target_time_utc"].isin(scored["target_time_utc"])]
        if not b.empty:
            detail += f"; baseline {(b['demand_kw'] - b['actual_kw']).abs().mean():.1f} kW on the same hours"
    stat(m3, "Average error so far (MAE)", f"{mae:.1f} kW", detail)

st.caption(f"{BUILDING_NAMES[building]}. Forecasts are hourly; actual demand is every 15 minutes; "
           "errors use only readings the course scores. All times UTC.")

# --- Table and download ------------------------------------------------------
with st.expander("Forecast values"):
    cols = ["target_time_utc", "horizon_hours", "demand_kw"] + (["lower", "upper"] if has_band else [])
    table = fc[cols].copy()
    if not base.empty:
        table = table.merge(base[["horizon_hours", "demand_kw"]].rename(columns={"demand_kw": "baseline"}),
                            on="horizon_hours", how="left")
    table = table.rename(columns={"target_time_utc": "Target time (UTC)", "horizon_hours": "Hours ahead",
                                  "demand_kw": "Forecast (kW)", "lower": "Lower (kW)", "upper": "Upper (kW)",
                                  "baseline": "Baseline (kW)"})
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button("Download as CSV", table.to_csv(index=False),
                       file_name=f"forecast_{building}_{run_time:%Y%m%d_%H%M}_{version}.csv", mime="text/csv")
