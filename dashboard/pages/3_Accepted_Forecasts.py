"""
Accepted API forecasts vs actual demand (Step 6).

Contract requirement: "Accepted API forecasts at the 6-hour and 24-hour horizons,
alongside actual demand once the target readings are available ... Clearly label
forecasts accepted by the API ... Use your saved receipts to match accepted
forecasts with actual demand."

Data comes only from data.py: load_accepted_vs_actual(), load_submissions() and
load_observations(). Where the files live is decided in data.py, not here.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import (BUILDING_COLORS, BUILDING_NAMES, BUILDINGS, load_accepted_vs_actual,
                  load_observations, load_submissions)
from ui import page_setup, stat

page_setup("Accepted API forecasts")
st.title("Forecasts accepted by the API")
st.markdown(":green[**✓ Accepted by API**]  The 6-hour and 24-hour forecasts the course API accepted, "
            "taken from our saved receipts, plotted at their target times next to the actual demand.")

acc = load_accepted_vs_actual()
obs_all = load_observations()
if acc.empty:
    st.info("No accepted submissions yet. They will appear here after the first accepted bundle.")
    st.stop()

# "now" = newest reading. Without any readings yet, fall back to the newest round.
has_readings = not obs_all.empty
latest_reading = obs_all["timestamp_utc"].max() if has_readings else acc["origin_time"].max()

# --- Controls ----------------------------------------------------------------
c1, c2, c3 = st.columns([1.3, 1, 1.6])
with c1:
    building = st.selectbox("Building", BUILDINGS, format_func=lambda b: BUILDING_NAMES[b])
with c2:
    horizon_choice = st.radio("Horizon", ["Both", "6 hours", "24 hours"], horizontal=True)
with c3:
    period = st.radio("Target times", ["Last 24 hours", "Last 3 days", "Last 7 days", "All"],
                      index=1, horizontal=True,
                      help="Measured back from the newest reading. Forecasts whose targets "
                           "are still in the future are always shown.")

versions = sorted(acc["model_version"].unique())
chosen_versions = st.multiselect("Model versions", versions, default=versions,
                                 help="'baseline-week' marks rounds where the submitter fell back to the "
                                      "baseline because the model run was missing.")

horizons = {"Both": [6, 24], "6 hours": [6], "24 hours": [24]}[horizon_choice]
lookback = {"Last 24 hours": pd.Timedelta(hours=24), "Last 3 days": pd.Timedelta(days=3),
            "Last 7 days": pd.Timedelta(days=7), "All": None}[period]
start = acc["target_time_utc"].min() if lookback is None else latest_reading - lookback

view = acc[(acc["building_id"] == building)
           & acc["horizon_hours"].isin(horizons)
           & acc["model_version"].isin(chosen_versions)
           & (acc["target_time_utc"] >= start)]
if view.empty:
    st.info("No accepted forecasts for this selection.")
    st.stop()

end = view["target_time_utc"].max()

# Receipt of the newest accepted round in this view (the brief: "clearly label")
newest = view.sort_values("origin_time").iloc[-1]
st.caption(f"Newest accepted round in this view: {newest['origin_time']:%d %b %H:%M} UTC · "
           f"submission {newest['submission_id']} · accepted {newest['accepted_at']:%d %b %H:%M:%S} UTC · "
           f"model {newest['model_version']}")
actual = obs_all[(obs_all["building_id"] == building)
                 & (obs_all["timestamp_utc"] >= start) & (obs_all["timestamp_utc"] <= end)]

# --- Key numbers -------------------------------------------------------------
def mae_rmse(df):
    s = df[df["state"] == "scored"]
    if s.empty:
        return None, None, 0
    return s["abs_error_kw"].mean(), float(np.sqrt((s["error_kw"] ** 2).mean())), len(s)

cols = st.columns(len(horizons) + 1)
for col, h in zip(cols, horizons):
    mae, rmse, n = mae_rmse(view[view["horizon_hours"] == h])
    stat(col, f"{h}-hour MAE", "No scored targets" if mae is None else f"{mae:.1f} kW",
         None if mae is None else f"RMSE {rmse:.1f} kW, from {n} scored forecasts")
waiting = int((view["state"] == "awaiting actual").sum())
stat(cols[-1], "Awaiting actual demand", f"{waiting} forecasts",
     f"targets after the latest reading ({latest_reading:%d %b %H:%M} UTC)" if has_readings
     else "no readings collected yet")

# --- Chart -------------------------------------------------------------------
color = BUILDING_COLORS[building]
fig = go.Figure()
fig.add_trace(go.Scatter(x=actual["timestamp_utc"], y=actual["demand_kw"], mode="lines",
                         name="Actual demand", line=dict(color="#444444", width=1.5),
                         hovertemplate="Actual: %{y:.1f} kW<extra></extra>"))

# Legend kept short: one entry per horizon, plus one each for "awaiting actual"
# and "not scorable" (both horizons share those entries).
marker_style = {6: dict(symbol="circle", size=8),
                24: dict(symbol="diamond-open", size=9, line=dict(width=2))}
state_style = {
    "scored":          dict(color=color, opacity=1.0),
    "not scorable":    dict(color="#9a9a9a", opacity=1.0),
    "awaiting actual": dict(color=color, opacity=0.4),
}
shown_in_legend = set()
for h in horizons:
    part = view[view["horizon_hours"] == h]
    for state in ["scored", "not scorable", "awaiting actual"]:
        sub = part[part["state"] == state]
        if sub.empty:
            continue
        legend_name = f"Accepted {h} h forecast" if state == "scored" else state.capitalize()
        fig.add_trace(go.Scatter(
            x=sub["target_time_utc"], y=sub["forecast_kw"], mode="markers",
            name=legend_name, legendgroup=legend_name,
            showlegend=legend_name not in shown_in_legend,
            marker=dict(**state_style[state], **marker_style[h]),
            customdata=np.stack([sub["origin_time"].dt.strftime("%d %b %H:%M"),
                                 sub["actual_kw"].round(1).astype(str).replace("nan", "not yet"),
                                 sub["error_kw"].round(1).astype(str).replace("nan", "n/a"),
                                 sub["model_version"].astype(str)], axis=-1),
            hovertemplate=(f"Accepted {h} h forecast: " + "%{y:.1f} kW<br>"
                           "Made for round %{customdata[0]} UTC<br>"
                           "Model: %{customdata[3]}<br>"
                           "Actual: %{customdata[1]} kW, error: %{customdata[2]} kW<extra></extra>"),
        ))
        shown_in_legend.add(legend_name)

if has_readings:
    fig.add_shape(type="line", x0=latest_reading, x1=latest_reading, y0=0, y1=1, yref="paper",
                  line=dict(color="#888888", width=1, dash="dot"))
    fig.add_annotation(x=latest_reading, y=1, yref="paper", text="Latest reading", showarrow=False,
                       xanchor="right", yanchor="bottom", font=dict(size=11, color="#666666"))
# Same time axis on this chart and the error chart below, so an error spike lines up
# with the demand curve above it.
x_range = [min(start, view["target_time_utc"].min()) - pd.Timedelta(minutes=30), end + pd.Timedelta(minutes=30)]
fig.update_xaxes(range=x_range)
fig.update_layout(height=470, hovermode="closest", margin=dict(l=10, r=10, t=30, b=10),
                  xaxis_title="Target time (UTC)", yaxis_title="Demand (kW)",
                  legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0))
st.plotly_chart(fig, width="stretch")

# --- Error over time -----------------------------------------------------------
scored = view[view["state"] == "scored"]
if not scored.empty:
    err_fig = go.Figure()
    for h, shade in zip(horizons, [color, "#999999"] if len(horizons) == 2 else [color]):
        s = scored[scored["horizon_hours"] == h]
        err_fig.add_trace(go.Bar(x=s["target_time_utc"], y=s["error_kw"], name=f"{h} h",
                                 marker_color=shade,
                                 hovertemplate=f"{h} h error: " + "%{y:.1f} kW<extra></extra>"))
    err_fig.add_hline(y=0, line_color="#444444", line_width=1)
    err_fig.update_xaxes(range=x_range)
    err_fig.update_layout(height=230, barmode="group", margin=dict(l=10, r=10, t=10, b=10),
                          yaxis_title="Error (kW)", xaxis_title="Target time (UTC)",
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.markdown("**Forecast error** (forecast minus actual; above zero means the forecast was too high)")
    st.plotly_chart(err_fig, width="stretch")

# --- Rounds without an accepted bundle --------------------------------------------
# Without a submissions file, every saved prediction counts as accepted (see data.py).
subs = load_submissions()
if subs.empty:
    subs = pd.DataFrame({"origin_time": acc["origin_time"].drop_duplicates(), "status": "accepted"})
round_start = max(start - pd.Timedelta(hours=24), subs["origin_time"].min())
expected = pd.date_range(round_start.ceil("h"), latest_reading.floor("h"), freq="h")
accepted_origins = set(subs.loc[subs["status"] == "accepted", "origin_time"])
missing = [o for o in expected if o not in accepted_origins]
rejected = subs[(subs["status"] == "rejected") & subs["origin_time"].isin(missing)]
SHOW_FIRST = 6
if len(expected) == 0:
    pass                                    # no completed rounds in this period yet
elif missing:
    newest_missed = sorted(missing, reverse=True)
    listed = ", ".join(f"{o:%d %b %H:%M}" for o in newest_missed[:SHOW_FIRST])
    more = len(missing) - SHOW_FIRST
    st.warning(
        f"{len(missing)} of {len(expected)} rounds since {expected[0]:%d %b %H:%M} UTC have no accepted "
        f"bundle ({len(rejected)} rejected, {len(missing) - len(rejected)} not submitted). "
        f"Most recent: {listed}" + (f" and {more} more" if more > 0 else "")
        + ". Missed rounds lower coverage; they have no forecast to plot."
    )
    if more > 0:
        with st.expander(f"All {len(missing)} rounds without an accepted bundle"):
            st.write(", ".join(f"{o:%d %b %H:%M}" for o in newest_missed) + " (UTC)")
else:
    st.success(f"All {len(expected)} rounds since {expected[0]:%d %b %H:%M} UTC have an accepted bundle.")

st.caption("Dots are 6-hour forecasts, hollow diamonds 24-hour forecasts. Faded markers are still "
           "waiting for their actual demand; grey markers hit readings the course excludes from "
           "scoring and are left out of the errors. All times UTC. Official accuracy is on the "
           "Accuracy page.")

# --- Table and download -----------------------------------------------------------
with st.expander("All accepted forecasts in this view", expanded=False):
    table = view.rename(columns={
        "origin_time": "Round origin (UTC)", "target_time_utc": "Target time (UTC)",
        "horizon_hours": "Horizon (h)", "model_version": "Model", "forecast_kw": "Accepted forecast (kW)",
        "actual_kw": "Actual (kW)", "error_kw": "Error (kW)", "baseline_error_kw": "Baseline error (kW)",
        "submission_id": "Submission", "state": "Status"})
    table = table[["Round origin (UTC)", "Target time (UTC)", "Horizon (h)", "Model", "Accepted forecast (kW)",
                   "Actual (kW)", "Error (kW)", "Baseline error (kW)", "Status", "Submission"]]
    table = table.round({"Accepted forecast (kW)": 1, "Actual (kW)": 1, "Error (kW)": 1, "Baseline error (kW)": 1})
    st.dataframe(table.sort_values("Target time (UTC)", ascending=False), width="stretch", hide_index=True)
    st.caption("Click a column header to sort. Baseline error = same time last week minus actual.")
    st.download_button("Download as CSV", table.to_csv(index=False),
                       file_name=f"accepted_forecasts_{building}.csv", mime="text/csv")
