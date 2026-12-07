"""
Historical demand page (Step 4).

Contract requirement: "Historical demand for each building, with controls for
selecting the building and time range."
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from data import BUILDING_COLORS, BUILDING_NAMES, BUILDINGS, load_observations, load_weather
from ui import color_building_tags, page_setup

page_setup("Historical demand")
color_building_tags()   # building tags use the same colours as the chart lines
st.title("Historical demand")

obs = load_observations()
if obs.empty:
    st.info("No demand readings yet.")
    st.stop()

latest = obs["timestamp_utc"].max()   # "now" = newest reading, not the clock
earliest = obs["timestamp_utc"].min()

# --- Controls ----------------------------------------------------------------
buildings = st.multiselect(          # full width so all five tags fit
    "Buildings",
    options=BUILDINGS,
    default=BUILDINGS,
    format_func=lambda b: BUILDING_NAMES[b],   # show friendly names
)

period = st.radio(
    "Time range",
    ["Last 24 hours", "Last 7 days", "Last 30 days", "All data", "Custom"],
    index=1,
    horizontal=True,
)
show_temp = st.checkbox("Show outside temperature under the chart", value=True,
                        help="Weather drives demand (heating, cooling, lighting). "
                             "Temperature comes from the NOAA/NWS station reported with each reading.")

if period == "Last 24 hours":
    start, end = latest - pd.Timedelta(hours=24), latest
elif period == "Last 7 days":
    start, end = latest - pd.Timedelta(days=7), latest
elif period == "Last 30 days":
    start, end = latest - pd.Timedelta(days=30), latest
elif period == "All data":
    start, end = earliest, latest
else:
    dates = st.date_input(
        "Dates (UTC)",
        value=(earliest.date(), latest.date()),
        min_value=earliest.date(),
        max_value=latest.date(),
    )
    if len(dates) != 2:          # user has picked only the first date so far
        st.info("Pick an end date.")
        st.stop()
    start = pd.Timestamp(dates[0], tz="UTC")
    end = pd.Timestamp(dates[1], tz="UTC") + pd.Timedelta(days=1)  # include the whole last day

if not buildings:
    st.info("Choose at least one building.")
    st.stop()

# --- Filter --------------------------------------------------------------------
mask = (
    obs["building_id"].isin(buildings)
    & (obs["timestamp_utc"] >= start)
    & (obs["timestamp_utc"] <= end)
)
view = obs.loc[mask, ["timestamp_utc", "building_id", "demand_kw"]]

if view.empty:
    st.info("No readings in this time range.")
    st.stop()

# --- Make missing readings visible ----------------------------------------------
# Put every building on a complete 15-minute grid. Missing slots become empty
# values, which Plotly draws as a break in the line instead of a straight
# line that hides the gap.
grid = pd.date_range(view["timestamp_utc"].min(), view["timestamp_utc"].max(), freq="15min")
full_index = pd.MultiIndex.from_product([buildings, grid], names=["building_id", "timestamp_utc"])
view = view.set_index(["building_id", "timestamp_utc"]).reindex(full_index).reset_index()
n_missing = int(view["demand_kw"].isna().sum())

# --- Chart ---------------------------------------------------------------------
# Demand on top; optionally outside temperature in a smaller panel underneath,
# sharing the same time axis so peaks can be compared with the weather.
rows = 2 if show_temp else 1
fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                    row_heights=[0.72, 0.28] if show_temp else [1.0])

for b in buildings:
    part = view[view["building_id"] == b]
    fig.add_trace(go.Scatter(x=part["timestamp_utc"], y=part["demand_kw"], mode="lines",
                             name=BUILDING_NAMES[b], line=dict(color=BUILDING_COLORS[b], width=1.6),
                             connectgaps=False, hovertemplate="%{y:.1f} kW"), row=1, col=1)

if show_temp:
    weather = load_weather()
    w = weather[(weather["timestamp_utc"] >= view["timestamp_utc"].min())
                & (weather["timestamp_utc"] <= view["timestamp_utc"].max())]
    fig.add_trace(go.Scatter(x=w["timestamp_utc"], y=w["temperature_c"], mode="lines",
                             name="Outside temperature", line=dict(color="#777777", width=1.4, shape="hv"),
                             hovertemplate="%{y:.1f} °C"), row=2, col=1)
    fig.update_yaxes(title_text="Temp (°C)", row=2, col=1)

fig.update_yaxes(title_text="Demand (kW)", row=1, col=1)
fig.update_xaxes(title_text="Time (UTC)", row=rows, col=1)
fig.update_layout(hovermode="x unified", height=600 if show_temp else 480,
                  margin=dict(l=10, r=10, t=10, b=10), legend_title_text="")
st.plotly_chart(fig, width="stretch")

st.caption(
    f"Instantaneous electrical demand every 15 minutes, {start:%d %b %H:%M} to "
    f"{end:%d %b %H:%M} UTC. Latest reading: {latest:%d %b %H:%M} UTC."
    + (f" {n_missing} readings missing in this range (shown as gaps)." if n_missing else "")
    + (" Temperature is the latest station observation at each reading; it can be up to an "
       "hour or more old when the weather feed is delayed." if show_temp else "")
)

# --- Summary table -------------------------------------------------------------
view["Building"] = view["building_id"].map(BUILDING_NAMES)
summary = (
    view.groupby("Building")["demand_kw"]
    .agg(Average="mean", Minimum="min", Maximum="max")
    .round(1)
)
summary.columns = [f"{c} (kW)" for c in summary.columns]
st.dataframe(summary, width="stretch")
