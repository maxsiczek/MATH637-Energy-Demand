"""
Accuracy and coverage page (Step 7, updated for contract v0.3).

Contract requirement: "Recent accuracy and coverage: MAE and RMSE by building
and horizon, submission coverage, the evaluation period, and the number of
scored predictions."

The API scoreboard reports overall, by horizon and by building, but never
building x horizon (contract 4.4). So:
  - the building x horizon table comes from our own receipts and readings
    (the accepted_vs_actual view), with the same-time-last-week baseline;
  - the official scoreboard is shown beside it, labelled, for coverage and the
    official figures.
Data comes only from data.py.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import BUILDING_COLORS, BUILDING_NAMES, BUILDINGS, load_accepted_vs_actual, load_scoreboard
from ui import page_setup, stat

page_setup("Accuracy and coverage")
st.title("Accuracy and coverage")

MIN_N = 10      # cells with fewer scored predictions are greyed out: too few to judge

board = load_scoreboard()
acc = load_accepted_vs_actual()
if acc.empty and board.empty:
    st.info("No accepted forecasts or scoreboard data yet.")
    st.stop()

# --- Evaluation period: the scoreboard's rolling 7 days, so both panels match ----------------
snap = pd.DataFrame()
if not board.empty:
    fetched = board["fetched_at"].max()
    snap = board[board["fetched_at"] == fetched]
    period_start, period_end = snap["period_start"].min(), snap["period_end"].max()
if snap.empty or pd.isna(period_start) or pd.isna(period_end):
    # No scoreboard, or it doesn't report its period: use the last 7 days of our own rounds
    period_end = (acc["origin_time"].max() + pd.Timedelta(hours=1)) if not acc.empty else snap["fetched_at"].max()
    period_start = period_end - pd.Timedelta(days=7)

st.markdown(f"**Evaluation period:** forecast rounds with origins from **{period_start:%d %b %H:%M}** "
            f"up to **{period_end:%d %b %H:%M} UTC** (rolling 7 days, as on the API scoreboard).")

inp = acc[(acc["origin_time"] >= period_start) & (acc["origin_time"] < period_end)]
scored = inp[inp["is_scored"]]
both = scored[scored["baseline_abs_error_kw"].notna()]


def skill(d):
    """Share by which our error is lower than the baseline's on the same targets (1 - MAE / baseline MAE)."""
    if d.empty or d["baseline_abs_error_kw"].mean() == 0:
        return np.nan
    return 1 - d["abs_error_kw"].mean() / d["baseline_abs_error_kw"].mean()


# --- Headline numbers for managers -------------------------------------------------------------
c1, c2, c3 = st.columns(3)
s_all = skill(both)
if np.isnan(s_all):
    stat(c1, "Compared with same time last week", "Not enough data yet")
else:
    if abs(s_all) < 0.01:
        headline = "About equal"
    else:
        headline = f"{abs(s_all):.0%} {'lower' if s_all > 0 else 'higher'} error"
    stat(c1, "Compared with same time last week", headline,
         f"our MAE {both['abs_error_kw'].mean():.1f} kW vs baseline {both['baseline_abs_error_kw'].mean():.1f} kW, "
         f"on the same {len(both)} scored predictions")
if scored.empty:
    stat(c2, "Average error (MAE), both horizons", "No scored predictions")
else:
    rmse = float(np.sqrt((scored["error_kw"] ** 2).mean()))
    stat(c2, "Average error (MAE), both horizons", f"{scored['abs_error_kw'].mean():.1f} kW",
         f"RMSE {rmse:.1f} kW, {len(scored)} scored predictions (our receipts)")
overall = snap[(snap["building_id"] == "all") & (snap["horizon_hours"] == 0)] if not snap.empty else snap
if overall.empty:
    stat(c3, "Submission coverage", "No scoreboard yet", "the collector saves the API scoreboard hourly")
else:
    o = overall.iloc[0]
    # The API reports null figures until targets have been evaluated, so check each one.
    count = lambda v: f"{int(v):,}" if pd.notna(v) else "?"
    if pd.isna(o.get("coverage")):
        stat(c3, "Submission coverage (API)", "Not reported yet",
             "the API fills this in once targets have been evaluated")
    else:
        detail = (f"{count(o.get('n_scored'))} of {count(o.get('expected_predictions'))} expected "
                  f"predictions submitted; {count(o.get('missing_predictions'))} missing")
        stat(c3, "Submission coverage (API)", f"{o['coverage']:.0%}", detail)

# --- Building x horizon, from our receipts --------------------------------------------------------
st.subheader("By building and horizon")
st.caption("Computed by the dashboard from our saved receipts and the readings (the API scoreboard has no "
           "building × horizon table). Skill = how much lower our error is than the baseline's; "
           f"rows with fewer than {MIN_N} scored predictions are greyed out.")

if scored.empty:
    st.info("No scored predictions in this period yet.")
else:
    def summarise(d, building, horizon):
        """One table row as a plain dict: text columns first, then the numbers."""
        bb = d[d["baseline_abs_error_kw"].notna()]
        return {
            "Building": building,
            "Horizon": horizon,
            "MAE (kW)": d["abs_error_kw"].mean(),
            "RMSE (kW)": float(np.sqrt((d["error_kw"] ** 2).mean())),
            "Scored": len(d),
            "Baseline MAE (kW)": bb["baseline_abs_error_kw"].mean() if not bb.empty else np.nan,
            "Skill": skill(bb) * 100,
        }

    rows = []
    for b in BUILDINGS + ["all"]:
        for h in (6, 24):
            d = scored[scored["horizon_hours"] == h] if b == "all" else \
                scored[(scored["building_id"] == b) & (scored["horizon_hours"] == h)]
            if d.empty:
                continue
            rows.append(summarise(d, "All buildings" if b == "all" else BUILDING_NAMES[b], f"{h} h"))
    table = pd.DataFrame(rows)

    def grey_small(row):
        return ["color: #a8a8a8" if row["Scored"] < MIN_N else ""] * len(row)

    def skill_color(v):
        """Green when we beat the baseline, red when we're worse (the +/- sign says the same)."""
        if pd.isna(v) or abs(v) < 1:
            return ""
        return "color: #1e7b45; font-weight: 600" if v > 0 else "color: #b8322f; font-weight: 600"

    styled = table.style.map(skill_color, subset=["Skill"]).apply(grey_small, axis=1).format(
        {"MAE (kW)": "{:.1f}", "RMSE (kW)": "{:.1f}", "Baseline MAE (kW)": "{:.1f}", "Skill": "{:+.0f}%",
         "Scored": "{:.0f}"}, na_rep="–")
    st.dataframe(styled, hide_index=True, width="stretch", height=36 * (len(table) + 1) + 3)
    st.download_button("Download as CSV", table.round(2).to_csv(index=False),
                       file_name="accuracy_by_building_and_horizon.csv", mime="text/csv")

    # Model vs baseline chart for one horizon
    horizon = st.radio("Chart horizon", [6, 24], horizontal=True, format_func=lambda h: f"{h} hours")
    comp = (both[both["horizon_hours"] == horizon].groupby("building_id")
            .agg(model=("abs_error_kw", "mean"), baseline=("baseline_abs_error_kw", "mean"))
            .reindex(BUILDINGS).dropna())
    if not comp.empty:
        names = [BUILDING_NAMES[b] for b in comp.index]
        fig = go.Figure()
        sk = 1 - comp["model"] / comp["baseline"]
        labels = [("≈ equal" if abs(v) < 0.01 else f"{abs(v):.0%} {'better' if v > 0 else 'worse'}")
                  for v in sk]
        fig.add_trace(go.Bar(x=names, y=comp["model"], name="Our accepted forecasts",
                             marker_color=[BUILDING_COLORS[b] for b in comp.index],
                             text=labels, textposition="outside", cliponaxis=False,
                             textfont=dict(size=12, color="#333333"),
                             hovertemplate="Our MAE: %{y:.1f} kW<br>vs baseline: %{text}<extra></extra>"))
        fig.add_trace(go.Bar(x=names, y=comp["baseline"], name="Baseline: same time last week",
                             marker_color="#c8c8c8", hovertemplate="Baseline MAE: %{y:.1f} kW<extra></extra>"))
        fig.update_layout(barmode="group", height=360, yaxis_title="MAE (kW)",
                          margin=dict(l=10, r=10, t=30, b=10),
                          yaxis_range=[0, 1.18 * float(comp[["model", "baseline"]].max().max())],
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
        st.plotly_chart(fig, width="stretch")

# --- Official scoreboard -------------------------------------------------------------------------
st.subheader("API scoreboard, rolling 7 days")
if snap.empty:
    st.info("No scoreboard snapshot yet. The collector saves GET /v1/scoreboard about once an hour.")
else:
    st.caption(f"Official figures from the course API, fetched {snap['fetched_at'].max():%d %b %H:%M} UTC. "
               "They can differ slightly from the table above: the API counts every round since the team "
               "was created, applies its own exclusions, and updates about hourly.")
    order = [("all", 0, "Overall"), ("all", 6, "6 h, all buildings"), ("all", 24, "24 h, all buildings")] + \
            [(b, 0, f"{BUILDING_NAMES[b]}, both horizons") for b in BUILDINGS]
    rows = []
    for b, h, label in order:
        r = snap[(snap["building_id"] == b) & (snap["horizon_hours"] == h)]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append({"Scope": label, "MAE (kW)": r["mae"], "RMSE (kW)": r["rmse"],
                     "Baseline MAE (kW)": r.get("baseline_mae"), "Coverage": r["coverage"] * 100,
                     "Scored": r["n_scored"], "Expected": r.get("expected_predictions"),
                     "Missing": r.get("missing_predictions"), "Excluded": r.get("excluded_predictions")})
    official = pd.DataFrame(rows)
    kw = st.column_config.NumberColumn(format="%.1f")
    st.dataframe(official, hide_index=True, width="stretch", height=36 * (len(official) + 1) + 3, column_config={
        "MAE (kW)": kw, "RMSE (kW)": kw, "Baseline MAE (kW)": kw,
        "Coverage": st.column_config.NumberColumn(format="%.0f%%")})
    st.download_button("Download as CSV", official.round(3).to_csv(index=False),
                       file_name="api_scoreboard.csv", mime="text/csv", key="dl_official")
    low = official[official["Coverage"] < 90]
    if not low.empty:
        st.warning("Coverage below 90%: " + ", ".join(low["Scope"]) +
                   ". The Status page shows which rounds were missed.")

st.caption("MAE = average size of the error; RMSE weighs large misses more (RMSE well above MAE means a "
           "few big misses). Lower is better. Missed predictions lower coverage and are never counted as "
           "zero error.")
