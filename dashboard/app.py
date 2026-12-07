"""
Home page: system status (Step 8, updated for contract v0.3).

Contract requirement: "System status: latest collected reading, latest accepted
submission, next submission deadline, and any collection or submission errors."
Plus (review suggestions): rounds accepted in the last 24 hours, API requests left
today, and a 7-day x 24-round coverage grid - the brief grades regular submissions.

Data comes only from data.py. Thresholds below decide when a tile turns red.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import (BASELINE_VERSION, demo_mode, load_error_log, load_heartbeat, load_observations,
                  load_submissions, reference_now)
from ui import page_setup

page_setup("UD Electricity Forecasts")

# When is something "late"? (contract Section 10)
LATE_READING = pd.Timedelta(minutes=45)
LATE_SUBMISSION = pd.Timedelta(hours=2)
LATE_HEARTBEAT = {
    "collect": pd.Timedelta(minutes=30),
    "forecast": pd.Timedelta(hours=2),
    "submit": pd.Timedelta(hours=2),
    "scoreboard": pd.Timedelta(hours=3),
    "train": pd.Timedelta(days=2),
}
DAILY_QUOTA = 5000          # API requests per UTC day, whole team
LOCAL_TZ = "America/New_York"

now = reference_now()

# --- Header ---------------------------------------------------------------------------------
top_left, top_right = st.columns([4, 1])
with top_left:
    st.title("UD campus electricity dashboard")
    st.caption("Live electricity demand, forecasts and forecast accuracy for five University of "
               "Delaware buildings. Use the menu on the left for each section.")
with top_right:
    st.write("")
    if st.button("Refresh data", help="Reload everything now instead of waiting for the next refresh"):
        st.cache_data.clear()
        st.rerun()

if demo_mode():
    st.info(f"**Demo mode:** historical data plus made-up forecasts and submissions. "
            f"\"Now\" is set to {now:%d %b %H:%M} UTC, just after the newest reading.")


def ago(delta):
    """Turn a time difference into '12 min ago' / '3 h 5 min ago' / '2 days ago'."""
    minutes = int(delta.total_seconds() // 60)
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes} min ago"
    if minutes < 48 * 60:
        return f"{minutes // 60} h {minutes % 60} min ago"
    return f"{minutes // 1440} days ago"


def both_times(ts):
    local = ts.tz_convert(LOCAL_TZ)
    return f"{ts:%d %b %H:%M} UTC ({local:%H:%M} ET)"


# Status always shown as icon + word, not colour alone (readable for colour-blind viewers)
MARKS = {"ok": ":green[✓ OK]", "warn": ":orange[⏱ Check]", "bad": ":red[✕ Problem]"}


def tile(col, title, state, headline, detail):
    with col.container(border=True):
        st.markdown(f"**{title}**  \n{MARKS[state]}")
        st.markdown(f"### {headline}")
        st.caption(detail)


obs = load_observations()
subs = load_submissions()
accepted = subs[subs["status"] == "accepted"] if not subs.empty else subs
last_due = now.floor("h")                       # newest round whose deadline has passed
next_origin = last_due + pd.Timedelta(hours=1)

# --- Five status tiles ------------------------------------------------------------------------
st.subheader("System status")
t1, t2, t3, t4, t5 = st.columns(5)

if obs.empty:
    tile(t1, "Latest reading", "bad", "None yet", "The collector has not stored any readings.")
else:
    latest = obs["timestamp_utc"].max()
    tile(t1, "Latest reading", "ok" if now - latest <= LATE_READING else "bad", ago(now - latest),
         f"{both_times(latest)}. Readings arrive every 15 minutes.")

if accepted.empty:
    tile(t2, "Latest accepted bundle", "bad", "None yet", "No bundle has been accepted by the API.")
else:
    last = accepted.sort_values("accepted_at").iloc[-1]
    fallback = last["model_version"] == BASELINE_VERSION
    state = "bad" if now - last["accepted_at"] > LATE_SUBMISSION else ("warn" if fallback else "ok")
    tile(t2, "Latest accepted bundle", state, ago(now - last["accepted_at"]),
         f"Round {last['origin_time']:%d %b %H:%M} UTC, model {last['model_version']}"
         + (" (baseline fallback)" if fallback else "") + ".")

# Rounds start every whole UTC hour; the window opens 15 min before (API guide).
opens = next_origin - pd.Timedelta(minutes=15)
window_open = now >= opens
already = (not accepted.empty) and (accepted["origin_time"] == next_origin).any()
mins_left = int((next_origin - now).total_seconds() // 60)
if window_open:
    detail = "Window open. " + ("Bundle accepted." if already else "No accepted bundle yet.")
    state = "ok" if already else ("bad" if mins_left < 5 else "warn")
else:
    detail = f"Window opens at {opens:%H:%M} UTC, in {int((opens - now).total_seconds() // 60)} min."
    state = "ok"
tile(t3, "Next deadline", state, f"{next_origin:%H:%M} UTC",
     f"{mins_left} min from now ({next_origin.tz_convert(LOCAL_TZ):%H:%M} ET). {detail}")

last24 = pd.date_range(last_due - pd.Timedelta(hours=23), last_due, freq="h")
acc24 = accepted[accepted["origin_time"].isin(last24)] if not accepted.empty else accepted
n_acc = int(acc24["origin_time"].nunique()) if not acc24.empty else 0
n_fb = int((acc24["model_version"] == BASELINE_VERSION).sum()) if not acc24.empty else 0
tile(t4, "Rounds accepted, last 24 h", "ok" if n_acc == 24 else ("warn" if n_acc >= 22 else "bad"),
     f"{n_acc} / 24", f"{n_fb} from the baseline fallback. Each missed round lowers coverage.")

hb = load_heartbeat()
quota = hb.dropna(subset=["api_quota_left_day"]).sort_values("last_attempt_at") \
    if (not hb.empty and "api_quota_left_day" in hb.columns) else pd.DataFrame()
if quota.empty:
    tile(t5, "API requests left today", "warn", "Unknown", "No pipeline run has reported it yet.")
else:
    left = int(quota.iloc[-1]["api_quota_left_day"])
    tile(t5, "API requests left today", "ok" if left >= 1500 else ("warn" if left >= 500 else "bad"),
         f"{left:,}", f"of {DAILY_QUOTA:,} for the whole team; resets at 00:00 UTC.")

# --- Coverage grid: 7 days x 24 hourly rounds ---------------------------------------------------
st.subheader("Submissions, round by round (last 7 days)")
days = pd.date_range(last_due.floor("D") - pd.Timedelta(days=6), last_due.floor("D"), freq="D")
first_bundle = subs["origin_time"].min() if not subs.empty else None
acc_by_origin = accepted.set_index("origin_time")["model_version"].to_dict() if not accepted.empty else {}
rejected_origins = set(subs.loc[subs["status"] == "rejected", "origin_time"]) if not subs.empty else set()

# category: (code, glyph, label)
CATS = {
    "model":    (5, "✓", "Accepted (model)"),
    "baseline": (4, "B", "Accepted (baseline fallback)"),
    "open":     (3, "◷", "Window open"),
    "rejected": (1, "✕", "Rejected"),
    "missed":   (0, "✕", "Missed"),
    "before":   (2, "–", "Before our first bundle"),
    "future":   (6, "", "Upcoming"),
}
z, text, hover = [], [], []
for day in days[::-1]:                              # newest day on top
    zr, tr, hr = [], [], []
    for hour in range(24):
        o = day + pd.Timedelta(hours=hour)
        if o in acc_by_origin:
            cat = "baseline" if acc_by_origin[o] == BASELINE_VERSION else "model"
            info = acc_by_origin[o]
        elif o > last_due:
            cat = "open" if (o == next_origin and window_open) else "future"
            info = ""
        elif first_bundle is None or o < first_bundle:
            cat, info = "before", ""
        elif o in rejected_origins:
            cat, info = "rejected", "rejected by the API"
        else:
            cat, info = "missed", "no bundle accepted"
        code, glyph, label = CATS[cat]
        zr.append(code); tr.append(glyph)
        hr.append(f"Round {o:%a %d %b %H:%M} UTC<br>{label}" + (f": {info}" if info else ""))
    z.append(zr); text.append(tr); hover.append(hr)

colors = ["#d64541", "#e8836f", "#d9d9d9", "#5b9bd5", "#f0b429", "#2e9e5b", "#f4f4f4"]   # by code 0..6
scale = [p for i, c in enumerate(colors) for p in ([[max(i - 0.5, 0) / 6, c], [min(i + 0.5, 6) / 6, c]])]
grid = go.Figure(go.Heatmap(
    z=z, x=[f"{h:02d}" for h in range(24)], y=[f"{d:%a %d %b}" for d in days[::-1]],
    text=text, texttemplate="%{text}", textfont=dict(size=12, color="#222222"),
    customdata=hover, hovertemplate="%{customdata}<extra></extra>",
    colorscale=scale, zmin=0, zmax=6, showscale=False, xgap=2, ygap=2))
grid.update_layout(height=290, margin=dict(l=10, r=10, t=10, b=10),
                   xaxis=dict(title="Round origin, hour (UTC)", side="bottom"), yaxis=dict(title=""))
st.plotly_chart(grid, width="stretch")

done = [o for d in days for o in (d + pd.Timedelta(hours=h) for h in range(24)) if o <= last_due]
counted = [o for o in done if first_bundle is not None and o >= first_bundle]
n_ok = sum(o in acc_by_origin for o in counted)
# Legend: a colour swatch next to each glyph, so colours and marks are tied together.
legend = [(colors[5], "✓", "accepted (model)"), (colors[4], "B", "accepted (baseline fallback)"),
          (colors[0], "✕", "missed"), (colors[1], "✕", "rejected"), (colors[3], "◷", "window open"),
          (colors[2], "–", "before our first bundle")]
st.markdown(
    '<div style="font-size:0.85rem; display:flex; flex-wrap:wrap; gap:0.4rem 1.1rem; margin-bottom:0.3rem">'
    + "".join(f'<span><span style="display:inline-block; width:0.8em; height:0.8em; background:{c}; '
              f'border-radius:2px; vertical-align:-0.05em; margin-right:0.3em"></span>{g} {t}</span>'
              for c, g, t in legend)
    + "</div>", unsafe_allow_html=True)
st.caption(
    f"Since our first bundle: {n_ok} of {len(counted)} rounds accepted"
    + (f" ({n_ok / len(counted):.0%})." if counted else ".")
    + " The API scoreboard counts every round since the team was created, so rounds before "
      "our first bundle may also count as missed."
)

# --- Pipeline programs (heartbeats) --------------------------------------------------------------
st.subheader("Pipeline programs")
if hb.empty:
    st.info("No heartbeats yet. Each pipeline program records one at the end of every run.")
else:
    rows = []
    for r in hb.itertuples():
        limit = LATE_HEARTBEAT.get(r.component, pd.Timedelta(hours=2))
        last_ok = r.last_success_at
        late = pd.isna(last_ok) or (now - last_ok > limit)
        state = "failed" if r.last_status == "failed" else ("late" if late else "ok")
        rows.append({
            "Program": r.component,
            "Status": {"ok": "✓ OK", "late": "⏱ Late", "failed": "✕ Last run failed"}[state],
            "Last success": "never" if pd.isna(last_ok) else f"{ago(now - last_ok)} ({last_ok:%d %b %H:%M} UTC)",
            "Expected at least every": f"{int(limit.total_seconds() // 60)} min"
                                       if limit < pd.Timedelta(hours=2) else f"{int(limit.total_seconds() // 3600)} h",
            "Note": r.note if isinstance(r.note, str) else "",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# --- Problems, grouped -------------------------------------------------------------------------------
st.subheader("Problems in the last 7 days")
errors = load_error_log()
recent = errors[errors["logged_at"] >= now - pd.Timedelta(days=7)] if not errors.empty else errors
if recent.empty:
    st.success("No problems logged in the last 7 days.")
else:
    levels = st.multiselect("Show", ["error", "warning"], default=["error", "warning"],
                            format_func=lambda l: {"error": "✕ errors", "warning": "⏱ warnings"}[l])
    shown = recent[recent["level"].isin(levels)]
    if shown.empty:
        st.info("No matching entries. Choose errors and/or warnings above.")
    else:
        grouped = (shown.groupby(["component", "level", "message"])
                   .agg(count=("logged_at", "size"), last_seen=("logged_at", "max"))
                   .reset_index().sort_values("last_seen", ascending=False))
        st.dataframe(
            pd.DataFrame({
                "Last seen": grouped["last_seen"].apply(lambda ts: f"{ago(now - ts)} ({ts:%d %b %H:%M} UTC)"),
                "Program": grouped["component"],
                "Level": grouped["level"].map({"error": "✕ error", "warning": "⏱ warning"}),
                "Times": grouped["count"],
                "Message": grouped["message"],
            }),
            hide_index=True, width="stretch")

st.caption(f"Status computed at {now:%d %b %H:%M:%S} UTC. The page refreshes itself every "
           "5 minutes; press Refresh data to reload now.")

# --- Data sources: which files the dashboard found and whether it could read them --------------------
with st.expander("Data sources (which files were read)", expanded=False):
    from data import live_folder, source_report
    report = source_report()
    st.caption(("Demo data in dashboard/demo_data." if demo_mode() else f"Live folder: {live_folder()}.")
               + " File names and column names are set in dashboard/data_sources.toml; "
                 "run  python dashboard/check_sources.py  for details.")
    icons = {"ok": "✓ ok", "problem": "✕ problem", "file not found": "– not found yet", "not set up": "– not set up"}
    st.dataframe(pd.DataFrame({
        "Data": report["label"], "File(s)": report["file"], "Found": report["files"], "Rows": report["rows"],
        "Status": report["state"].map(icons), "Details": (report["problems"] + " " + report["notes"]).str.strip(),
    }), hide_index=True, width="stretch")
