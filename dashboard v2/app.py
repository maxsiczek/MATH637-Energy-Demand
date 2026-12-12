"""University of Delaware campus electricity dashboard."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from campus import DATA, NAMES, HOUR, SUB, diagnostics, evaluate, neural, outlook, receipts

st.set_page_config(page_title="Campus demand | Delaware", page_icon="⚡", layout="wide")
st.markdown("""<style>
.block-container {max-width:1320px;padding-top:3rem}
[data-testid="stMetric"] {border:1px solid #8096ad50;border-radius:14px;padding:14px 18px}
[data-testid="stMetricValue"] {font-size:clamp(1rem,2vw,1.65rem)}
h1,h2,h3 {letter-spacing:-.035em}
[data-baseweb="tab-list"] {gap:1.6rem}
</style>""", unsafe_allow_html=True)
BLUE, TEAL, GOLD = "#3276d2", "#009588", "#df8923"


def stamp(t):
    return "Unavailable" if pd.isna(t) else t.strftime("%d %b · %H:%M")


def chart(lines, title):
    fig = go.Figure()
    for name, series, color, style in lines:
        dots = style == "dots"
        fig.add_scatter(x=series.index, y=series, name=name,
                        mode="markers" if dots else "lines+markers" if len(series) < 3 else "lines",
                        marker=dict(color=color, size=11 if dots else 5, symbol="diamond" if dots else "circle"),
                        line=dict(color=color, width=2.4, dash="dash" if style == "dash" else "solid"),
                        hovertemplate="%{y:.2f} kW<extra>%{fullData.name}</extra>")
    fig.update_layout(height=365, margin=dict(t=45,b=15,l=10,r=15), hovermode="x unified",
                      legend=dict(orientation="h", y=1.03, yanchor="bottom"),
                      yaxis=dict(title="Demand (kW)", gridcolor="rgba(129,150,174,0.2)", rangemode="tozero"),
                      xaxis=dict(title="UTC", showgrid=False, hoverformat="%d %b %Y · %H:%M"))
    st.plotly_chart(fig, width="stretch", key=title, config={"displaylogo":False})


@st.cache_data(ttl=60, show_spinner=False)
def models(obs, origin, minute):
    return neural(obs, origin, minute)


@st.fragment(run_every="60s")
def dashboard():
    now = pd.Timestamp.now(tz="UTC")
    origin = now.floor("h") + HOUR
    try:
        obs = pd.read_csv(DATA / "campus_energy_observations.csv")
        for col in ("timestamp_utc","published_at_utc"):
            obs[col] = pd.to_datetime(obs[col], utc=True)
        obs = obs.loc[obs.published_at_utc <= now].drop_duplicates("timestamp_utc").set_index("timestamp_utc").sort_index()
        if obs.empty:
            raise ValueError
    except (OSError, KeyError, ValueError):
        st.error("Demand readings are unavailable. Check the collection job and CSV.")
        return
    accepted, issues = receipts()
    latest, last = obs.index.max(), accepted.accepted.max()
    events, missing = diagnostics()
    st.markdown("**:blue[UNIVERSITY OF DELAWARE]**　 /　 MATH 637")
    st.title("Campus electricity demand")
    st.caption(f"Simulated demand · Five buildings · All times UTC · Updated {now:%d %b %Y at %H:%M:%S} · Refreshes every minute")
    a,b,c,d = st.columns(4)
    total = obs.iloc[-1][[key+"_kw" for key in NAMES]].sum(min_count=5)
    a.metric("Campus demand", f"{total:,.1f} kW" if pd.notna(total) else "Incomplete")
    b.metric("Latest reading", stamp(latest))
    c.metric("Latest acceptance", stamp(last))
    d.metric("Next deadline", stamp(origin))
    if now - latest > 30 * pd.Timedelta(minutes=1):
        st.warning("Demand readings are over 30 minutes old. Check collection before using forecasts.")
    if pd.isna(last) or now - last > pd.Timedelta(minutes=75):
        st.warning("No recent acceptance receipt. Check the submission job.")
    if issues or events:
        st.caption(f"System checks · {len(issues)} receipt warnings · {len(events)} error matches in recent logs. See Operations.")

    key = st.selectbox("Building", list(NAMES), format_func=lambda k: f"{NAMES[k]} · {k.title()}")
    column = key + "_kw"
    history, ahead, api, accuracy, ops = st.tabs(["Demand","Outlook","Accepted forecasts","Accuracy","Operations"])
    with history:
        period = st.radio("History", ["24 hours","7 days","30 days","All","Custom"], horizontal=True, index=1)
        end = latest
        begin = {"24 hours":latest-24*HOUR,"7 days":latest-168*HOUR,
                 "30 days":latest-720*HOUR}.get(period, obs.index.min())
        if period == "Custom":
            dates = st.date_input("Dates (inclusive)", (begin.date(),end.date()),
                                  min_value=obs.index.min().date(), max_value=end.date())
            if len(dates)==2:
                begin = pd.Timestamp(dates[0], tz="UTC")
                end = pd.Timestamp(dates[1], tz="UTC") + 24*HOUR - pd.Timedelta(seconds=1)
            else:
                st.info("Choose an end date.")
                begin = end + HOUR
        data = obs.loc[begin:end,column]
        if data.notna().any():
            st.subheader(f"{NAMES[key]} · {data.iloc[-1]:,.1f} kW")
            st.caption(f"Last in range · Average {data.mean():.1f} kW · Peak {data.max():.1f} kW at {stamp(data.idxmax())}")
            chart([("Measured",data.asfreq("15min"),BLUE,"line")],"history")
            st.download_button("Download readings",data.to_csv(),f"{key}_demand.csv","text/csv")
        else:
            st.info("No readings in this range.")

    with ahead:
        n = st.slider("Hours ahead",1,168,48)
        st.caption(f"Forecast origin {stamp(origin)} UTC · Median of available readings at the same UTC hour one, two and three weeks ago. Missing history falls back to the last usable reading.")
        curve = outlook(obs,origin)[column].iloc[:n]
        lines = [("Seasonal forecast",curve,TEAL,"line")]
        preview = curve.to_frame("Seasonal kW")
        weather_time = pd.NaT
        try:
            nn, weather_time = models(obs,origin,now.floor("min"))
            points = nn[key].reindex(curve.index).dropna()
            if len(points):
                lines.append(("Neural network",points,GOLD,"dots"))
                preview["Neural kW"] = points
        except (OSError,KeyError,ValueError,IndexError):
            st.warning("Neural preview unavailable. Check weather history and saved model files.")
        chart(lines,"outlook")
        st.caption("Neural predictions appear at +6 and +24 hours when in range. These previews are independent of accepted API submissions.")
        with st.expander("Hourly forecast values"):
            st.dataframe(preview.round(2),width="stretch")

    with api:
        h = st.radio("Accepted horizon",[6,24],format_func=lambda v:f"{v} hours", horizontal=True)
        selected = accepted[(accepted.building==key)&(accepted.hours==h)].sort_values("target").set_index("target")
        if selected.empty:
            st.info("No accepted receipts for this selection.")
        else:
            selected["actual"] = obs[column].reindex(selected.index)
            selected["error"] = selected.forecast - selected.actual
            st.subheader("API accepted vs. actual")
            st.caption("Matched by target hour · Error is accepted minus actual in kW. Blank actuals are pending or missing.")
            chart([("Actual",selected.actual,BLUE,"line"),("API accepted",selected.forecast,GOLD,"dash")],"receipt")
            table = selected[["origin","accepted","model","forecast","actual","error","receipt"]].sort_index(ascending=False)
            st.dataframe(table.round({"forecast":2,"actual":2,"error":2}),width="stretch")
            st.download_button("Download matched forecasts",table.to_csv(),f"{key}_{h}h.csv","text/csv")

    with accuracy:
        days = st.radio("Evaluation window (days)",[1,3,7,14,30],index=2,horizontal=True)
        start = now - days*24*HOUR
        scores = evaluate(obs,accepted,start,now)
        count, eligible = scores.Scored.sum(), scores.Eligible.sum()
        st.caption(f"All buildings · Round origins from {start:%d %b %Y %H:%M} to {now:%d %b %Y %H:%M} UTC")
        a,b,c,d = st.columns(4)
        a.metric("Scored predictions",f"{count:,} / {eligible:,}")
        b.metric("Local coverage",f"{count/eligible:.1%}" if eligible else "—")
        mae = (scores["MAE (kW)"]*scores.Scored).sum()
        mse = (scores["RMSE (kW)"]**2*scores.Scored).sum()
        c.metric("MAE",f"{mae/count:.2f} kW" if count else "—")
        d.metric("RMSE",f"{(mse/count)**0.5:.2f} kW" if count else "—")
        scores["Coverage"] = scores.Coverage.map(lambda v: "—" if pd.isna(v) else f"{v:.1%}")
        st.dataframe(scores.round(2),hide_index=True,width="stretch",height=395)
        st.caption("Local estimate from accepted receipts. Eligible targets require a scorable reading. Missing submissions reduce coverage. Pending and excluded targets do not affect errors. Team registration time, unavailable local receipts and API scoring delays may explain differences.")
        st.link_button("Open course scoreboard","https://math637-scoreboard.dominique637.workers.dev")
    with ops:
        st.subheader("Collection and submission")
        st.write(f"Next round opens {stamp(origin - pd.Timedelta(minutes=15))} UTC and closes strictly before {stamp(origin)} UTC.")
        st.write(f"Latest weather forecast received · {stamp(weather_time)} UTC")
        if pd.isna(weather_time) or now-weather_time > 2*HOUR:
            st.warning("Weather forecast data are unavailable or more than two hours old.")
        if len(accepted):
            row = accepted.loc[accepted.accepted.idxmax()]
            st.write(f"Latest accepted round · {stamp(row.origin)} UTC · {row.model}")
            st.code(row.receipt)
        pending = [p.name for p in SUB.glob("*_forecast.json")
                   if not p.with_name(p.name.replace("_forecast","_receipt")).exists()]
        for issue in issues:
            st.warning(issue)
        if pending:
            st.warning(f"{len(pending)} saved bundles without receipts. Latest file: {max(pending)}")
        st.subheader("Recent log checks")
        if events:
            st.dataframe(pd.DataFrame(events,columns=["Job","Log timestamp","Error marker"]),hide_index=True)
        else:
            st.info("No error markers in the available log tails.")
        if missing:
            st.warning("Logs unavailable for " + ", ".join(missing))
        st.caption("Checks the last 100 KB per log. Entries can include resolved failures. Raw log contents stay on the server. Deadlines use the server UTC clock. This dashboard does not run scheduled jobs.")


dashboard()
