"""
data.py - the dashboard's DATA LAYER. Pages get every table from here and never open
files themselves. All file and column details live in data_sources.toml and sources.py.

Which data is shown:
  live  - the pipeline's CSV files in data_folder (data_sources.toml) or M637_DATA_DIR
  demo  - made-up data in dashboard/demo_data (python dashboard/make_demo_data.py),
          shown when there are no live readings yet, or when the address ends with
          ?demo=1 (presentation fallback; ?demo=0 switches back)

Whatever the pipeline doesn't provide, the dashboard fills in where it safely can:
  - no baseline runs        -> "same time last week" is calculated from the readings
  - no heartbeat file       -> each program's last run is estimated from its file's update time
  - no predictions file     -> accepted values are taken from the forecast run of that round
Files are re-read only when they change (their modification time is part of the cache key).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import sources as src

BUILDINGS = src.BUILDINGS
BASELINE_VERSION = src.BASELINE_VERSION
WEEK = src.WEEK
RECENT_DAYS = 30

BUILDING_NAMES = {  # display name first, then the API id
    "classroom": "Gore Hall · classroom",
    "residence": "Brown Hall · residence",
    "laboratory": "Building X · laboratory",
    "recreation": "Lil Bob Gym · recreation",
    "library": "Morris Library · library",
}
BUILDING_COLORS = {
    "classroom": "#2a78b5",
    "residence": "#d9822b",
    "laboratory": "#3a9d5d",
    "recreation": "#c4443c",
    "library": "#7b5ea7",
}
TABLE_LABELS = {"observations": "Demand readings", "weather": "Weather", "forecasts": "Model forecasts",
                "submissions": "Submitted bundles", "predictions": "Submitted predictions",
                "scoreboard": "API scoreboard", "errors": "Problem log", "heartbeat": "Program heartbeats"}


# ===========================================================================
# Settings and source folder
# ===========================================================================

def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


@st.cache_data(show_spinner=False)
def _live_config(toml_mtime: float) -> dict:
    return src.load_config()


def live_config() -> dict:
    return _live_config(_mtime(src.CONFIG_PATH))


def demo_forced():
    """True when the dashboard was opened with ?demo=1 (remembered while browsing; ?demo=0 resets)."""
    try:
        flag = st.query_params.get("demo")
        if flag in ("1", "0"):
            st.session_state["_force_demo"] = flag == "1"
        return bool(st.session_state.get("_force_demo", False))
    except Exception:
        return False


def _live_has_readings() -> bool:
    cfg = live_config()
    return bool(src.files_for("observations", cfg, src.data_folder(cfg)))


def demo_mode():
    return demo_forced() or not _live_has_readings()


def _active():
    """(config, folder, cache key) for the data currently shown."""
    if demo_mode():
        cfg = src.default_config()
        return cfg, src.DEMO_DIR, "demo"
    cfg = live_config()
    return cfg, src.data_folder(cfg), f"live-{_mtime(src.CONFIG_PATH)}"


def live_folder() -> Path:
    return src.data_folder(live_config())


# ===========================================================================
# Loading (cached per file; re-read when the file changes)
# ===========================================================================

@st.cache_data(show_spinner=False, max_entries=512)
def _std_file(table: str, path: str, mtime: float, key: str):
    cfg = src.default_config() if key == "demo" else live_config()
    try:
        raw = src.read_csv_safely(Path(path))
    except Exception as exc:
        return pd.DataFrame(columns=src.columns_of(table)), [f"can't read {Path(path).name}: {exc}"], []
    return src.standardize(table, raw, cfg, Path(path).name)


def table_info(table: str):
    """(table, files, problems, notes) for one standard table."""
    cfg, folder, key = _active()
    files = src.files_for(table, cfg, folder)
    parts, problems, notes = [], [], []
    for f in files:
        df, p, n = _std_file(table, str(f), _mtime(f), key)
        parts.append(df)
        problems += p
        notes += n
    # Leave out empty parts (e.g. a file that couldn't be read): concatenating them would turn
    # time columns into plain text and break the pages.
    parts = [p for p in parts if not p.empty]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=src.columns_of(table))
    return df, files, problems, notes


def _load(table: str) -> pd.DataFrame:
    return table_info(table)[0]


def source_report() -> pd.DataFrame:
    """One row per table: configured file, files found, rows, problems - for the sidebar and Status page."""
    cfg, folder, _ = _active()
    rows = []
    for t in src.STANDARD:
        df, files, problems, notes = table_info(t)
        pattern = (cfg.get(t) or {}).get("file", "")
        state = ("not set up" if not pattern else "file not found" if not files
                 else "problem" if problems else "ok")
        rows.append(dict(table=t, label=TABLE_LABELS[t], file=pattern, files=len(files), rows=len(df),
                         state=state, problems="; ".join(problems), notes="; ".join(notes[:3])))
    return pd.DataFrame(rows)


# ===========================================================================
# PUBLIC FUNCTIONS used by the pages
# ===========================================================================

def load_observations():
    """Columns: timestamp_utc, building_id, demand_kw, scorable, quality, published_at_utc."""
    df = _load("observations")
    df = df.drop_duplicates(["timestamp_utc", "building_id"], keep="last")
    return df.sort_values(["building_id", "timestamp_utc"]).reset_index(drop=True)


def load_weather():
    """Columns: timestamp_utc, temperature_c."""
    return _load("weather").drop_duplicates("timestamp_utc", keep="last").sort_values("timestamp_utc") \
        .reset_index(drop=True)


def _forecasts():
    fc = _load("forecasts")
    if fc.empty:
        return fc
    return fc.drop_duplicates(["run_time_utc", "model_version", "building_id", "horizon_hours"], keep="last")


def list_forecast_runs():
    """One row per run, newest first; model runs before the baseline run of the same round.
    Columns: run_time_utc, model_version, is_baseline."""
    fc = _forecasts()
    if fc.empty:
        return pd.DataFrame(columns=["run_time_utc", "model_version", "is_baseline"])
    runs = fc[["run_time_utc", "model_version"]].drop_duplicates()
    runs = runs[runs["run_time_utc"] >= runs["run_time_utc"].max() - pd.Timedelta(days=RECENT_DAYS)].copy()
    runs["is_baseline"] = runs["model_version"] == BASELINE_VERSION
    return runs.sort_values(["run_time_utc", "is_baseline", "model_version"],
                            ascending=[False, True, True]).reset_index(drop=True)


def load_forecast_run(run_time_utc, model_version):
    """All rows of one run. For the baseline: the pipeline's baseline run if it exists,
    else calculated here from the readings (same time last week, no look-ahead)."""
    fc = _forecasts()
    rows = fc[(fc["run_time_utc"] == run_time_utc) & (fc["model_version"] == model_version)] if not fc.empty else fc
    if rows.empty and model_version == BASELINE_VERSION:
        obs = load_observations()
        return src.baseline_week(pd.Timestamp(run_time_utc), obs) if not obs.empty else rows
    return rows.sort_values(["building_id", "target_time_utc"]).reset_index(drop=True)


def load_model_forecasts():
    """Troubleshooting only: the runs of the newest round."""
    fc = _forecasts()
    return fc[fc["run_time_utc"] == fc["run_time_utc"].max()] if not fc.empty else fc


def load_submissions():
    """One row per round (its last accepted attempt, else the last row written), last RECENT_DAYS days.
    Columns: origin_time, status ('accepted' or their own word), model_version, submission_id,
    accepted_at, first_attempt_at, error_message."""
    subs = _load("submissions")
    if subs.empty:
        return subs
    # One row per round. If any attempt for a round was accepted, keep the last accepted one
    # (a later rejected retry doesn't undo an acceptance); otherwise keep the last row written.
    subs = subs.assign(_ok=subs["status"] == "accepted").sort_values("_ok", kind="stable")
    subs = subs.groupby("origin_time", as_index=False, sort=False).tail(1).drop(columns="_ok")
    subs["model_version"] = subs["model_version"].fillna("unknown").astype(str)
    subs = subs[subs["origin_time"] >= subs["origin_time"].max() - pd.Timedelta(days=RECENT_DAYS)]
    return subs.sort_values("origin_time").reset_index(drop=True)


def load_submitted_predictions():
    """The submitted 6 h / 24 h predictions. If the pipeline doesn't save them separately,
    they are taken from the forecast run that matches each accepted bundle."""
    preds = _load("predictions")
    if not preds.empty:
        return preds.drop_duplicates(["origin_time", "building_id", "horizon_hours"], keep="last")
    subs, fc = load_submissions(), _forecasts()
    if subs.empty or fc.empty:
        return preds
    acc = subs[subs["status"] == "accepted"][["origin_time", "model_version", "submission_id"]]
    picked = fc[fc["horizon_hours"].isin([6, 24])].merge(
        acc, left_on=["run_time_utc", "model_version"], right_on=["origin_time", "model_version"])
    return picked[["origin_time", "building_id", "horizon_hours", "target_time_utc", "demand_kw",
                   "submission_id", "model_version"]].reset_index(drop=True)


_ACCEPTED_COLS = ["origin_time", "building_id", "horizon_hours", "target_time_utc",
                  "model_version", "submission_id", "accepted_at",
                  "forecast_kw", "actual_kw", "scorable", "is_scored",
                  "error_kw", "abs_error_kw", "baseline_kw", "baseline_error_kw",
                  "baseline_abs_error_kw", "state"]


def load_accepted_vs_actual():
    """
    Each accepted prediction next to the actual demand at its target time (Accepted and
    Accuracy pages). Accepted =its round's bundle is accepted (or, without a submissions
    file, every saved prediction). Baseline = the reading 168 h before the target, if it
    was available before the origin; otherwise the latest reading available before the
    origin (the API scoreboard's rule). 'scored' follows the API: a target with no reading,
    or scorable = False, is not scored.
    """
    preds, subs = load_submitted_predictions(), load_submissions()
    if preds.empty:
        return pd.DataFrame(columns=_ACCEPTED_COLS)
    df = preds.rename(columns={"demand_kw": "forecast_kw"}).copy()
    if not subs.empty:
        acc = subs[subs["status"] == "accepted"][["origin_time", "model_version", "submission_id", "accepted_at"]]
        df = df.merge(acc, on="origin_time", how="inner", suffixes=("", "_sub"))
        for c in ("model_version", "submission_id"):
            df[c] = df[c].fillna(df[f"{c}_sub"])
    else:
        df["accepted_at"] = df["origin_time"]
    df["model_version"] = df["model_version"].fillna("unknown").astype(str)
    df["submission_id"] = df["submission_id"].fillna("–").astype(str)

    obs = load_observations()
    actual = obs[["timestamp_utc", "building_id", "demand_kw", "scorable"]].rename(
        columns={"timestamp_utc": "target_time_utc", "demand_kw": "actual_kw"})
    df = df.merge(actual, on=["building_id", "target_time_utc"], how="left")
    week = obs[["timestamp_utc", "building_id", "demand_kw", "published_at_utc"]].rename(
        columns={"demand_kw": "baseline_kw"})
    week["target_time_utc"] = week.pop("timestamp_utc") + WEEK
    df = df.merge(week, on=["building_id", "target_time_utc"], how="left")
    late = df["published_at_utc"].notna() & (df["published_at_utc"] >= df["origin_time"])
    df.loc[late, "baseline_kw"] = np.nan
    df = _baseline_fallback(df, obs)
    df["is_scored"] = (df["actual_kw"].notna() & (df["scorable"] != False)).astype(bool)   # noqa: E712
    df["error_kw"] = df["forecast_kw"] - df["actual_kw"]
    df["abs_error_kw"] = df["error_kw"].abs()
    df["baseline_error_kw"] = df["baseline_kw"] - df["actual_kw"]
    df["baseline_abs_error_kw"] = df["baseline_error_kw"].abs()
    df["state"] = "scored"
    df.loc[df["scorable"] == False, "state"] = "not scorable"   # noqa: E712
    df.loc[df["actual_kw"].isna(), "state"] = "awaiting actual"
    return df[_ACCEPTED_COLS].sort_values(["target_time_utc", "building_id", "horizon_hours"]) \
        .reset_index(drop=True)


def _baseline_fallback(df, obs):
    """Where the week-ago reading is missing or was published too late, use the latest
    reading available before the round's origin, as the API scoreboard does."""
    need = df["baseline_kw"].isna()
    if not need.any() or obs.empty:
        return df
    avail = obs[obs["demand_kw"].notna()][["building_id", "timestamp_utc", "demand_kw", "published_at_utc"]].copy()
    avail["available_at"] = avail["published_at_utc"].fillna(avail["timestamp_utc"]).astype("datetime64[ns, UTC]")
    avail = avail.sort_values("available_at")
    miss = df.loc[need, ["building_id", "origin_time"]].reset_index()
    miss["origin_time"] = miss["origin_time"].astype("datetime64[ns, UTC]")
    miss = miss.sort_values("origin_time")
    found = pd.merge_asof(miss, avail[["building_id", "available_at", "demand_kw"]],
                          left_on="origin_time", right_on="available_at", by="building_id",
                          allow_exact_matches=False, direction="backward")
    df.loc[found["index"].to_numpy(), "baseline_kw"] = found["demand_kw"].to_numpy()
    return df


def load_error_log():
    """Columns: logged_at, component, level ('error'/'warning'), message. Newest 500 rows."""
    return _load("errors").sort_values("logged_at", ascending=False).head(500).reset_index(drop=True)


def load_scoreboard():
    """API scoreboard rows; last 2 days of fetches."""
    df = _load("scoreboard")
    if df.empty:
        return df
    df["horizon_hours"] = df["horizon_hours"].astype(int)
    return df[df["fetched_at"] >= df["fetched_at"].max() - pd.Timedelta(days=2)].reset_index(drop=True)


def load_heartbeat():
    """One row per program. From the heartbeat file if there is one; otherwise estimated
    from when each program's data file last changed."""
    hb = _load("heartbeat")
    if not hb.empty:
        return hb.sort_values("last_attempt_at").groupby("component", as_index=False).tail(1) \
            .reset_index(drop=True)
    cfg, folder, _ = _active()
    rows = []
    for component, table in [("collect", "observations"), ("forecast", "forecasts"),
                             ("submit", "submissions"), ("scoreboard", "scoreboard")]:
        files = src.files_for(table, cfg, folder)
        if table == "submissions" and not files:
            files = src.files_for("predictions", cfg, folder)
        if files:
            t = pd.Timestamp(max(_mtime(f) for f in files), unit="s", tz="UTC")
            rows.append(dict(component=component, last_success_at=t, last_attempt_at=t, last_status="ok",
                             note="estimated from when its data file last changed", api_quota_left_day=np.nan))
    return pd.DataFrame(rows, columns=src.columns_of("heartbeat"))


def reference_now():
    """'Now' for the status page: the real clock for live data; just after the newest reading for demo."""
    if demo_mode():
        obs = load_observations()
        if not obs.empty:
            return obs["timestamp_utc"].max() + pd.Timedelta(minutes=1)
    return pd.Timestamp.now(tz="UTC")
