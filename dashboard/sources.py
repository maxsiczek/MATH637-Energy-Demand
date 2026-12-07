"""
sources.py - reads the pipeline's CSV files, whatever their layout, and turns them into
the dashboard's standard tables. No Streamlit in here (so check_sources.py can use it too).

How it works:
  1. data_sources.toml says where each table's file(s) are and what the columns are called.
  2. Each file is read leniently: lines that can't be parsed are skipped, so a file that is
     being written right now never breaks the dashboard.
  3. Columns are renamed to the dashboard's names; times become UTC; building names become
     API ids; wide files (one column per building) become one row per building.
  4. Anything missing or wrong is reported as a "problem" (shown in the sidebar and by
     check_sources.py) instead of crashing.

The demo data (dashboard/demo_data) always uses the dashboard's default format.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_DIR = DASHBOARD_DIR.parent
CONFIG_PATH = DASHBOARD_DIR / "data_sources.toml"
DEMO_DIR = DASHBOARD_DIR / "demo_data"

BUILDINGS = ["classroom", "residence", "laboratory", "recreation", "library"]
BASELINE_VERSION = "baseline-week"
WEEK = pd.Timedelta(hours=168)

# The dashboard's standard tables: required columns, optional columns, and their types.
STANDARD = {
    "observations": dict(required=["timestamp_utc", "building_id", "demand_kw"],
                         optional=["scorable", "quality", "published_at_utc"],
                         times=["timestamp_utc", "published_at_utc"], numbers=["demand_kw"]),
    "weather": dict(required=["timestamp_utc", "temperature_c"], optional=[],
                    times=["timestamp_utc"], numbers=["temperature_c"]),
    "forecasts": dict(required=["run_time_utc", "building_id", "demand_kw"],
                      optional=["horizon_hours", "target_time_utc", "model_version", "lower", "upper"],
                      times=["run_time_utc", "target_time_utc"],
                      numbers=["demand_kw", "horizon_hours", "lower", "upper"]),
    "submissions": dict(required=["origin_time"],
                        optional=["status", "model_version", "submission_id", "accepted_at",
                                  "first_attempt_at", "error_message"],
                        times=["origin_time", "accepted_at", "first_attempt_at"], numbers=[]),
    "predictions": dict(required=["origin_time", "building_id", "demand_kw"],
                        optional=["horizon_hours", "target_time_utc", "submission_id", "model_version"],
                        times=["origin_time", "target_time_utc"], numbers=["demand_kw", "horizon_hours"]),
    "scoreboard": dict(required=["fetched_at", "building_id", "horizon_hours"],
                       optional=["mae", "rmse", "coverage", "n_scored", "period_start", "period_end",
                                 "expected_predictions", "missing_predictions", "excluded_predictions",
                                 "baseline_mae"],
                       times=["fetched_at", "period_start", "period_end"],
                       numbers=["horizon_hours", "mae", "rmse", "coverage", "n_scored", "expected_predictions",
                                "missing_predictions", "excluded_predictions", "baseline_mae"]),
    "errors": dict(required=["logged_at", "message"], optional=["component", "level"],
                   times=["logged_at"], numbers=[]),
    "heartbeat": dict(required=["component", "last_success_at"],
                      optional=["last_attempt_at", "last_status", "note", "api_quota_left_day"],
                      times=["last_success_at", "last_attempt_at"], numbers=["api_quota_left_day"]),
}
DEFAULT_FILES = {"observations": "observations.csv", "weather": "weather_observations.csv",
                 "forecasts": "forecasts/*.csv", "submissions": "submissions.csv",
                 "predictions": "submitted_predictions.csv", "scoreboard": "scoreboard_snapshots.csv",
                 "errors": "error_log.csv", "heartbeat": "heartbeat.csv"}


def columns_of(table: str) -> list[str]:
    s = STANDARD[table]
    return s["required"] + s["optional"]


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def default_config() -> dict:
    """The dashboard's own format (used for the demo data)."""
    cfg = {"data_folder": str(DEMO_DIR), "naive_timezone": "UTC",
           "building_names": {"gore hall": "classroom", "brown hall": "residence", "building x": "laboratory",
                              "lil bob gym": "recreation", "morris library": "library"}}
    for t in STANDARD:
        cfg[t] = {"file": DEFAULT_FILES[t], "columns": {c: c for c in columns_of(t)}}
    cfg["observations"].update(layout="long", wide_column="{building}_kw")
    cfg["submissions"]["accepted_values"] = ["accepted"]
    return cfg


def load_config(path: Path = CONFIG_PATH) -> dict:
    """data_sources.toml merged over the defaults (so a missing entry falls back to the default)."""
    cfg = default_config()
    cfg["data_folder"] = "data/live"
    if path.exists():
        with open(path, "rb") as fh:
            user = tomllib.load(fh)
        for key, value in user.items():
            if isinstance(value, dict) and key in cfg and isinstance(cfg[key], dict):
                merged = dict(cfg[key])
                for k, v in value.items():
                    merged[k] = {**merged.get(k, {}), **v} if isinstance(v, dict) and k == "columns" else v
                cfg[key] = merged
            else:
                cfg[key] = value
    return cfg


def data_folder(cfg: dict) -> Path:
    """M637_DATA_DIR if set, else data_folder from the settings (relative to the repo)."""
    folder = Path(os.environ.get("M637_DATA_DIR") or cfg.get("data_folder", "data/live"))
    return folder if folder.is_absolute() else REPO_DIR / folder


def files_for(table: str, cfg: dict, folder: Path) -> list[Path]:
    pattern = (cfg.get(table) or {}).get("file", "")
    if not pattern:
        return []
    if any(ch in pattern for ch in "*?["):
        return sorted(p for p in folder.glob(pattern) if p.is_file() and not p.name.startswith("."))
    p = folder / pattern
    return [p] if p.exists() else []


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def to_utc(series: pd.Series, naive_tz: str = "UTC") -> pd.Series:
    """Text or datetime values -> UTC timestamps. Values without a zone are read in naive_tz."""
    if series.empty:
        return pd.to_datetime(series, utc=True)
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = series
    else:
        try:
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
        except (ValueError, TypeError):
            parsed = None
    if parsed is not None and pd.api.types.is_datetime64_any_dtype(parsed):
        if parsed.dt.tz is None:
            return parsed.dt.tz_localize(naive_tz, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        return parsed.dt.tz_convert("UTC")
    # mixed: some values with a zone, some without
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")
    for i, v in series.items():
        try:
            ts = pd.Timestamp(v)
            if ts.tzinfo is None:
                ts = ts.tz_localize(naive_tz, ambiguous="NaT", nonexistent="NaT")
            out[i] = ts.tz_convert("UTC") if not pd.isna(ts) else pd.NaT
        except (ValueError, TypeError):
            pass
    return out


def to_bool(series: pd.Series) -> pd.Series:
    mapping = {"true": True, "1": True, "yes": True, "y": True, "t": True,
               "false": False, "0": False, "no": False, "n": False, "f": False}
    return series.map(lambda v: v if isinstance(v, (bool, np.bool_)) else mapping.get(str(v).strip().lower(), np.nan))


def to_building(series: pd.Series, names: dict) -> pd.Series:
    lookup = {k.strip().lower(): v for k, v in (names or {}).items()}
    lookup.update({b: b for b in BUILDINGS})
    return series.map(lambda v: lookup.get(str(v).strip().lower(), str(v).strip().lower()) if pd.notna(v) else v)


def read_csv_safely(path: Path) -> pd.DataFrame:
    """Read a CSV, skipping unreadable lines; empty table for an empty file. One retry
    covers a file being replaced at that moment."""
    for attempt in (1, 2):
        try:
            return pd.read_csv(path, on_bad_lines="skip", skipinitialspace=True)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            if attempt == 2:
                raise
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# One file -> standard table
# ---------------------------------------------------------------------------
def standardize(table: str, raw: pd.DataFrame, cfg: dict, source: str = "") -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    Rename, convert and check one raw table. Returns (table, problems, notes).
    problems = the table can't be used as configured; notes = minor things (skipped rows, ...).
    """
    spec, tcfg = STANDARD[table], cfg.get(table) or {}
    mapping = tcfg.get("columns", {})
    tz = cfg.get("naive_timezone", "UTC")
    problems, notes = [], []
    where = f" in {source}" if source else ""
    empty = pd.DataFrame(columns=columns_of(table))

    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Wide readings: one demand column per building -> one row per building
    if table == "observations" and tcfg.get("layout", "long") == "wide":
        pattern = tcfg.get("wide_column", "{building}_kw")
        wide_cols = {pattern.format(building=b): b for b in BUILDINGS}
        found = [c for c in wide_cols if c in df.columns]
        missing = [c for c in wide_cols if c not in df.columns]
        if missing:
            problems.append(f"wide layout: columns {missing} not found{where} (setting wide_column = '{pattern}')")
        if not found:
            return empty, problems, notes
        ts_col = mapping.get("timestamp_utc", "timestamp_utc")
        keep = [mapping.get(c, c) for c in ("timestamp_utc", "scorable", "quality", "published_at_utc")]
        keep = [c for c in keep if c and c in df.columns]
        if ts_col not in df.columns:
            problems.append(f"required column '{ts_col}' (timestamp_utc) not found{where}")
            return empty, problems, notes
        df = df.melt(id_vars=keep, value_vars=found, var_name="_wide", value_name="demand_kw")
        df["building_id"] = df.pop("_wide").map(wide_cols)
        mapping = {**mapping, "building_id": "building_id", "demand_kw": "demand_kw"}

    # Rename their columns to the dashboard's names
    out = pd.DataFrame(index=df.index)
    for col in columns_of(table):
        theirs = mapping.get(col, col)
        if theirs and theirs in df.columns:
            out[col] = df[theirs]
        elif col in spec["required"]:
            derivable = (col in ("horizon_hours", "target_time_utc"))
            if not derivable:
                problems.append(f"required column '{theirs or col}' ({col}) not found{where}; "
                                f"columns there: {list(df.columns)[:12]}")
        elif theirs and theirs != col:
            notes.append(f"optional column '{theirs}' ({col}) not found{where}")
    if problems:
        return empty, problems, notes
    for col in columns_of(table):
        if col not in out:
            out[col] = np.nan

    # Types
    for col in spec["times"]:
        out[col] = to_utc(out[col], tz)
    for col in spec["numbers"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "building_id" in out:
        out["building_id"] = to_building(out["building_id"], cfg.get("building_names"))
        allowed = set(BUILDINGS) | ({"all"} if table == "scoreboard" else set())
        unknown = sorted(set(out["building_id"].dropna()) - allowed)
        if unknown:
            problems.append(f"unknown building names {unknown[:5]}{where}: add them under [building_names]")
            out = out[out["building_id"].isin(allowed)]

    # Table-specific fill-ins
    if table == "observations":
        out["scorable"] = to_bool(out["scorable"]).fillna(True).astype(bool)
    if table in ("forecasts", "predictions"):
        start = "run_time_utc" if table == "forecasts" else "origin_time"
        no_h, no_t = out["horizon_hours"].isna(), out["target_time_utc"].isna()
        if (no_h & no_t).all() and len(out):
            problems.append(f"neither horizon_hours nor target_time_utc found{where}")
            return empty, problems, notes
        out.loc[no_h, "horizon_hours"] = ((out["target_time_utc"] - out[start]).dt.total_seconds() / 3600)[no_h]
        out.loc[no_t, "target_time_utc"] = (out[start] + pd.to_timedelta(out["horizon_hours"], unit="h"))[no_t]
        out["horizon_hours"] = out["horizon_hours"].round()
    if table == "forecasts":
        out["model_version"] = out["model_version"].fillna("model").astype(str)
    if table == "submissions":
        accepted_values = {str(v).strip().lower() for v in tcfg.get("accepted_values", ["accepted"])}
        raw_status = out["status"].astype("string").str.strip().str.lower()
        out["status"] = np.where(out["status"].isna(), "accepted",
                                 np.where(raw_status.isin(accepted_values), "accepted", raw_status))
        out["accepted_at"] = out["accepted_at"].fillna(out["first_attempt_at"]).fillna(out["origin_time"])
    if table == "errors":
        lvl = out["level"].astype("string").str.lower()
        out["level"] = np.where(lvl.str.contains("warn", na=False), "warning", "error")
        out["component"] = out["component"].fillna("other").astype(str)
    if table == "heartbeat":
        st_ = out["last_status"].astype("string").str.lower()
        out["last_status"] = np.where(st_.isin(["failed", "fail", "error", "false", "0"]), "failed", "ok")
        out["last_attempt_at"] = out["last_attempt_at"].fillna(out["last_success_at"])

    # Drop rows whose required values couldn't be read (e.g. a half-written last line)
    need = [c for c in spec["required"] if c in out.columns]
    bad = out[need].isna().any(axis=1)
    if bad.any():
        notes.append(f"{int(bad.sum())} row(s) skipped{where}: missing or unreadable {need}")
        out = out[~bad]
    return out[columns_of(table)].reset_index(drop=True), problems, notes


def baseline_week(origin: pd.Timestamp, obs: pd.DataFrame, buildings=None) -> pd.DataFrame:
    """
    Same time last week for one round: for each building and horizon 1-168, the reading
    168 h before the target, using only readings available before the origin (published
    before it, if publication times are known); otherwise the newest earlier reading.
    """
    known = obs[(obs["timestamp_utc"] < origin) & obs["demand_kw"].notna()]
    if "published_at_utc" in known and known["published_at_utc"].notna().any():
        known = known[known["published_at_utc"].isna() | (known["published_at_utc"] < origin)]
    rows = []
    for b in buildings or BUILDINGS:
        s = known[known["building_id"] == b].set_index("timestamp_utc")["demand_kw"].sort_index()
        if s.empty:
            continue
        s = s[~s.index.duplicated(keep="last")]
        latest = float(s.iloc[-1])
        targets = origin + pd.to_timedelta(np.arange(1, 169), unit="h")
        week_ago = s.reindex(targets - WEEK).to_numpy()
        vals = np.where(np.isnan(week_ago), latest, week_ago)
        rows.append(pd.DataFrame(dict(run_time_utc=origin, model_version=BASELINE_VERSION, building_id=b,
                                      horizon_hours=np.arange(1, 169), target_time_utc=targets, demand_kw=vals,
                                      lower=np.nan, upper=np.nan)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns_of("forecasts"))
