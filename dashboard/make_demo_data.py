"""
make_demo_data.py - builds the dashboard's DEMO data (dashboard/demo_data), used when
there are no live readings yet and for the ?demo=1 presentation fallback.

Run from the repo's top folder (with .venv active):

    python dashboard/make_demo_data.py                        # uses data/energy_history.csv
    python dashboard/make_demo_data.py path/to/history.csv    # the Canvas history file

The readings come from the Canvas history; EVERYTHING ELSE IS MADE UP (forecasts,
submissions, errors, scoreboard). Never present it as real results.

The files use the dashboard's default format (the same names data_sources.toml starts
with), so they double as an example of a format the dashboard reads without any changes.

Simulated: the last 72 hourly rounds before "now" (= just after the newest reading), a
'baseline-week' run and a model run every round ('fake-blend-v1', then 'fake-blend-v2'),
2 rounds where the model failed and the baseline was submitted, 3 missed rounds and 1
bundle rejected for being late.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sources as src  # noqa: E402

OUT = src.DEMO_DIR
history_file = Path(sys.argv[1]) if len(sys.argv) > 1 else src.REPO_DIR / "data" / "energy_history.csv"
if not history_file.exists():
    sys.exit(f"History file not found: {history_file}\n"
             "Pass its path:  python dashboard/make_demo_data.py data/<history file>.csv")
rng = np.random.default_rng(637)
DAY = pd.Timedelta(hours=24)


def iso(s):
    s = pd.to_datetime(s, utc=True)
    return s.dt.strftime("%Y-%m-%dT%H:%M:%SZ").where(s.notna(), "")


def save(df, name, time_cols):
    out = df.copy()
    for c in time_cols:
        out[c] = iso(out[c])
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)

# --- Readings and weather from the Canvas history ------------------------------------------
wide = pd.read_csv(history_file)
for c in ("timestamp_utc", "published_at_utc"):
    wide[c] = pd.to_datetime(wide[c], utc=True)
obs = wide.melt(id_vars=["timestamp_utc", "quality", "scorable", "published_at_utc"],
                value_vars=[f"{b}_kw" for b in src.BUILDINGS], var_name="building_id", value_name="demand_kw")
obs["building_id"] = obs["building_id"].str.removesuffix("_kw")
obs = obs[["timestamp_utc", "building_id", "demand_kw", "scorable", "quality", "published_at_utc"]]
save(obs, "observations.csv", ["timestamp_utc", "published_at_utc"])
save(wide[["timestamp_utc", "temperature_c"]], "weather_observations.csv", ["timestamp_utc"])

now = obs["timestamp_utc"].max() + pd.Timedelta(minutes=1)
last_origin = now.floor("h")
origins = pd.date_range(last_origin - pd.Timedelta(hours=71), last_origin, freq="h")

# --- Forecast runs: one file per run -----------------------------------------------------------
fallback = {int(i) for i in rng.choice(range(10, 60), size=2, replace=False)}
runs = {}
for i, origin in enumerate(origins):
    base = src.baseline_week(origin, obs)
    runs[(origin, src.BASELINE_VERSION)] = base
    if i not in fallback:
        version = "fake-blend-v1" if i < 36 else "fake-blend-v2"
        noise = 0.05 if version == "fake-blend-v1" else 0.03
        known = obs[(obs["timestamp_utc"] < origin) & (obs["published_at_utc"] < origin)]
        parts = []
        for b in src.BUILDINGS:
            s = known[known["building_id"] == b].set_index("timestamp_utc")["demand_kw"]
            bb = base[base["building_id"] == b].copy()
            day = s.reindex(bb["target_time_utc"] - DAY).to_numpy()
            day = np.where(np.isnan(day), float(s.iloc[-1]), day)
            kw = np.maximum(0, (0.6 * bb["demand_kw"].to_numpy() + 0.4 * day) * rng.normal(1, noise, len(bb)))
            spread = 0.05 + 0.10 * bb["horizon_hours"].to_numpy() / 168
            bb["model_version"], bb["demand_kw"] = version, kw.round(2)
            bb["lower"], bb["upper"] = (kw * (1 - spread)).round(2), (kw * (1 + spread)).round(2)
            parts.append(bb)
        runs[(origin, version)] = pd.concat(parts, ignore_index=True)
for (origin, version), run in runs.items():
    save(run, f"forecasts/{origin:%Y-%m-%dT%H}Z__{version}.csv", ["run_time_utc", "target_time_utc"])

# --- Submissions (one row per round) and the submitted predictions -------------------------------
candidates = [i for i in range(len(origins)) if i not in fallback]
missed = {int(i) for i in rng.choice(candidates, size=3, replace=False)}
late = int(rng.choice([i for i in candidates if i not in missed]))
subs, preds, errors = [], [], []
for i, origin in enumerate(origins):
    if i in missed:
        continue
    champion = "fake-blend-v1" if i < 36 else "fake-blend-v2"
    version = src.BASELINE_VERSION if i in fallback else champion
    first = origin - pd.Timedelta(minutes=7 if i in fallback else 10)
    if i in fallback:
        errors += [dict(logged_at=origin - pd.Timedelta(minutes=13), component="forecast", level="error",
                        message="Model run failed: MemoryError while building features"),
                   dict(logged_at=first, component="submit", level="warning",
                        message=f"Model run {champion} missing for {origin:%d %b %H:%M}; submitted baseline-week")]
    if i == late:
        first = origin + pd.Timedelta(minutes=2)
        subs.append(dict(origin_time=origin, status="rejected", model_version=version, submission_id=None,
                         accepted_at=pd.NaT, first_attempt_at=first, error_message="deadline_passed"))
        errors.append(dict(logged_at=first, component="submit", level="error",
                           message="409 deadline_passed: bundle rejected"))
        continue
    sub_id = f"demo-{i:04d}"
    subs.append(dict(origin_time=origin, status="accepted", model_version=version, submission_id=sub_id,
                     accepted_at=first + pd.Timedelta(seconds=1), first_attempt_at=first, error_message=None))
    run = runs[(origin, version)]
    p = run[run["horizon_hours"].isin([6, 24])][["building_id", "horizon_hours", "target_time_utc", "demand_kw"]].copy()
    p["origin_time"], p["submission_id"], p["model_version"] = origin, sub_id, version
    preds.append(p)
save(pd.DataFrame(subs), "submissions.csv", ["origin_time", "accepted_at", "first_attempt_at"])
preds = pd.concat(preds, ignore_index=True)[["origin_time", "building_id", "horizon_hours", "target_time_utc",
                                            "demand_kw", "submission_id", "model_version"]]
save(preds, "submitted_predictions.csv", ["origin_time", "target_time_utc"])

# --- Problem log and heartbeats ----------------------------------------------------------------------
for k in range(5):
    errors.append(dict(logged_at=now - pd.Timedelta(hours=40 - 7 * k), component="collect", level="warning",
                       message="HTTP 503 from /v1/observations; retried OK"))
errors += [dict(logged_at=now - pd.Timedelta(hours=12), component="submit", level="warning",
                message="HTTP 429 rate limited; waited 20 s and resent the same body"),
           dict(logged_at=now - pd.Timedelta(hours=2), component="collect", level="warning",
                message="Reading for library missing at 13:15 UTC")]
save(pd.DataFrame(errors).sort_values("logged_at"), "error_log.csv", ["logged_at"])
hb = pd.DataFrame([
    dict(component="collect", last_success_at=now - pd.Timedelta(seconds=30), last_status="ok", api_quota_left_day=4790),
    dict(component="forecast", last_success_at=last_origin - pd.Timedelta(minutes=13), last_status="ok", api_quota_left_day=4801),
    dict(component="submit", last_success_at=last_origin - pd.Timedelta(minutes=10), last_status="ok", api_quota_left_day=4795),
    dict(component="scoreboard", last_success_at=now - pd.Timedelta(minutes=11), last_status="ok", api_quota_left_day=4793)])
hb["last_attempt_at"], hb["note"] = hb["last_success_at"], ""
save(hb, "heartbeat.csv", ["last_success_at", "last_attempt_at"])

# --- Scoreboard rows in the API's shape: overall, by horizon, by building -------------------------------
period_end = last_origin + pd.Timedelta(hours=1)
targets = pd.DataFrame([dict(origin_time=o, building_id=b, horizon_hours=h, target_time_utc=o + pd.Timedelta(hours=h))
                        for o in origins for b in src.BUILDINGS for h in (6, 24)])
t = targets.merge(obs.rename(columns={"timestamp_utc": "target_time_utc"})[
    ["building_id", "target_time_utc", "demand_kw", "scorable"]], on=["building_id", "target_time_utc"])
t = t.merge(preds.rename(columns={"demand_kw": "pred"})[["origin_time", "building_id", "horizon_hours", "pred"]],
            on=["origin_time", "building_id", "horizon_hours"], how="left")
wk = obs[["timestamp_utc", "building_id", "demand_kw", "published_at_utc"]].rename(columns={"demand_kw": "base"})
wk["target_time_utc"] = wk.pop("timestamp_utc") + src.WEEK
t = t.merge(wk, on=["building_id", "target_time_utc"], how="left")
t.loc[t["published_at_utc"] >= t["origin_time"], "base"] = np.nan


def summary(d):
    e = d[d["scorable"]]
    sub = e[e["pred"].notna()]
    err = sub["pred"] - sub["demand_kw"]
    both = sub[sub["base"].notna()]
    return dict(mae=round(err.abs().mean(), 3), rmse=round(float(np.sqrt((err ** 2).mean())), 3),
                coverage=round(len(sub) / len(e), 4), n_scored=len(sub), expected_predictions=len(e),
                missing_predictions=len(e) - len(sub), excluded_predictions=int((~d["scorable"]).sum()),
                baseline_mae=round((both["base"] - both["demand_kw"]).abs().mean(), 3))


sb = [dict(building_id="all", horizon_hours=0, **summary(t))]
sb += [dict(building_id="all", horizon_hours=h, **summary(t[t["horizon_hours"] == h])) for h in (6, 24)]
sb += [dict(building_id=b, horizon_hours=0, **summary(t[t["building_id"] == b])) for b in src.BUILDINGS]
sb = pd.DataFrame(sb)
sb.insert(0, "fetched_at", now - pd.Timedelta(minutes=11))
sb["period_start"], sb["period_end"] = period_end - pd.Timedelta(days=7), period_end
save(sb, "scoreboard_snapshots.csv", ["fetched_at", "period_start", "period_end"])

print(f"Demo data written to {OUT.relative_to(src.REPO_DIR)}: {len(obs):,} readings, {len(runs)} forecast runs, "
      f"{len(subs)} bundles. Everything except the readings is made up.")
