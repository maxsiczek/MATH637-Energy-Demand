"""Read local collection artifacts. Never call submission or training routines."""
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUB = DATA / "submissions"
sys.path.insert(0, str(ROOT / "src"))
import train_6h_nn as six
import train_24h_nn as day

NAMES = {"classroom": "Gore Hall", "residence": "Brown Hall",
         "laboratory": "Building X", "recreation": "Lil Bob Gym", "library": "Morris Library"}
HOUR = pd.Timedelta(hours=1)


def receipts():
    rows, issues = [], []
    expected = {(b, h) for b in NAMES for h in (6, 24)}
    for path in sorted(SUB.glob("*_receipt.json")):
        try:
            r = json.loads(path.read_text())
            origin = pd.to_datetime(r["origin_time"], utc=True)
            stamp = pd.to_datetime(r["submitted_at"], utc=True)
            bundle = [(p["building_id"], p["horizon_hours"], float(p["demand_kw"]))
                      for p in r["predictions"]]
            if (len(bundle) != 10 or {(b,h) for b,h,_ in bundle} != expected
                    or any(not 0 <= v <= 100000 for _,_,v in bundle)
                    or pd.isna(origin) or pd.isna(stamp) or not r["submission_id"]):
                raise ValueError
            entries = [(origin, stamp, b, h, origin + h * HOUR, v, r["model_version"],
                        r["submission_id"]) for b,h,v in bundle]
            rows.extend(entries)
        except (ValueError, KeyError, TypeError, OSError):
            issues.append(f"Unreadable receipt · {path.name}")
    df = pd.DataFrame(rows, columns=["origin","accepted","building","hours","target",
                                     "forecast","model","receipt"])
    for col in ("origin","accepted","target"):
        df[col] = pd.to_datetime(df[col], utc=True)
    return df.drop_duplicates(["origin","building","hours"]), issues


def evaluate(obs, accepted, start, end):
    """Enumerate eligible target readings even for hours without a receipt."""
    hourly = obs.loc[(obs.index == obs.index.floor("h")) & obs.scorable.eq(True)]
    frames = []
    for b in NAMES:
        actual = hourly[b + "_kw"].dropna()
        for h in (6, 24):
            origins = actual.index - h * HOUR
            expected = origins[(origins >= start) & (origins < end)]
            group = accepted[(accepted.building == b) & (accepted.hours == h)]
            errors = group.set_index("origin").forecast.reindex(expected).astype(float)
            errors = errors - actual.reindex(expected + h * HOUR).to_numpy()
            errors = errors.dropna()
            frames.append([NAMES[b], f"{h} h", len(expected), len(errors),
                           len(errors)/len(expected) if len(expected) else np.nan,
                           errors.abs().mean(), np.sqrt((errors**2).mean())])
    return pd.DataFrame(frames, columns=["Building","Horizon","Eligible","Scored",
                                          "Coverage","MAE (kW)","RMSE (kW)"])


def outlook(obs, origin):
    # At +168 h the previous week's matching reading may still be unpublished.
    idx = pd.date_range(origin + HOUR, periods=168, freq="h")
    cols = [b + "_kw" for b in NAMES]
    history = obs.loc[obs.scorable.eq(True), cols]
    weeks = [history.reindex(idx - n * 168 * HOUR).set_axis(idx) for n in (1, 2, 3)]
    result = pd.concat(weeks).groupby(level=0).median()
    return result.fillna(history.ffill().iloc[-1]) if len(history) else result


def neural(obs, origin, now):
    weather = pd.read_csv(DATA / "weather_forecasts.csv", usecols=["valid_at","received_at","temperature_c"])
    for col in ("valid_at","received_at"):
        weather[col] = pd.to_datetime(weather[col], utc=True)
    weather = weather[weather.received_at <= now]
    rows = []
    for h, mod in [(6, six), (24, day)]:
        target = origin + h * HOUR
        x = mod.features(obs, weather, pd.DatetimeIndex([target]))
        with np.load(ROOT / f"models/demand_{h}h_nn.npz") as model:
            if model["horizon_hours"].item() != h or list(model["buildings"]) != list(NAMES):
                raise ValueError("Unexpected network")
            rows.append(pd.Series(six.predict(model, x)[0], index=NAMES, name=target))
    return pd.DataFrame(rows), weather.received_at.max()


def diagnostics():
    # Keep raw log lines private. Display only recognized error types.
    events, missing = [], []
    for label, path in [("Demand", Path.home()/"collection.log"),
                        ("Weather", Path.home()/"weather.log"),
                        ("Submission", Path.home()/"submission.log"),
                        ("API receipt", SUB/"submission.log")]:
        try:
            with path.open("rb") as f:
                f.seek(max(0, path.stat().st_size - 100000))
                lines = f.read().decode(errors="replace").splitlines()
        except OSError:
            missing.append(label)
            continue
        for line in lines:
            match = re.search(r"HTTP [45]\d\d|\b[\w.]*Error\b|\bfailed\b|timeout|exception|traceback", line, re.I)
            if match:
                stamp = re.match(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d", line)
                events.append((label, stamp[0] if stamp else "Time unavailable", match[0]))
    return events, missing
