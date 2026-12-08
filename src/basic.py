# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

BUILDINGS = ["classroom", "residence", "laboratory", "recreation", "library"]
N_LAST = 5
DAMPING = 0.9
def load_recent(csv_path, n=N_LAST):
    df = pd.read_csv(csv_path)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("cursor")
    return df

def infer_step(timestamps):
    diffs = timestamps.diff().dropna()
    if diffs.empty or diffs.median() <= pd.Timedelta(0):
        return pd.Timedelta(minutes=15)
    return diffs.median()

def damped_trend_forecast(values, steps, damping=DAMPING):
    x = np.arange(len(values))
    slope, _ = np.polyfit(x, values, 1)
    last = values[-1]
    h = np.arange(1, steps + 1)
    if damping == 1.0:
        cum = h.astype(float)
    else:
        cum = damping * (1 - damping**h) / (1 - damping)

    return np.clip(last + slope * cum, 0, None)


def forecast_demand(csv_path):
    df = load_recent(csv_path)
    step = infer_step(df["timestamp_utc"].tail(N_LAST))
    steps_per_hour = pd.Timedelta(hours=1) / step

    horizons = {"6h": int(round(6 * steps_per_hour)),
                "24h": int(round(24 * steps_per_hour))}

    last_time = df["timestamp_utc"].iloc[-1]
    future_index = {
        name: pd.date_range(last_time + step, periods=n, freq=step)
        for name, n in horizons.items()
    }

    forecasts = {name: pd.DataFrame(index=idx) for name, idx in future_index.items()}
    for b in BUILDINGS:
        recent = df[f"{b}_kw"].dropna().tail(N_LAST).to_numpy(dtype=float)
        if len(recent) < 2:
            raise ValueError(f"Not enough data for {b}.")
        for name, n in horizons.items():
            forecasts[name][f"{b}_kw"] = damped_trend_forecast(recent, n)

    for f in forecasts.values():
        f["total_kw"] = f[[f"{b}_kw" for b in BUILDINGS]].sum(axis=1)
        f.index.name = "timestamp_utc"

    return forecasts

if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent.parent
    csv_path = project_dir / "data" / "campus_energy_observations.csv"

    forecasts = forecast_demand(csv_path)

    for name, f in forecasts.items():
        out = project_dir / "data" / f"forecast_next_{name}.csv"
        f.to_csv(out)
        print(f"\nNext {name} ({len(f)} steps) -> {out}")
        print(f.head())
