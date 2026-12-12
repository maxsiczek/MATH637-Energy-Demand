"""Train five six-hour ridge models and preview the next round from local CSVs.

Run .venv/bin/python src/train_6h.py from the project root. Requires pandas
and numpy. No API calls. Times are UTC except for local calendar features.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUILDINGS = ["classroom", "residence", "laboratory", "recreation", "library"]
HOUR = pd.Timedelta(hours=1)
# Simulate submission at :48 before the whole-hour round.
LEAD = 6 * HOUR + pd.Timedelta(minutes=12)


def load_data():
    obs = pd.read_csv(ROOT / "data/campus_energy_observations.csv")
    weather = pd.read_csv(ROOT / "data/weather_forecasts.csv",
                          usecols=["valid_at", "received_at", "temperature_c"])
    for table, columns in [(obs, ["timestamp_utc", "published_at_utc"]),
                           (weather, ["valid_at", "received_at"])]:
        for column in columns:
            table[column] = pd.to_datetime(table[column], utc=True)
    obs = obs.drop_duplicates("timestamp_utc").set_index("timestamp_utc").sort_index()
    return obs, weather


def features(obs, weather, targets):
    cutoff = targets - LEAD
    # Match the most recently received forecast for each exact target.
    available = weather[weather.received_at <= weather.valid_at - LEAD]
    forecasts = (available.sort_values("received_at").drop_duplicates("valid_at", keep="last")
                 .set_index("valid_at").temperature_c.reindex(targets))
    local = targets.tz_convert("America/New_York")
    x = pd.DataFrame(index=targets)
    weekend = (local.day_of_week >= 5).astype(int)
    for hour in range(24):
        x[f"hour_{hour}"] = (local.hour == hour).astype(int)
        x[f"weekend_{hour}"] = x[f"hour_{hour}"] * weekend
    for day in range(7):
        x[f"day_{day}"] = (local.day_of_week == day).astype(int)

    # Fixed lags are relative to target. Mask readings published too late.
    def lag(hours):
        rows = obs.reindex(targets - hours * HOUR)
        rows.index = targets
        return rows.loc[rows.published_at_utc <= cutoff].reindex(targets)

    # Allow up to an hour of delay when the :45 reading is unavailable.
    recent = pd.merge_asof(
        pd.DataFrame({"cutoff": cutoff}),
        obs.reset_index().sort_values("published_at_utc"),
        left_on="cutoff", right_on="published_at_utc", tolerance=HOUR,
    )
    recent.index = targets
    x["observed_temp"] = recent.temperature_c
    x["forecast_temp"] = forecasts.fillna(recent.temperature_c)
    x["missing_forecast"] = forecasts.isna().astype(int)
    x["heating"] = (15 - x.forecast_temp).clip(lower=0)
    for hours in ["latest", 7, 9, 24, 48, 168]:
        rows = recent if hours == "latest" else lag(hours)
        for building in BUILDINGS:
            x[f"{building}_{hours}"] = rows[building + "_kw"]
    return x


def fit(x, y):
    # Standardize with training statistics only. Missing lags use training means.
    mean = x.mean().fillna(0)
    scale = x.std(ddof=0).replace(0, 1).fillna(1)
    z = ((x - mean) / scale).fillna(0).to_numpy()
    intercept = y.mean()
    weights = np.linalg.solve(z.T @ z + 10 * np.eye(z.shape[1]),
                              z.T @ (y - intercept).to_numpy())
    return dict(mean=mean.to_numpy(), scale=scale.to_numpy(),
                intercept=intercept.to_numpy(), weights=weights,
                features=np.array(x.columns.tolist()), buildings=np.array(BUILDINGS))


def predict(model, x):
    z = (x[list(model["features"])].to_numpy() - model["mean"]) / model["scale"]
    return np.clip(np.nan_to_num(z) @ model["weights"] + model["intercept"], 0, 100000)


def main():
    obs, weather = load_data()
    as_of = obs.published_at_utc.max()
    origin = (as_of + pd.Timedelta(minutes=12)).ceil("h")
    target = origin + 6 * HOUR
    # A preview must not use weather received after the data snapshot.
    weather = weather[weather.received_at <= as_of]
    times = pd.date_range(obs.index.min().ceil("h") + 168 * HOUR, target, freq="h")
    x = features(obs, weather, times)
    y = obs[[b + "_kw" for b in BUILDINGS]].reindex(times)
    published = obs.published_at_utc.reindex(times)
    usable = obs.scorable.reindex(times).eq(True) & y.notna().all(axis=1) & (published <= as_of)
    if usable.sum() < 200:
        raise ValueError("Need more hourly targets after the first week of lag history.")
    start = times[usable][-1] - 167 * HOUR
    train = usable & (published <= start - LEAD)
    weekly = x[[b + "_168" for b in BUILDINGS]]
    test = usable & (times >= start) & weekly.notna().all(axis=1)
    if not train.any() or not test.any():
        raise ValueError("Insufficient data for chronological evaluation.")
    model = fit(x[train], y[train])
    print(f"Train: {train.sum()} hours | Test: {test.sum()} matched hours from {start}")
    metrics = pd.DataFrame(index=BUILDINGS)
    for split, mask in [("train", train), ("test", test)]:
        errors = predict(model, x[mask]) - y[mask].to_numpy()
        metrics[f"{split}_MAE"] = np.abs(errors).mean(axis=0)
        metrics[f"{split}_RMSE"] = np.sqrt((errors ** 2).mean(axis=0))
    baseline = weekly[test].to_numpy() - y[test].to_numpy()
    metrics["weekly_test_MAE"] = np.abs(baseline).mean(axis=0)
    print("Demand errors (kW)")
    print(metrics.to_string(float_format="{:.2f}".format))

    # Use the same training-only fit as the metrics, before refitting for deployment.
    weights = pd.DataFrame(model["weights"], index=model["features"], columns=BUILDINGS)
    print("\nTop 5 training features by absolute standardized ridge coefficient")
    print("Signed coefficients in kW per one standard deviation of each feature")
    for building, coefficients in weights.items():
        top = coefficients.abs().nlargest(5).index
        print(f"\n{building}")
        print(coefficients.loc[top].to_string(float_format="{:+.2f}".format))
    print()

    model = fit(x[usable], y[usable])
    path = ROOT / "models/demand_6h.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez(path, **model)
    print(f"Saved {usable.sum()} training hours to {path}")
    print(f"Snapshot {as_of}, round {origin}, target {target}")
    with np.load(path) as saved:
        print(pd.Series(predict(saved, x.loc[[target]])[0], index=BUILDINGS, name="kW").round(2))


if __name__ == "__main__":
    main()

