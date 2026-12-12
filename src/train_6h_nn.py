"""Hourly six-hour demand forecasts. Run .venv/bin/python src/train_6h_nn.py.

A shared 32-unit tanh layer learns nonlinear features for five outputs.
A direct linear connection also lets the network learn simple lag effects.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUILDINGS = ["classroom", "residence", "laboratory", "recreation", "library"]
HOUR = pd.Timedelta(hours=1)
# Simulate submission at :48 before the whole-hour round.
SUBMISSION_LEAD = pd.Timedelta(minutes=12)
HORIZON = 6 * HOUR
LEAD = HORIZON + SUBMISSION_LEAD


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


def base_features(obs, weather, targets):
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


DEMAND = [b + "_kw" for b in BUILDINGS]


def forecast_mean(weather, targets, hours):
    """Average forecasts for origin + 1 through the target, as known at submission."""
    periods = pd.DataFrame({
        "target": targets.repeat(hours),
        "valid_at": targets.repeat(hours) - pd.to_timedelta(np.tile(np.arange(hours), len(targets)), unit="h"),
    })
    periods["cutoff"] = periods.target - hours * HOUR - SUBMISSION_LEAD
    matched = pd.merge_asof(periods, weather.sort_values("received_at"),
                            left_on="cutoff", right_on="received_at", by="valid_at")
    grouped = matched.groupby("target").temperature_c
    return grouped.mean().where(grouped.count() == hours)


def extend(base, obs, weather, hours):
    targets = base.index
    cutoff = targets - hours * HOUR - SUBMISSION_LEAD
    week = 168 * HOUR
    x = base.copy()

    def known_at(stamps):
        rows = obs.reindex(stamps)
        rows.index = targets
        return rows.loc[rows.published_at_utc <= cutoff].reindex(targets)

    weeks = [known_at(targets - n * week) for n in (1, 2, 3)]
    x["temp_diff_168h"] = base.forecast_temp - weeks[0].temperature_c
    x[f"forecast_temp_mean_{hours}h"] = forecast_mean(weather, targets, hours)

    # Align the week-over-week change with the actual latest reading, even after delays.
    recent = pd.merge_asof(pd.DataFrame({"cutoff": cutoff}),
                           obs.reset_index().sort_values("published_at_utc"),
                           left_on="cutoff", right_on="published_at_utc", tolerance=HOUR)
    previous = known_at(recent.timestamp_utc - week)
    # Use the quarter-hour readings within each window, without adding training targets.
    means = []
    for end in cutoff:
        window = obs.loc[end - 24 * HOUR:end]
        known = (window.index > end - 24 * HOUR) & (window.published_at_utc <= end)
        means.append(window.loc[known, DEMAND].mean())
    daily = pd.DataFrame(means, index=targets)
    for b, col in zip(BUILDINGS, DEMAND):
        x[b + "_rolling_mean_24h"] = daily[col]
        x[b + "_change_168h"] = base[b + "_latest"] - previous[col]
        x[b + "_weekly_mean"] = pd.concat([w[col] for w in weeks], axis=1).mean(axis=1)
    return x


def features(obs, weather, targets):
    """Add 17 demand and weather inputs for the six-hour forecast."""
    return extend(base_features(obs, weather, targets), obs, weather, hours=6)


def fit_ridge(x, y):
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


def predict_ridge(model, x):
    z = (x[list(model["features"])].to_numpy() - model["mean"]) / model["scale"]
    return np.clip(np.nan_to_num(z) @ model["weights"] + model["intercept"], 0, 100000)


def inputs(model, x):
    values = x[list(model["features"])].to_numpy()
    return np.nan_to_num((values - model["mean"]) / model["scale"])


def forward(model, z):
    hidden = np.tanh(z @ model["w"] + model["bias"])
    output = z @ model["linear"] + hidden @ model["out"] + model["offset"]
    return hidden, output


def predict(model, x):
    _, output = forward(model, inputs(model, x))
    return (output * model["y_scale"] + model["y_mean"]).clip(0, 100000)


def fit(x, y, epochs, validation=None):
    rng = np.random.default_rng(637)
    width = 32
    p, q = x.shape[1], y.shape[1]
    model = dict(features=np.array(x.columns.tolist()), buildings=np.array(BUILDINGS),
                 mean=x.mean().fillna(0).to_numpy(),
                 scale=x.std(ddof=0).replace(0, 1).fillna(1).to_numpy(),
                 y_mean=y.mean().to_numpy(),
                 y_scale=y.std(ddof=0).replace(0, 1).to_numpy())
    z = inputs(model, x)
    target = (y.to_numpy() - model["y_mean"]) / model["y_scale"]
    params = dict(w=rng.normal(0, 1 / np.sqrt(p), (p, width)),
                  bias=np.zeros(width), linear=np.zeros((p, q)),
                  out=rng.normal(0, 0.02, (width, q)), offset=np.zeros(q))
    model.update(params)
    first = {k: np.zeros_like(v) for k, v in params.items()}
    second = {k: np.zeros_like(v) for k, v in params.items()}
    best, chosen = np.inf, epochs
    if validation is not None:
        vx, vy = validation
        vz = inputs(model, vx)

    for step in range(1, epochs + 1):
        hidden, output = forward(model, z)
        error = (output - target) / len(z)
        back = (error @ params["out"].T) * (1 - hidden ** 2)
        grads = dict(w=z.T @ back, bias=back.sum(axis=0),
                     linear=z.T @ error, out=hidden.T @ error, offset=error.sum(axis=0))
        # Full-batch Adam with L2 regularization on weights.
        for key, weight in params.items():
            grad = grads[key]
            if weight.ndim == 2:
                grad += 0.002 * weight
            first[key] = 0.9 * first[key] + 0.1 * grad
            second[key] = 0.999 * second[key] + 0.001 * grad ** 2
            m = first[key] / (1 - 0.9 ** step)
            v = second[key] / (1 - 0.999 ** step)
            weight -= 0.005 * m / (np.sqrt(v) + 1e-8)

        if validation is not None:
            _, pred = forward(model, vz)
            loss = np.mean((pred * model["y_scale"] + model["y_mean"] - vy) ** 2)
            if loss < best:
                best, chosen = loss, step
            if step - chosen >= 50:
                break
    return model, chosen


def export_training(horizon_hours, x, y, linear):
    """Export the evaluation training split in original units before imputation."""
    folder = ROOT / "data"
    rows = pd.concat([x, y.add_prefix("target_")], axis=1)
    origin = rows.index - horizon_hours * HOUR
    rows.insert(0, "target_time_utc", rows.index)
    rows.insert(0, "origin_time_utc", origin)
    rows.insert(0, "cutoff_utc", origin - SUBMISSION_LEAD)
    training_path = folder / f"training_data_{horizon_hours}h.csv"
    rows.to_csv(training_path, index=False)

    # Each input is standardized, so coefficients are kW per input standard deviation.
    weights = pd.DataFrame(linear["weights"], index=linear["features"], columns=BUILDINGS)
    importance = weights.rename_axis("feature").reset_index().melt(
        id_vars="feature", var_name="building", value_name="coefficient_kw"
    )
    importance["abs_coefficient_kw"] = importance.coefficient_kw.abs()
    importance = importance.sort_values(
        ["building", "abs_coefficient_kw", "feature"], ascending=[True, False, True]
    )
    importance.insert(0, "rank", importance.groupby("building").cumcount() + 1)
    importance_path = folder / f"ridge_feature_importance_{horizon_hours}h.csv"
    importance.to_csv(importance_path, index=False)
    print(f"Exported {training_path} and {importance_path}")


def train(horizon_hours, build_features):
    """Use the same chronological evaluation and refit procedure for both horizons."""
    horizon = horizon_hours * HOUR
    lead = horizon + SUBMISSION_LEAD
    obs, weather = load_data()
    as_of = obs.published_at_utc.max()
    origin = (as_of + SUBMISSION_LEAD).ceil("h")
    target = origin + horizon
    times = pd.date_range(obs.index.min().ceil("h") + 168 * HOUR, target, freq="h")
    x = build_features(obs, weather[weather.received_at <= as_of], times)
    print(f"{horizon_hours}-hour network with {x.shape[1]} inputs")
    y = obs[[b + "_kw" for b in BUILDINGS]].reindex(times)
    published = obs.published_at_utc.reindex(times)
    usable = obs.scorable.reindex(times).eq(True) & y.notna().all(axis=1) & (published <= as_of)
    weekly = x[[b + "_168" for b in BUILDINGS]]
    if usable.sum() < 336:
        raise ValueError("Need at least two weeks of usable hourly labels after lag warmup.")
    start = times[usable][-1] - 167 * HOUR
    train = usable & (published <= start - lead)
    test = usable & (times >= start) & weekly.notna().all(axis=1)
    if train.sum() < 144 or not test.any():
        raise ValueError("Insufficient matched hours for evaluation.")

    # Tune training duration on the last 96 training targets only.
    split = times[train][-96]
    past = train & (published <= split - lead)
    valid = train & (times >= split)
    _, epochs = fit(x[past], y[past], 500, (x[valid], y[valid].to_numpy()))
    print(f"Selected {epochs} epochs using {valid.sum()} validation hours within training")
    print(f"Train: {train.sum()} hours | Test: {test.sum()} hourly targets from {start}")
    model, _ = fit(x[train], y[train], epochs)
    linear = fit_ridge(x[train], y[train])
    export_training(horizon_hours, x[train], y[train], linear)
    metrics = pd.DataFrame(index=BUILDINGS)
    for name, mask, predictions in [
        ("NN_train", train, predict(model, x[train])),
        ("NN_test", test, predict(model, x[test])),
        ("Ridge_test", test, predict_ridge(linear, x[test])),
        ("weekly_test", test, weekly[test].to_numpy()),
    ]:
        errors = predictions - y[mask].to_numpy()
        metrics[name + "_MAE"] = np.abs(errors).mean(axis=0)
        metrics[name + "_RMSE"] = np.sqrt((errors ** 2).mean(axis=0))
        print(f"{name} pooled RMSE: {np.sqrt(np.mean(errors ** 2)):.2f} kW")
    print(metrics.to_string(float_format="{:.2f}".format))

    model, _ = fit(x[usable], y[usable], epochs)
    path = ROOT / f"models/demand_{horizon_hours}h_nn.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **model, epochs=epochs, horizon_hours=horizon_hours)
    print(f"Refit on {usable.sum()} hours and saved to {path}")
    with np.load(path) as saved:
        preview = predict(saved, x.loc[[target]])
        np.testing.assert_allclose(preview, predict(model, x.loc[[target]]))
    print(f"Round {origin}, target {target}")
    print(pd.Series(preview[0], index=BUILDINGS, name="kW").round(2))


def main():
    train(6, features)


if __name__ == "__main__":
    main()
