"""Train and evaluate an hourly 24-hour neural forecast for all five buildings.

Run .venv/bin/python src/train_24h_nn.py. Uses local CSVs only.
"""
import numpy as np
import pandas as pd

from train_6h_nn import BUILDINGS, HOUR, ROOT, SUBMISSION_LEAD, fit, predict, train, extend

HORIZON = 24 * HOUR
LEAD = HORIZON + SUBMISSION_LEAD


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
    # The 24-hour lag occurs at the origin, after the :48 submission cutoff.
    for hours in ["latest", 25, 27, 48, 72, 168]:
        rows = recent if hours == "latest" else lag(hours)
        for building in BUILDINGS:
            x[f"{building}_{hours}"] = rows[building + "_kw"]
    return x


def features(obs, weather, targets):
    """Build the 89 original inputs plus 17 demand and weather features."""
    return extend(base_features(obs, weather, targets), obs, weather, hours=24)


def main():
    train(24, features)


if __name__ == "__main__":
    main()
