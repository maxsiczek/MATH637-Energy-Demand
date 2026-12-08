
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

BUILDINGS = ["classroom", "residence", "laboratory", "recreation", "library"]
N_RECENT = 5
HALF_LIFE_HOURS = 6.0
DAILY_LAGS = 7
WEEKLY_LAGS = 4
WEEKLY_MIN_DAYS = 21
MIN_HISTORY_DAYS = 2
def load_data(csv_path):
    df = pd.read_csv(csv_path)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df.sort_values("cursor")
def infer_step(timestamps):
    diffs = timestamps.sort_values().diff().dropna()
    if diffs.empty or diffs.median() <= pd.Timedelta(0):
        return pd.Timedelta(minutes=15)
    return diffs.median()
def to_series(df, col, step):
    s = df.set_index("timestamp_utc")[col].astype(float)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.asfreq(step)
def seasonal_baseline(s, targets, lag, max_lags):
    rows = [s.reindex(targets - k * lag).to_numpy() for k in range(1, max_lags + 1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        return np.nanmedian(np.vstack(rows), axis=0)


def forecast_series(s, steps, step, adjust=True):
    history_days = (s.index[-1] - s.index[0]) / pd.Timedelta(days=1)
    if history_days >= WEEKLY_MIN_DAYS:
        lag, max_lags = pd.Timedelta(days=7), WEEKLY_LAGS
    else:
        lag, max_lags = pd.Timedelta(days=1), DAILY_LAGS

    last_value = s.dropna().iloc[-1]
    future = pd.date_range(s.index[-1] + step, periods=steps, freq=step)

    base = seasonal_baseline(s, future, lag, max_lags)
    base = np.where(np.isnan(base), last_value, base)

    resid = 0.0
    if adjust:
        recent_idx = s.index[-N_RECENT:]
        base_recent = seasonal_baseline(s, recent_idx, lag, max_lags)
        diffs = s.loc[recent_idx].to_numpy() - base_recent
        if not np.all(np.isnan(diffs)):
            resid = np.nanmean(diffs)

    step_hours = step / pd.Timedelta(hours=1)
    decay = 0.5 ** (np.arange(1, steps + 1) * step_hours / HALF_LIFE_HOURS)
    return np.clip(base + resid * decay, 0, None)


def forecast_demand(csv_path):
    df = load_data(csv_path)
    step = infer_step(df["timestamp_utc"].tail(500))
    sph = int(round(pd.Timedelta(hours=1) / step))
    n6, n24 = 6 * sph, 24 * sph

    span = df["timestamp_utc"].iloc[-1] - df["timestamp_utc"].iloc[0]
    if span < pd.Timedelta(days=MIN_HISTORY_DAYS):
        raise ValueError(
            f"Need at least {MIN_HISTORY_DAYS} days of history for a seasonal forecast; "
            f"have {span}."
        )

    future = pd.date_range(df["timestamp_utc"].iloc[-1] + step, periods=n24, freq=step)
    out24 = pd.DataFrame(index=future)
    for b in BUILDINGS:
        s = to_series(df, f"{b}_kw", step)
        out24[f"{b}_kw"] = forecast_series(s, n24, step)

    out24["total_kw"] = out24[[f"{b}_kw" for b in BUILDINGS]].sum(axis=1)
    out24.index.name = "timestamp_utc"
    return {"6h": out24.head(n6), "24h": out24}

def backtest(df, n_origins=40, spacing_hours=3):
    step = infer_step(df["timestamp_utc"].tail(500))
    sph = int(round(pd.Timedelta(hours=1) / step))
    n6, n24 = 6 * sph, 24 * sph

    series = {b: to_series(df, f"{b}_kw", step) for b in BUILDINGS}
    ref = next(iter(series.values()))
    first, last = ref.index[0], ref.index[-1]

    origins = [
        last - pd.Timedelta(hours=24) - pd.Timedelta(hours=spacing_hours * i)
        for i in range(n_origins)
    ]
    origins = [o for o in origins if o - first >= pd.Timedelta(days=MIN_HISTORY_DAYS)]
    if not origins:
        print("Not enough history to backtest yet.")
        return None

    methods = {
        "persistence": lambda h: np.full(n24, h.dropna().iloc[-1]),
        "seasonal baseline": lambda h: forecast_series(h, n24, step, adjust=False),
        "seasonal + adjustment": lambda h: forecast_series(h, n24, step, adjust=True),
    }
    errors = {(m, hz): [] for m in methods for hz in ("6h", "24h")}

    for s in series.values():
        for o in origins:
            hist = s.loc[:o]
            if hist.dropna().empty:
                continue
            future = pd.date_range(o + step, periods=n24, freq=step)
            actual = s.reindex(future).to_numpy()
            for name, fn in methods.items():
                pred = fn(hist)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    errors[(name, "6h")].append(np.nanmean(np.abs(pred[:n6] - actual[:n6])))
                    errors[(name, "24h")].append(np.nanmean(np.abs(pred - actual)))

    table = pd.DataFrame(
        {hz: {m: np.nanmean(errors[(m, hz)]) for m in methods} for hz in ("6h", "24h")}
    ).round(2)
    print(f"\nBacktest MAE in kW ({len(origins)} origins x {len(BUILDINGS)} buildings):")
    print(table)
    return table


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent.parent
    csv_path = project_dir / "data" / "campus_energy_observations.csv"

    forecasts = forecast_demand(csv_path)
    for name, f in forecasts.items():
        out = project_dir / "data" / f"forecast_seasonal_next_{name}.csv"
        f.to_csv(out)
        print(f"\nNext {name} ({len(f)} steps) -> {out}")
        print(f.head())

    backtest(load_data(csv_path))
