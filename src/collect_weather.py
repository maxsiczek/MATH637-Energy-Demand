import argparse
import time
from pathlib import Path

import pandas as pd

# Reuse existing API connection
from collect_data import api_get

# Locate project files
project_dir = Path(__file__).resolve().parent.parent

csv_path = project_dir / "data" / "weather_forecasts.csv"
demand_path = project_dir / "data" / "campus_energy_observations.csv"
checkpoint_path = project_dir / "data" / "weather_checkpoint.txt"

csv_path.parent.mkdir(parents=True, exist_ok=True)


def collect_weather(as_of=None):

    # Request latest or historical forecast
    params = {}

    if as_of is not None:
        params["as_of"] = as_of

    try:
        forecast = api_get("/v1/weather/forecast", **params)

    except RuntimeError as error:
        if "HTTP 404" in str(error):
            print(f"No forecast available for {as_of}")
            return

        raise

    rows = []

    # Extract forecast periods
    for period in forecast["periods"]:

        rows.append({
            "forecast_id": forecast["forecast_id"],
            "issued_at": forecast["issued_at"],
            "received_at": forecast["received_at"],
            "valid_at": period["valid_at"],
            "temperature_c": period["temperature_c"]
        })

    if not rows:
        print("No forecast periods returned.")
        return

    new_data = pd.DataFrame(rows)

    # Load existing weather data
    if csv_path.exists():
        saved = pd.read_csv(csv_path)
    else:
        saved = pd.DataFrame()

    # Combine old and new data
    weather = pd.concat(
        [saved, new_data],
        ignore_index=True
    )

    # Remove duplicates
    weather = weather.drop_duplicates(
        subset=["forecast_id", "received_at", "valid_at"]
    )

    # Sort forecasts
    weather = weather.sort_values(
        ["received_at", "valid_at"]
    )

    # Safely update CSV
    temp_path = csv_path.with_suffix(".tmp")

    weather.to_csv(temp_path, index=False)
    temp_path.replace(csv_path)

    print(f"Forecast received: {forecast['received_at']}")
    print(f"New rows added: {len(weather) - len(saved)}")
    print(f"Total CSV rows: {len(weather)}")


def collect_all_weather(max_hours=100):

    print(f"\nCollection started: {pd.Timestamp.now(tz='UTC')}")

    # Get current API server time
    status = api_get("/v1/status")
    now = pd.to_datetime(status["server_time"], utc=True)

    # Determine where historical collection should start
    if checkpoint_path.exists() and csv_path.exists():

        last_saved = pd.to_datetime(
            checkpoint_path.read_text().strip(),
            utc=True
        )

        start = last_saved + pd.Timedelta(hours=1)

    else:

        # Start from earliest demand observation
        demand = pd.read_csv(demand_path)

        start = pd.to_datetime(
            demand["timestamp_utc"],
            utc=True
        ).min().floor("h")

        start += pd.Timedelta(minutes=50)

    # Collect latest forecast first
    # This makes current weather available during backfill
    print("\nCollecting latest weather forecast...")
    collect_weather()

    # Identify missing historical hours
    timestamps = pd.date_range(
        start=start,
        end=now,
        freq="1h"
    )

    print(f"\nMissing historical hours: {len(timestamps)}")

    # Limit requests per execution
    timestamps = timestamps[:max_hours]

    # Retrieve missed historical forecasts
    for i, timestamp in enumerate(timestamps, start=1):

        as_of = timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")

        print(f"\nRequest {i}/{len(timestamps)}: {as_of}")

        collect_weather(as_of=as_of)

        # Save historical progress safely
        temp_checkpoint = checkpoint_path.with_suffix(".tmp")

        temp_checkpoint.write_text(as_of)
        temp_checkpoint.replace(checkpoint_path)

        # Avoid excessive API requests
        time.sleep(4)

    print("\nWeather collection complete.")
    print(f"Collection ended: {pd.Timestamp.now(tz='UTC')}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-hours",
        type=int,
        default=100,
        help="Maximum historical hours per execution"
    )

    args = parser.parse_args()

    collect_all_weather(max_hours=args.max_hours)