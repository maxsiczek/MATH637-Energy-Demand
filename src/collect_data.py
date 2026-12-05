import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

# Locate the project directory
project_dir = Path(__file__).resolve().parent.parent

# Load the API key
load_dotenv(project_dir / ".env")
api_key = os.getenv("API_KEY")

BASE_URL = "https://math637-energy-api.dominique637.workers.dev"

if not api_key:
    raise ValueError("API key is missing from .env file.")


def api_get(endpoint, **params):

    # Send the key in the authorization header
    response = requests.get(
        BASE_URL + endpoint,
        headers={"Authorization": f"Bearer {api_key}"},
        params=params,
        timeout=20,
        allow_redirects=False,
    )

    if response.status_code == 401:
        raise RuntimeError("HTTP 401. Check your team API key.")

    if response.status_code == 429:
        wait_seconds = response.headers.get("Retry-After", "60")
        raise RuntimeError(
            f"HTTP 429. Wait at least {wait_seconds} seconds before retrying."
        )

    if response.status_code != 200:
        raise RuntimeError(
            f"{endpoint} returned HTTP {response.status_code}."
        )

    return response.json()


def collect_data():

    # Set CSV location
    project_dir = Path(__file__).resolve().parent.parent
    csv_path = project_dir / "data" / "campus_energy_observations.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Load previously collected data
    saved = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()

    # Find the last saved cursor
    cursor = int(saved["cursor"].max()) if not saved.empty else 0

    # Maximum number of pages to collect per run
    pages_per_run = 100

    building_ids = [
        "classroom",
        "residence",
        "laboratory",
        "recreation",
        "library"
    ]

    rows = []

    # Request new observations
    for _ in range(pages_per_run):

        page = api_get("/v1/observations", after=cursor, limit=96)

        for reading in page["data"]:

            weather = reading.get("weather") or {}

            row = {
                "cursor": reading["cursor"],
                "timestamp_utc": reading["timestamp"],
                "published_at_utc": reading["published_at"],
                "temperature_c": weather.get("temperature_c"),
                "weather_observed_at_utc": weather.get("observed_at"),
                "quality": reading.get("quality"),
                "scorable": reading.get("scorable"),
            }

            # Extract energy demand for each building
            for building in building_ids:
                row[f"{building}_kw"] = reading["demand_kw"].get(building)

            rows.append(row)

        cursor = page["next_cursor"]

        # Display collection progress
        print(f"Collected {len(rows)} new observations. Cursor: {cursor}")

        # Stop when all available data is collected
        if not page["has_more"]:
            break

        # Wait between requests to reduce rate limit risk
        time.sleep(4)

    # Save new observations
    if rows:

        observations = pd.concat(
            [saved, pd.DataFrame(rows)],
            ignore_index=True
        )

        # Remove duplicates and sort
        observations = (
            observations
            .drop_duplicates("cursor")
            .sort_values("cursor")
        )

        # Safely update the CSV
        temp_path = csv_path.with_suffix(".tmp")
        observations.to_csv(temp_path, index=False)
        temp_path.replace(csv_path)

        print(f"Fetched {len(rows)} timestamps.")
        print(f"CSV has {len(observations)} rows.")
        print("Saved to:", csv_path.resolve())
        print(observations.tail())

    else:
        print("No new observations returned.")

    print("Next cursor:", cursor)
    print("More pages available:", page["has_more"])


# Run data collection
if __name__ == "__main__":
    collect_data()