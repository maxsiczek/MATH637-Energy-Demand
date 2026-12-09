import os
import json
import logging
import requests
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(PROJECT_DIR / ".env")

# API configuration
API_URL = "https://math637-energy-api.dominique637.workers.dev"
API_KEY = os.environ["API_KEY"]

BUILDINGS = ["classroom", "residence", "laboratory",
             "recreation", "library"]

CSV_PATH = PROJECT_DIR / "data" / "campus_energy_observations.csv"

SUBMISSION_DIR = PROJECT_DIR / "data" / "submissions"
SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}
# Configure logging
logging.basicConfig(
    filename=SUBMISSION_DIR / "submission.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)


def load_data():

    # Read historical demand data
    df = pd.read_csv(CSV_PATH)

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"], utc=True
    )

    return df.sort_values("timestamp_utc")


def predict_demand(df, building, target_time, cutoff):

    # Find available observations at the same time of day
    matches = df[
        (df["timestamp_utc"] <= cutoff) &
        (df["timestamp_utc"].dt.hour == target_time.hour) &
        (df["timestamp_utc"].dt.minute == target_time.minute)
    ]

    column = f"{building}_kw"

    # Remove invalid or missing demand readings
    matches = matches[
        matches[column].between(0, 100000)
    ]

    if matches.empty:
        raise ValueError(f"No matching data for {building}")

    # Use the most recent matching observation
    return float(matches[column].iloc[-1])


def submit_predictions():

    # Get current forecast round
    response = requests.get(
        f"{API_URL}/v1/status",
        headers=HEADERS,
        timeout=30
    )

    response.raise_for_status()

    status = response.json()
    forecast_round = status["forecast_round"]
    cutoff = pd.to_datetime(status["server_time"], utc=True)

    # Only submit during the allowed window
    if not forecast_round["submission_open"]:
        print("Submission window is closed.")
        return

    origin = forecast_round["origin_time"]

    # Create unique filenames for this forecast round
    file_id = pd.Timestamp(origin).strftime("%Y%m%d_%H%M")

    payload_path = SUBMISSION_DIR / f"{file_id}_forecast.json"
    receipt_path = SUBMISSION_DIR / f"{file_id}_receipt.json"

    # Do not submit again if a receipt already exists
    if receipt_path.exists():
        print("Forecast already submitted.")
        return

    if payload_path.exists():

        # Reuse the identical payload if retrying
        payload = json.loads(payload_path.read_text())

    else:

        df = load_data()
        predictions = []

        # Generate predictions for both required horizons
        for target in forecast_round["targets"]:

            horizon = target["horizon_hours"]
            target_time = pd.to_datetime(
                target["target_time"], utc=True
            )

            for building in BUILDINGS:

                demand = predict_demand(
                    df, building, target_time, cutoff
                )

                predictions.append({
                    "building_id": building,
                    "horizon_hours": horizon,
                    "demand_kw": demand
                })

        # Create submission bundle
        payload = {
            "origin_time": origin,
            "model_version": "daily-persistence-v1",
            "predictions": predictions
        }

        # Save predictions before submitting
        payload_path.write_text(
            json.dumps(payload, indent=4)
        )

    # Submit predictions to the API
    response = requests.post(
        f"{API_URL}/v1/predictions",
        headers=HEADERS,
        data=payload_path.read_text(),
        timeout=30
    )

    response.raise_for_status()

    # Save the API receipt
    receipt = response.json()

    receipt_path.write_text(
        json.dumps(receipt, indent=4)
    )

    logging.info(f"Accepted submission: {origin}")

    print("Successfully submitted predictions!")
    print(json.dumps(receipt, indent=4))


if __name__ == "__main__":

    try:
        submit_predictions()

    except Exception as e:
        logging.exception("Submission failed")
        print(f"Submission failed: {e}")
        raise