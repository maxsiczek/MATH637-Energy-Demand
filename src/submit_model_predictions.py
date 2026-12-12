"""Submit the saved hourly neural models. Use --dry-run to preview without posting."""
import argparse
import json
import logging
import os

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

import train_6h_nn as six
import train_24h_nn as day

API_URL = "https://math637-energy-api.dominique637.workers.dev"
SUBMISSION_DIR = six.ROOT / "data" / "submissions"
MODEL_DIR = six.ROOT / "models"
FEATURES = {6: six.features, 24: day.features}


def build_payload(forecast_round, cutoff):
    origin = pd.to_datetime(forecast_round["origin_time"], utc=True)
    targets = forecast_round["targets"]
    if sorted(t["horizon_hours"] for t in targets) != [6, 24]:
        raise ValueError("Expected one 6-hour and one 24-hour target")

    obs, weather = six.load_data()
    # Feature builders also enforce the training cutoff at :48 for late attempts.
    obs = obs[obs.published_at_utc <= cutoff]
    weather = weather[weather.received_at <= cutoff]
    predictions = []
    for target in targets:
        hours = target["horizon_hours"]
        when = pd.to_datetime(target["target_time"], utc=True)
        if when != origin + hours * six.HOUR:
            raise ValueError(f"Unexpected target time for {hours}h")
        x = FEATURES[hours](obs, weather, pd.DatetimeIndex([when]))
        path = MODEL_DIR / f"demand_{hours}h_nn.npz"
        with np.load(path, allow_pickle=False) as model:
            if model["horizon_hours"].item() != hours:
                raise ValueError(f"Wrong forecast horizon in {path}")
            if list(model["buildings"]) != six.BUILDINGS or set(model["features"]) != set(x.columns):
                raise ValueError(f"Model schema mismatch in {path}. Retrain the {hours}h model.")
            values = six.predict(model, x)[0]
        if values.shape != (5,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {hours}h model predictions")
        for building, value in zip(six.BUILDINGS, values):
            predictions.append({"building_id": building, "horizon_hours": hours,
                                "demand_kw": float(value)})

    return {"origin_time": forecast_round["origin_time"],
            "model_version": "nn-6h-24h-v1", "predictions": predictions}


def save_json(path, body):
    temp = path.with_suffix(".tmp")
    temp.write_text(body, encoding="utf-8")
    temp.replace(path)


def submit_predictions(dry_run=False):
    load_dotenv(six.ROOT / ".env")
    headers = {"Authorization": f"Bearer {os.environ['API_KEY']}",
               "Content-Type": "application/json"}
    response = requests.get(f"{API_URL}/v1/status", headers=headers, timeout=30)
    response.raise_for_status()
    status = response.json()
    forecast_round = status["forecast_round"]
    cutoff = pd.to_datetime(status["server_time"], utc=True)
    if dry_run:
        print(json.dumps(build_payload(forecast_round, cutoff), indent=4))
        return
    if not forecast_round["submission_open"]:
        print("Submission window is closed.")
        return

    origin = forecast_round["origin_time"]
    file_id = pd.Timestamp(origin).strftime("%Y%m%d_%H%M")
    payload_path = SUBMISSION_DIR / f"{file_id}_forecast.json"
    receipt_path = SUBMISSION_DIR / f"{file_id}_receipt.json"
    if receipt_path.exists():
        print("Forecast already submitted.")
        return

    # Retries must preserve even a previous script's bundle for this round.
    if payload_path.exists():
        body = payload_path.read_text(encoding="utf-8")
        if json.loads(body)["origin_time"] != origin:
            raise ValueError("Saved forecast belongs to another round")
    else:
        body = json.dumps(build_payload(forecast_round, cutoff), indent=4, allow_nan=False)
        save_json(payload_path, body)

    response = requests.post(f"{API_URL}/v1/predictions", headers=headers,
                             data=body, timeout=30)
    response.raise_for_status()
    receipt = json.dumps(response.json(), indent=4)
    save_json(receipt_path, receipt)
    logging.info("Accepted submission: %s", origin)
    print("Successfully submitted predictions!")
    print(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Read status and preview model predictions without saving or posting.")
    args = parser.parse_args()
    if not args.dry_run:
        SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(filename=SUBMISSION_DIR / "submission.log", level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(message)s")
    try:
        submit_predictions(args.dry_run)
    except Exception:
        logging.exception("Submission failed")
        raise

