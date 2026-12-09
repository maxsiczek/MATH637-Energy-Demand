"""
Hourly forecast submitter. Run once per hour (see cron note); each run handles
the current round: forecast from each building's last 5 readings, then POST the
ten predictions to /v1/predictions before the deadline.

Default is a DRY RUN (prints the exact JSON body, sends nothing).
Use --submit for a real submission.

Safety rules built in:
  * body + receipt are saved per round (keyed by origin_time)
  * the body is saved BEFORE sending and reused unchanged on retries
  * a round with an accepted receipt is never submitted again
  * no submission attempt once the deadline (origin_time) is reached
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

BASE_URL = "https://math637-energy-api.dominique637.workers.dev"
STATUS_ENDPOINT = "/v1/status"      # ASSUMPTION: confirm this path in /openapi.json
PREDICT_ENDPOINT = "/v1/predictions"
MODEL_VERSION = "damped-trend-v1"   # free-form label

BUILDINGS = ["classroom", "residence", "laboratory", "recreation", "library"]
HORIZONS = (6, 24)
N_LAST = 5
DAMPING = 0.9
MIN_KW, MAX_KW = 0.0, 100_000.0

RETRY_SECONDS = 30                          # pause between failed attempts
DEADLINE_MARGIN = pd.Timedelta(seconds=10)  # stop trying this close to the deadline

project_dir = Path(__file__).resolve().parent.parent
CSV_PATH = project_dir / "data" / "campus_energy_observations.csv"
SUB_DIR = project_dir / "data" / "submissions"

load_dotenv(project_dir / ".env")
api_key = os.getenv("API_KEY")


def now_utc():
    return pd.Timestamp.now(tz="UTC")


def auth_headers():
    if not api_key:
        raise ValueError("API key is missing from .env file.")
    return {"Authorization": f"Bearer {api_key}"}


def fetch_origin_time():
    r = requests.get(BASE_URL + STATUS_ENDPOINT, headers=auth_headers(),
                     timeout=20, allow_redirects=False)
    if r.status_code != 200:
        raise RuntimeError(f"{STATUS_ENDPOINT} returned HTTP {r.status_code}: {r.text[:300]}")
    status = r.json()
    print("Status response:")
    print(json.dumps(status, indent=2))
    if "origin_time" not in status:
        raise RuntimeError("No 'origin_time' in the status response; see output above.")
    return status["origin_time"]


def refresh_data():
    """Pull the newest readings with your existing collector."""
    try:
        from collect_data import collect_data   # <-- change to your collector's module name
    except ImportError:
        print("WARNING: could not import collect_data; using the CSV as it is.")
        return
    try:
        collect_data()
    except Exception as e:  # a failed refresh should not block the submission
        print(f"WARNING: data refresh failed ({e}); using the CSV as it is.")


def damped_trend(values, steps):
    slope, _ = np.polyfit(np.arange(len(values)), values, 1)
    h = np.arange(1, steps + 1)
    cum = DAMPING * (1 - DAMPING**h) / (1 - DAMPING)
    return np.clip(values[-1] + slope * cum, 0, None)


def build_body(origin_time, origin):
    df = pd.read_csv(CSV_PATH)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("cursor")

    last = df["timestamp_utc"].iloc[-1]
    if last != origin:
        print(f"WARNING: latest reading is {last}, origin_time is {origin}. "
              "Forecasting from the latest reading to the exact target times.")

    diffs = df["timestamp_utc"].tail(N_LAST).diff().dropna()
    step = diffs.median() if not diffs.empty and diffs.median() > pd.Timedelta(0) \
        else pd.Timedelta(minutes=15)

    # steps from the last reading to each target time (origin + horizon)
    steps_to = {h: max(1, int(round((origin + pd.Timedelta(hours=h) - last) / step)))
                for h in HORIZONS}

    predictions = []
    for b in BUILDINGS:
        recent = df[f"{b}_kw"].dropna().tail(N_LAST).to_numpy(dtype=float)
        if len(recent) < 2:
            raise ValueError(f"Not enough readings for {b}.")
        fc = damped_trend(recent, max(steps_to.values()))
        for h in HORIZONS:
            value = float(np.clip(fc[steps_to[h] - 1], MIN_KW, MAX_KW))
            if not np.isfinite(value):
                raise ValueError(f"Non-finite prediction for {b} at {h}h.")
            predictions.append({"building_id": b, "horizon_hours": h,
                                "demand_kw": round(value, 1)})

    assert len(predictions) == 10, "Expected ten predictions."
    return {"origin_time": origin_time, "model_version": MODEL_VERSION,
            "predictions": predictions}


def already_submitted(receipt_path):
    if not receipt_path.exists():
        return False
    try:
        return 200 <= json.loads(receipt_path.read_text())["http_status"] < 300
    except (ValueError, KeyError):
        return False


def submit_with_retries(body_text, origin, receipt_path):
    attempt = 0
    while True:
        attempt += 1
        if now_utc() >= origin - DEADLINE_MARGIN:
            raise RuntimeError("Deadline reached before a submission was accepted.")

        wait = RETRY_SECONDS
        try:
            r = requests.post(
                BASE_URL + PREDICT_ENDPOINT,
                headers={**auth_headers(), "Content-Type": "application/json"},
                data=body_text.encode("utf-8"),   # identical bytes on every attempt
                timeout=20,
                allow_redirects=False,
            )
        except requests.RequestException as e:
            print(f"Attempt {attempt}: network error ({e}).")
        else:
            receipt_path.write_text(json.dumps({
                "attempt": attempt,
                "http_status": r.status_code,
                "response_text": r.text,
                "sent_at_utc": now_utc().isoformat(),
            }, indent=2))
            print(f"Attempt {attempt}: HTTP {r.status_code}\n{r.text}")
            if 200 <= r.status_code < 300:
                print(f"Accepted. Receipt saved to {receipt_path}")
                return
            if r.status_code == 429:
                wait = float(r.headers.get("Retry-After", RETRY_SECONDS))
            elif r.status_code < 500 and r.status_code != 408:
                # 401, 400, 409, etc.: retrying the same body will not help
                raise RuntimeError(f"Rejected with HTTP {r.status_code}; not retrying.")

        if now_utc() + pd.Timedelta(seconds=wait) >= origin - DEADLINE_MARGIN:
            raise RuntimeError("No time left to retry before the deadline.")
        print(f"Retrying in {wait:.0f}s...")
        time.sleep(wait)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true", help="make the real submission")
    ap.add_argument("--origin-time", help="use this origin_time instead of the status endpoint")
    args = ap.parse_args()

    origin_time = args.origin_time or fetch_origin_time()
    origin = pd.to_datetime(origin_time, utc=True)
    if origin.minute or origin.second:
        print(f"WARNING: origin_time {origin_time} is not a whole UTC hour.")
    if now_utc() >= origin - DEADLINE_MARGIN:
        msg = f"Deadline for origin {origin_time} has passed (it must be submitted strictly before it)."
        if args.submit:
            raise RuntimeError(msg)
        print("WARNING:", msg)

    SUB_DIR.mkdir(parents=True, exist_ok=True)
    tag = origin.strftime("%Y%m%dT%H%M%SZ")
    body_path = SUB_DIR / f"body_{tag}.json"
    receipt_path = SUB_DIR / f"receipt_{tag}.json"

    if already_submitted(receipt_path):
        print(f"Round {origin_time} was already accepted ({receipt_path.name}); nothing to do.")
        return

    if body_path.exists():
        body_text = body_path.read_text()
        print(f"Reusing saved body {body_path.name} (unchanged, for retries).")
    else:
        refresh_data()
        body_text = json.dumps(build_body(origin_time, origin), indent=2)

    print("\nBody:")
    print(body_text)

    if not args.submit:
        print("\nDRY RUN: nothing sent. Re-run with --submit to submit for real.")
        return

    if not body_path.exists():
        body_path.write_text(body_text)   # saved BEFORE sending
    submit_with_retries(body_text, origin, receipt_path)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as e:
        sys.exit(f"Error: {e}")
