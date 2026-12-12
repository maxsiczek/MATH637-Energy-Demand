# MATH 637 · Campus electricity forecasting

This project forecasts instantaneous electricity demand in **kilowatts (kW)** for five University of Delaware buildings. The course API simulates demand using real Delaware weather. Each hourly submission contains ten predictions, one per building at **6 and 24 hours** after the forecast origin.

| Building | API identifier |
| --- | --- |
| Gore Hall | `classroom` |
| Brown Hall | `residence` |
| Building X | `laboratory` |
| Lil Bob Gym | `recreation` |
| Morris Library | `library` |

[Project description](docs/Math637-Project-description.pdf) · [API guide](docs/MATH637_API_Guide.pdf) · [Course scoreboard](https://math637-scoreboard.dominique637.workers.dev)

## Run the dashboard locally

Run commands from the repository root. The following setup uses Python 3.12 on Linux. The dashboard and training scripts use local files and need no API key.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r "dashboard v2/requirements.txt" requests python-dotenv
.venv/bin/python -m streamlit run "dashboard v2/app.py" --server.address 127.0.0.1 --server.port 8502 --server.headless true
```

Open [localhost:8502](http://localhost:8502). On an Azure VM, forward port `8502` through VS Code Remote SSH. The dashboard refreshes every minute while open. Collection and submission run independently through cron.

| View | What it shows |
| --- | --- |
| Demand | Building and date filters, measured demand, peaks and CSV downloads |
| Outlook | A 1–168 hour seasonal forecast with neural network previews at 6 and 24 hours |
| Accepted forecasts | Predictions from API receipts matched to measured demand by building and target time |
| Accuracy | MAE, RMSE, counts and coverage by building and horizon |
| Operations | Latest reading, weather update, acceptance, next deadline and recent error indicators |

The seasonal curve uses the median of available readings at the same UTC hour one, two and three weeks earlier. With no match it falls back to the latest usable reading. **Only receipts establish what the API accepted.** A preview may differ from an earlier submission.

Local coverage divides matched predictions by eligible targets in the selected round-origin window. Missed rounds reduce coverage. Pending and unscorable targets are excluded. Team registration time, missing local receipts and scoring delays can cause differences from the scoreboard.

See the [dashboard guide](dashboard%20v2/README.md) for details. Run its tests from the project root with

```bash
(cd "dashboard v2" && ../.venv/bin/python -m unittest)
```

## Collect or refresh data

Use this step when updating the local history. For API access, create a private `.env` in the repository root or supply `API_KEY` through the environment. Keep the key out of Git, logs and browser code.

```dotenv
API_KEY=replace_with_your_team_key
```

Run demand collection first. The weather collector uses the first demand timestamp to initialize its historical backfill.

```bash
.venv/bin/python src/collect_data.py
.venv/bin/python src/collect_weather.py --max-hours 100
```

- [Demand collection](src/collect_data.py) resumes from the largest saved cursor, deduplicates readings and updates `data/campus_energy_observations.csv`. Each run retrieves up to 100 pages of 96 timestamps.
- [Weather collection](src/collect_weather.py) saves the latest forecast first, then retrieves up to 100 historical hours by default. It writes `data/weather_forecasts.csv` and records progress in `data/weather_checkpoint.txt`. Repeat as needed to catch up. Use `--max-hours 0` for the latest forecast only.

## Train and evaluate

Run both trainers to refresh the models. Each run overwrites its own saved weights and CSV exports. Training is manual. Schedule it outside the submission window so the submitter can read complete model files.

```bash
.venv/bin/python src/train_6h_nn.py
.venv/bin/python src/train_24h_nn.py
```

The [6-hour trainer](src/train_6h_nn.py) also contains the shared network, evaluation and export functions used by the [24-hour trainer](src/train_24h_nn.py). Keep both files together.

Each network predicts all five buildings using 106 inputs, a 32-unit tanh layer and a direct linear connection. Inputs include local calendar indicators, lagged demand, rolling statistics, weekly changes and forecast temperatures. Calendar features use `America/New_York`. API timestamps, round origins and targets use UTC.

Training uses hourly targets and quarter-hour history. The feature cutoff is 12 minutes before each origin. Demand must have been published and weather forecasts received by that cutoff. For a 12:00 UTC origin, the cutoff is 11:48 and the targets are 18:00 that day and 12:00 the following day.

The trainers require at least 336 usable hourly labels after a one-week lag warmup. They select the epoch count on the last 96 training targets and compare the network with Ridge and a weekly baseline on matched hours in the final seven days. They report MAE and RMSE in kW, then refit the network on all eligible history. These are historical evaluations. The dashboard separately measures accepted submissions.

| Output for each horizon (`6h` or `24h`) | Contents |
| --- | --- |
| `models/demand_{horizon}_nn.npz` | Network weights, scaling parameters and feature order |
| `data/training_data_{horizon}.csv` | Training split before imputation, with timestamps, input columns and five targets |
| `data/ridge_feature_importance_{horizon}.csv` | Signed Ridge coefficients in kW per input standard deviation, ranked by absolute magnitude per building |

## Preview or submit a round

[The model submitter](src/submit_model_predictions.py) reads the API clock, round status and target times. It loads both saved networks without retraining. A preview needs the API key and makes a status request, but saves no bundle and sends no predictions.

```bash
.venv/bin/python src/submit_model_predictions.py --dry-run
```

**Live submission locks the first accepted bundle for the round.** Use only one submission job per team. If cron is already active, let it handle live submissions. For manual operation during the 15 minutes strictly before the UTC origin, run

```bash
.venv/bin/python src/submit_model_predictions.py
```

The script saves `data/submissions/YYYYMMDD_HHMM_forecast.json` before posting. It saves the corresponding `_receipt.json` on acceptance. Retries reuse the exact saved body, including a bundle created by an earlier model. An existing receipt skips the POST. Keep the legacy `src/submit_predictions.py` out of the active schedule.

## Schedule on Linux

The [cron reference](mycron.txt) assumes the checkout is at `$HOME/MATH637-Energy-Demand` and `flock` is installed at `/usr/bin/flock`. Check `crontab -l` first. Use `crontab -e` to add only missing job lines and adjust the paths for your host. Editing `mycron.txt` alone does not change the active schedule.

| Minutes each hour | Job | Log |
| --- | --- | --- |
| 01, 16, 31, 46 | Collect new demand | `~/collection.log` |
| 47 | Collect weather and resume backfill | `~/weather.log` |
| 50, 53, 58 | Submit or retry the next round | `~/submission.log` |

Each job has its own nonblocking lock to skip overlapping runs. The VM and cron service must stay active. The dashboard is launched separately.

## Monitor and recover

```bash
crontab -l
tail -n 20 ~/collection.log ~/weather.log ~/submission.log
tail -n 20 data/submissions/submission.log
ls -lt data/submissions/*_receipt.json | head
```

| Symptom | Action |
| --- | --- |
| Stale readings after downtime | Check the logs and restart collection in demand-first order. Preserve the CSVs and weather checkpoint so the collectors can resume. |
| Missing model or schema mismatch | Rerun both trainers, then verify the ten predictions with `--dry-run`. |
| Forecast file without a receipt | Preserve the JSON. During the same window the next attempt retries it. After the deadline, check `GET /v1/submissions?origin_time=...` for acceptance. A missed round cannot be backdated. |
| HTTP 401 | Check the team key and the environment available to the cron user. |
| HTTP 429 or temporary server errors | Honor `Retry-After` for rate limits and use increasing delays for temporary failures. The scripts rely on fixed cron retries and do not automatically enforce these delays. Pause conflicting jobs if necessary. |

The team shares 30 requests per UTC clock minute and 5,000 per UTC day. Coordinate backfills and retries across machines.
