# Dashboard

Streamlit web dashboard for the MATH 637 forecasting system. It shows historical demand,
model forecasts from 1 hour to 1 week, accepted forecasts against actual demand, accuracy
and coverage, and system status. It runs on the Azure VM and reads the pipeline's CSV
files; it never writes them.

## Run it on your laptop

From the repo's top folder, with a virtual environment active:

```
pip install -r dashboard/requirements.txt
python dashboard/make_demo_data.py data/energy_history.csv     # once: builds made-up demo data
streamlit run dashboard/app.py
```

Without live data the dashboard shows the demo data. The sidebar always says which data
you're looking at.

## Where it gets its data

| File | Role |
|---|---|
| `data_sources.toml` | **The settings:** where the pipeline's CSV files are and what their columns are called. Edit this, not the code, when the pipeline's format changes |
| `sources.py` | Reads the files leniently and converts them to the dashboard's standard tables (renames columns, UTC times, building names, wide to long) |
| `data.py` | What the pages call (`load_observations()`, ...). Caching, and fill-ins for anything the pipeline doesn't record |
| `check_sources.py` | Says whether each file can be read with the current settings, and what to fix |
| `make_demo_data.py` | Builds `demo_data/` (not committed) |

Only the demand readings are required; every other table is optional. Pages show "not
available yet" for anything missing, and the dashboard fills in where it safely can:

- **No baseline runs:** "same time last week" is calculated from the readings.
- **No heartbeat file:** each program's last run is estimated from when its data file last changed.
- **No submitted-predictions file:** the values are taken from the forecast run of each accepted round.

Check the pipeline's files at any time:

```
python dashboard/check_sources.py          # the live folder
python dashboard/check_sources.py --show   # also shows rows as the dashboard sees them
python dashboard/check_sources.py --demo   # the demo data
```

The live folder is `data_folder` in `data_sources.toml`, or the environment variable
`M637_DATA_DIR` (the VM service sets it).

## Pages

| Page | File | Shows |
|---|---|---|
| Status (home) | `app.py` | Latest reading, latest accepted bundle, next deadline, rounds accepted in 24 h, API quota, a 7-day round-by-round grid, pipeline programs, problems, data sources |
| Demand | `pages/1_Demand.py` | Demand per building with time-range controls, temperature panel |
| Forecasts | `pages/2_Forecasts.py` | Model forecast 1 h to 1 week with the baseline; ★ marks values sent to the API |
| Accepted Forecasts | `pages/3_Accepted_Forecasts.py` | Accepted 6 h / 24 h forecasts against actual demand, errors, missed rounds |
| Accuracy | `pages/4_Accuracy.py` | Skill vs. same time last week; MAE, RMSE and counts by building and horizon; official API scoreboard |

Add `?demo=1` to the address to show demo data, for example if live data is unavailable
during a presentation. `?demo=0` switches back.

## Hosting on the VM

See `deploy/VM_SETUP.md`. In short: clone the repo to `/opt/m637`, create `.venv`, install
`requirements.txt`, set the pipeline's folder in `deploy/m637-dashboard.service`, install the
service, and open port 8501 in Azure. To update after a push:
`sh /opt/m637/dashboard/deploy/update_dashboard.sh`.
