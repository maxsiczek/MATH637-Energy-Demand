# Campus electricity demand

From the repository root on the collector host, run

```bash
.venv/bin/python -m pip install -r 'dashboard v2/requirements.txt'
.venv/bin/python -m streamlit run 'dashboard v2/app.py' --server.address 127.0.0.1 --server.port 8502 --server.headless true
```

Forward port 8502 in VS Code Remote SSH and open http://localhost:8502.
Use the same OS account as the collectors for access to their home-directory logs.
Run tests from this folder with `../.venv/bin/python -m unittest`.

The app reads the two local CSVs, saved neural models, trainer feature functions,
receipt JSON files and log tails every minute while open. It needs no API key.
Keep the existing collection and submission cron jobs running independently.
The dashboard neither retrains models nor submits forecasts.

All times are UTC. The outlook starts one hour after the next round origin.
The seasonal median uses the previous three matching UTC weeks where available.
Neural points are previews using available inputs and the training cutoff at :48.
The accepted chart uses only saved API receipts, including earlier model versions.

Accuracy uses a rolling interval of round origins. For each building and horizon
the denominator counts scorable observed target hours, including missed rounds.
The numerator counts matching receipt predictions. Missing or excluded targets do
not affect scores. Local results may differ from the scoreboard if the window
predates team registration, local files are missing, or scoring is delayed.
The dashboard estimates deadlines from the host UTC clock. Keep it synchronized.
