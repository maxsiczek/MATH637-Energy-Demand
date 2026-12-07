# Hosting the dashboard on the Azure VM

The Streamlit dashboard runs on the same Azure Linux VM as the pipeline and reads the
pipeline's CSV files directly from the VM's disk. `systemd` keeps it running: it starts at
boot, restarts after a crash, and keeps going when nobody is logged in. People open
`http://<VM address>:8501`.

The dashboard only **reads** the pipeline's files. It never writes them and doesn't need
the API key. Collection and submission don't depend on it.

The commands assume Ubuntu, the login `azureuser` (the Azure default), and the repo in
`/opt/m637`. If yours differ, change them below and in `m637-dashboard.service`.

---

## Part A. What you need from teammates (once)

1. **The VM's public IP address** (Azure portal → the VM → Overview).
2. **SSH access for you.** On your laptop, in PowerShell, run `ssh-keygen -t ed25519` and
   press Enter at each question. Send the Azure owner the one line in
   `C:\Users\<you>\.ssh\id_ed25519.pub` (the public key; safe to share, unlike the file
   without `.pub`). They add it in the portal (VM → Help → Reset password → Add SSH public key).
3. **Port 8501 opened** in Azure (Part C), or permission to do it.
4. **Where the pipeline writes its CSV files** (a folder path on the VM), and ideally one
   example of each file. You'll point the dashboard at that folder and match the column
   names in `dashboard/data_sources.toml` (Part B, step 8).

## Part B. Set up (once)

**1. Log in** from PowerShell on your laptop: `ssh azureuser@<VM-IP>`. Everything below is
typed on the VM.

**2. Install tools:**
```
sudo apt update && sudo apt install -y python3-venv git
```

**3. Get the code.** If the team repo is already cloned in `/opt/m637` (for the pipeline),
use that copy: `cd /opt/m637 && git pull`, then skip to step 4. Otherwise:
```
sudo mkdir -p /opt/m637 && sudo chown -R $USER:$USER /opt/m637
ssh-keygen -t ed25519 -f ~/.ssh/m637_deploy -N ""
cat ~/.ssh/m637_deploy.pub
```
Copy the printed line. On GitHub: repo → Settings → Deploy keys → Add deploy key → paste,
leave "Allow write access" **unticked** → Add key (ask the repo owner if you don't see
Settings). Then:
```
printf 'Host github.com\n  IdentityFile ~/.ssh/m637_deploy\n' >> ~/.ssh/config
git clone git@github.com:<OWNER>/<REPO>.git /opt/m637
```
Type `yes` when asked about GitHub's fingerprint.

**4. Python environment and packages:**
```
cd /opt/m637
python3 -m venv .venv
.venv/bin/pip install -r dashboard/requirements.txt
```
If the pipeline already has a `.venv` here, this just adds the dashboard's packages to it.

**5. Demo data** (shown until live data is found, and for `?demo=1`):
```
.venv/bin/python dashboard/make_demo_data.py data/energy_history.csv
```
Use the actual name of the Canvas history file in the repo.

**6. Swap,** because the VM has only about 1 GiB of memory. Skip this if `free -h` already
shows swap:
```
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

**7. Point the dashboard at the pipeline's folder.** Open the service file:
```
nano dashboard/deploy/m637-dashboard.service
```
Set `Environment=M637_DATA_DIR=` to the pipeline's folder, for example
`/opt/m637/data/live`. Check `User=` too. Save with Ctrl+O, Enter, then exit with Ctrl+X.

**8. Check the dashboard can read the files:**
```
M637_DATA_DIR=/opt/m637/data/live .venv/bin/python dashboard/check_sources.py --show
```
Each line says OK, FIX (with what's wrong) or MISS (file not found yet). Fix by editing
`dashboard/data_sources.toml`: the file names and what each column is called. Then run the
check again. **Make the change on your laptop, commit and push**, then `git pull` on the VM.
That keeps the VM and GitHub the same.

**9. Try it by hand** (port 8501 must be open, Part C):
```
M637_DATA_DIR=/opt/m637/data/live .venv/bin/streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
```
Open `http://<VM-IP>:8501`. The sidebar says "live data on the VM", or "demo data" if no
readings file was found. Press **Ctrl+C** to stop.

**10. Install the service:**
```
sudo cp dashboard/deploy/m637-dashboard.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now m637-dashboard
systemctl status m637-dashboard
```
"active (running)" means it works. The page now stays up after you log out.

**11. Reboot test:** `sudo reboot`, wait a minute, open the address again.

## Part C. Open port 8501 in Azure (once)

Azure portal → the VM → **Networking** → **Create port rule** → **Inbound port rule**:
destination port **8501**, protocol **TCP**, source **Any** (or the university's address
ranges, to limit who can see it), action **Allow**, name `Allow-Streamlit-8501`.

Optional, for a readable address: VM → Overview → **DNS name** → set a label such as
`m637-energy`. The address becomes `http://m637-energy.<region>.cloudapp.azure.com:8501`.

## Part D. Everyday tasks

| Task | Command (on the VM) |
|---|---|
| Deploy new dashboard code after pushing to GitHub | `sh /opt/m637/dashboard/deploy/update_dashboard.sh` |
| Is it running? | `systemctl status m637-dashboard` |
| Its log (Ctrl+C stops watching) | `journalctl -u m637-dashboard -f` |
| Restart | `sudo systemctl restart m637-dashboard` |
| Can it read the pipeline's files? | `cd /opt/m637 && M637_DATA_DIR=/opt/m637/data/live .venv/bin/python dashboard/check_sources.py` |

New data appears without a restart: files are re-read when they change, and pages refresh
every 5 minutes. Restart only after code or settings changes (the update script does it).

## Part E. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Browser can't reach the page | Port rule missing (Part C); service not running (`systemctl status`); wrong IP |
| Sidebar says "demo data" on the VM | No readings file where the settings say: check `M637_DATA_DIR` in the service file and `[observations] file` in `data_sources.toml`; run `check_sources.py` |
| Sidebar warns "data file(s) don't match" | A column name or file changed: run `check_sources.py`, fix `data_sources.toml`, push, update |
| A page says "not available yet" | That file isn't set up or doesn't exist yet. Normal until the pipeline writes it |
| Times look shifted by 4–5 hours | The pipeline writes local times without a zone: set `naive_timezone = "America/New_York"` |
| Service keeps restarting | `journalctl -u m637-dashboard -n 50` shows the Python error, usually a missing package (step 4) or a wrong path in the service file |
| `git pull` refuses ("local changes") | Something was edited directly on the VM. Edit on your laptop and push; on the VM run `git stash`, then pull again |
