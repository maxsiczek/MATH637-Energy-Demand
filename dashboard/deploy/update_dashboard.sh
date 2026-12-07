#!/bin/sh
# Pull the newest code from GitHub and restart the dashboard. Run on the VM:
#     sh /opt/m637/dashboard/deploy/update_dashboard.sh
# The pipeline's data files are not touched.
set -e
cd /opt/m637
git pull --ff-only
.venv/bin/pip install --quiet -r dashboard/requirements.txt
.venv/bin/python dashboard/make_demo_data.py          # refresh the ?demo=1 fallback data
sudo systemctl restart m637-dashboard
sleep 3
systemctl --no-pager --lines=0 status m637-dashboard
.venv/bin/python dashboard/check_sources.py | tail -4
