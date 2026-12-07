"""
check_sources.py - shows whether the dashboard can read the pipeline's CSV files with the
current data_sources.toml, and what to change if not. Run it whenever your teammates'
files appear or change format.

Run from the repo's top folder (with .venv active):

    python dashboard/check_sources.py            # the live folder (data_sources.toml)
    python dashboard/check_sources.py --demo     # the demo data
    python dashboard/check_sources.py --show     # also print the first rows as the dashboard sees them

On the VM:  cd /opt/m637 && .venv/bin/python dashboard/check_sources.py
It only reads files; it never changes them.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sources as src  # noqa: E402

demo, show = "--demo" in sys.argv, "--show" in sys.argv
cfg = src.default_config() if demo else src.load_config()
folder = src.DEMO_DIR if demo else src.data_folder(cfg)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)

print(f"Settings: {'built-in demo format' if demo else src.CONFIG_PATH}")
print(f"Folder:   {folder}{'' if folder.exists() else '   <-- does not exist yet'}\n")

usable = 0
for table in src.STANDARD:
    tcfg = cfg.get(table) or {}
    pattern = tcfg.get("file", "")
    label = f"[{table}]"
    if not pattern:
        print(f"--    {label:15s} not set up (file = \"\") - that part of the dashboard shows 'not available'")
        continue
    files = src.files_for(table, cfg, folder)
    if not files:
        req = " REQUIRED - the dashboard shows demo data until it exists" if table == "observations" else ""
        print(f"MISS  {label:15s} no file matches '{pattern}'{req}")
        continue
    parts, problems, notes = [], [], []
    for f in files:
        try:
            raw = src.read_csv_safely(f)
        except Exception as exc:
            problems.append(f"can't read {f.name}: {exc}")
            continue
        df, p, n = src.standardize(table, raw, cfg, f.name)
        parts.append(df)
        problems += p
        notes += n
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    status = "FIX " if problems else "OK  "
    usable += 0 if problems else 1
    extra = ""
    time_col = src.STANDARD[table]["times"][0]
    if len(df) and time_col in df:
        extra = f", {df[time_col].min():%d %b %H:%M} to {df[time_col].max():%d %b %H:%M} UTC"
    print(f"{status}  {label:15s} {len(files)} file(s), {len(df):,} usable rows{extra}")
    for p in dict.fromkeys(problems):
        print(f"        problem: {p}")
    for n in list(dict.fromkeys(notes))[:3]:
        print(f"        note:    {n}")
    if show and len(df):
        print(df.head(3).to_string(index=False).replace("\n", "\n        ").join(["        ", ""]))

print(f"\n{usable} of {len(src.STANDARD)} tables usable.")
print("To fix a problem: open dashboard/data_sources.toml, set 'file' and the column names to what the\n"
      "pipeline writes, save, and run this again. The dashboard picks up the change on its next refresh.")
