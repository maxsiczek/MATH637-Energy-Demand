"""
ui.py - small look-and-feel helpers shared by the pages.
"""

from datetime import timedelta

import pandas as pd
import streamlit as st

from data import BUILDING_COLORS, BUILDING_NAMES, demo_forced, demo_mode, source_report

REFRESH_SECONDS = 300   # every page reloads its data every 5 minutes


def page_setup(title):
    """
    Call FIRST on every page. Sets the browser tab title and wide layout,
    starts the automatic refresh, and shows the data source in the sidebar.
    """
    st.set_page_config(page_title=title, layout="wide")
    auto_refresh(REFRESH_SECONDS)
    loaded = pd.Timestamp.now(tz="UTC")
    if demo_forced():
        source = "demo data, forced by ?demo=1 (open the page with ?demo=0 for live data)"
    elif demo_mode():
        source = "demo data (no live data on this machine yet)"
    else:
        source = "live data on the VM"
    st.sidebar.caption(f"Data: {source}  \nUpdated {loaded:%H:%M:%S} UTC, "
                       f"refreshes every {REFRESH_SECONDS // 60} min")
    if not demo_mode():
        bad = source_report()
        bad = bad[bad["state"] == "problem"]
        if not bad.empty:
            st.sidebar.warning(f"{len(bad)} data file(s) don't match data_sources.toml: "
                               + ", ".join(bad["label"]) + ". See Status page → Data sources.")


def auto_refresh(seconds):
    """
    Re-run the whole page every `seconds` so it shows new data without anyone
    pressing reload ("the dashboard must update as new data arrive").

    How: a tiny 'fragment' re-runs on a timer. The first time it runs (together
    with the page) it only arms itself; every later timer tick re-runs the page.
    Widget choices (building, time range, ...) are kept across refreshes.
    """
    st.session_state["_refresh_armed"] = False

    @st.fragment(run_every=timedelta(seconds=seconds))
    def _tick():
        if st.session_state.get("_refresh_armed"):
            st.rerun()
        st.session_state["_refresh_armed"] = True

    _tick()


def color_building_tags():
    """
    Colour each building's tag in multiselect boxes with that building's chart
    colour, instead of Streamlit's default red.

    Streamlit has no built-in option for per-tag colours, so this adds a little
    CSS that finds each tag by its label. If a future Streamlit version changes
    its page structure, the tags simply fall back to the default colour;
    nothing breaks.
    """
    rules = []
    for building, color in BUILDING_COLORS.items():
        label = BUILDING_NAMES[building]
        rules.append(
            f'[data-testid="stMultiSelect"] [data-tag][aria-label="{label}"] '
            f"{{ background-color: {color} !important; color: #ffffff !important; }}"
        )
    st.markdown(f"<style>{' '.join(rules)}</style>", unsafe_allow_html=True)


def stat(container, label, value, detail=None, help=None):
    """
    A big number with an optional grey line of detail underneath.
    (Used instead of st.metric's 'delta', which draws an up/down arrow that
    would wrongly suggest an increase or decrease.)
    """
    with container:
        st.metric(label, value, help=help)
        if detail:
            st.caption(detail)
