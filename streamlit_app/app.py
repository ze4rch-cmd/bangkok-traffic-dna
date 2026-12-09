# the website menu.  run from the main folder:  streamlit run app.py
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent)):   # so "import tools" and "import model_training" work
    if p not in sys.path:
        sys.path.insert(0, p)

import all_pages as p  # noqa: E402

st.set_page_config(page_title="Bangkok Traffic DNA", layout="wide")
pages = [
    st.Page(p.business_finder, title="Business finder (main model)", url_path="business", default=True),
    st.Page(p.overview, title="Overview", url_path="overview"),
    st.Page(p.traffic_conditions, title="1 · Traffic conditions", url_path="traffic"),
    st.Page(p.weather, title="2 · Weather impact", url_path="weather"),
    st.Page(p.day_of_week, title="3 · Day of week", url_path="day-of-week"),
    st.Page(p.holidays, title="4 · Holidays", url_path="holidays"),
    st.Page(p.surroundings, title="5 · Surroundings", url_path="surroundings"),
    st.Page(p.combined, title="6 · Combined & insights", url_path="insights"),
    st.Page(p.data_quality, title="7 · Data quality & method", url_path="method"),
]
st.navigation(pages).run()
st.sidebar.caption("Bangkok Traffic DNA · 2190513 Data Science (ICE) · 2026/1")
