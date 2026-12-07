# Bangkok Traffic DNA - Streamlit dashboard.   Run:  streamlit run app.py
import streamlit as st

import dashboard_pages as p

st.set_page_config(page_title="Bangkok Traffic DNA", layout="wide")
pages = [
    st.Page(p.overview, title="Overview", url_path="overview", default=True),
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
