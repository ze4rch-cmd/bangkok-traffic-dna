"""Bangkok Traffic DNA — Streamlit dashboard entry point.

Run:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Bangkok Traffic DNA", page_icon="🚦", layout="wide")

pages = [
    st.Page("views/0_Overview.py", title="Overview", icon="🏠", default=True),
    st.Page("views/1_Traffic_Conditions.py", title="1 · Traffic conditions", icon="🚦"),
    st.Page("views/2_Weather_Impact.py", title="2 · Weather impact", icon="🌧️"),
    st.Page("views/3_Day_of_Week.py", title="3 · Day of week", icon="📅"),
    st.Page("views/4_Holidays.py", title="4 · Holidays", icon="🎌"),
    st.Page("views/5_Infrastructure.py", title="5 · Surroundings", icon="🏙️"),
    st.Page("views/6_Combined_Insights.py", title="6 · Combined & insights", icon="🧬"),
    st.Page("views/7_Data_Quality_Method.py", title="7 · Data quality & method", icon="🔬"),
]
st.navigation(pages).run()
st.sidebar.caption("Bangkok Traffic DNA · 2190513 Data Science (ICE) · 2026/1")
