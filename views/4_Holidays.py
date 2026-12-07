"""Analysis 4 — holidays and special days (coverage check)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.charts import AMBER, GREY, NAVY, RED, TEAL, show, style
from utils.data_loader import load_dataset, load_findings, load_table

df = load_dataset()
f = load_findings()["4_holidays"]
cal = load_table("holiday_calendar.csv")
cal["date"] = pd.to_datetime(cal["date"])

st.title("4 · Holidays and special days")
st.error(f"**No holiday falls inside the CCTV window ({f['window'][0]} → {f['window'][1]}).** "
         f"Images on a holiday: **{f['images_on_holidays']}**. A holiday-vs-normal comparison is therefore not "
         "possible with this dataset, and this page reports that instead of inventing one.", icon="🚫")

c1, c2, c3 = st.columns(3)
c1.metric("Holidays scraped for 2026", f"{len(cal)}", help="officeholidays.com, Requests + BeautifulSoup")
before, after = f["nearest_before"][0], f["nearest_after"][0]
c2.metric("Nearest public holiday before", before["date"], before["holiday_name"], delta_color="off")
c3.metric("Nearest public holiday after", after["date"], after["holiday_name"], delta_color="off")

st.markdown("##### 2026 holiday calendar vs the CCTV observation week")
colors = {"public": RED, "government_only": AMBER, "regional": GREY, "observance": "#9CC7D9"}
fig = go.Figure()
for kind, part in cal.groupby("holiday_type"):
    fig.add_trace(go.Scatter(x=part["date"], y=[kind.replace("_", " ")] * len(part), mode="markers",
                             marker=dict(size=13, color=colors.get(kind, NAVY), line=dict(color="white", width=1)),
                             name=kind.replace("_", " "), text=part["holiday_name"],
                             hovertemplate="%{text}<br>%{x|%a %d %b}<extra></extra>"))
fig.add_vrect(x0="2026-08-25", x1="2026-09-01", fillcolor=TEAL, opacity=0.18, line_width=0,
              annotation_text="CCTV week", annotation_position="top left")
show(style(fig, height=300))

st.dataframe(cal[["date", "holiday_name", "holiday_type", "source_type", "comment"]].assign(
    date=lambda d: d["date"].dt.strftime("%a %d %b %Y")), hide_index=True, width="stretch", height=300)

st.markdown("##### What the week does contain")
st.markdown(f"""
- The week starts **{(pd.Timestamp(f['window'][0]) - pd.Timestamp(before['date'])).days} days after** the Queen Mother's
  Birthday / Mother's Day (12 Aug) and ends **{(pd.Timestamp(after['date']) - pd.Timestamp(f['window'][1])).days} days before**
  the next public holiday — a "normal" week, far from any long weekend.
- **Monday 31 Aug** is the last day of the month, a common payday in Thailand. With a single Monday it cannot
  be separated from ordinary Monday traffic; the Day-of-Week page shows it next to Friday.
- **Thursday 27 Aug** morning is a data special case: most cameras sent blank frames during the morning rush
  (see Data Quality), so Thursday is the least reliable day.
- Schools and universities were in term (first semester runs roughly mid-May to early October), so school-area
  results on the Infrastructure page reflect normal school days.
""")
st.info("**How to answer the holiday question properly:** collect CCTV snapshots across a holiday such as "
        "13 Oct 2026 (King Bhumibol Memorial Day) or the 5 Dec long weekend, plus a normal week before and after. "
        "The holiday scraper and the whole pipeline in this project already handle that — only the images are missing.")
