"""Overview page (opened first)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.charts import TEAL, VEHICLE_COLORS, WEEK_COLORS, camera_map, show, style
from utils.data_loader import load_cameras, load_dataset, load_findings
from utils.filters import empty_guard, sidebar_filters

df_all = load_dataset()
cams = load_cameras()
findings = load_findings()
df, opts = sidebar_filters(df_all)

st.title("Bangkok Traffic DNA")
st.markdown("#### What shapes traffic at 100 Bangkok CCTV cameras — time, weather, day of week, "
            "holidays and what is nearby")
st.caption("61,319 CCTV snapshots (25–31 Aug 2026, 06:00–21:00) → YOLO vehicle counts → merged with "
           "Open-Meteo weather, a scraped Thai holiday calendar and OpenStreetMap points of interest.")
empty_guard(df)

ds = findings["dataset"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Images collected", f"{ds['images_total']:,}")
c2.metric("Usable images", f"{len(df):,}", help="After removing blank, frozen, test-pattern frames and applying filters")
c3.metric("Cameras", f"{df['camera_id'].nunique()}")
c4.metric("Vehicle detections", f"{int(df['total_vehicles'].sum()):,}",
          help="Sum of detections over all images. The same car appears in many snapshots, "
               "so this is NOT a count of unique vehicles.")
c5.metric("Avg vehicles / image", f"{df['total_vehicles'].mean():.1f}")

left, right = st.columns([1.35, 1])
with left:
    st.markdown("##### Where the cameras are")
    per_cam = df.groupby("camera_id").agg(mean_vehicles=("total_vehicles", "mean"), images=("image_id", "size")).reset_index()
    m = cams[["camera_id", "location_en", "latitude", "longitude", "dominant_area_type"]].merge(per_cam, on="camera_id", how="inner")
    m["mean_vehicles"] = m["mean_vehicles"].round(1)
    fig = camera_map(m, color="mean_vehicles", size="mean_vehicles", continuous=True,
                    hover=["camera_id", "mean_vehicles", "dominant_area_type"], height=470)
    show(fig)
    st.caption("Colour and size = average visible vehicles per image at that camera (raw counts — "
               "cameras see different road areas, so later pages use camera-normalised density).")
with right:
    st.markdown("##### Vehicle mix")
    comp = df[["car_count", "motorcycle_count", "bus_count", "truck_count"]].sum().rename(lambda s: s.replace("_count", ""))
    fig = px.pie(values=comp.values, names=comp.index, hole=0.55, color=comp.index, color_discrete_map=VEHICLE_COLORS)
    fig.update_traces(textinfo="label+percent", sort=False)
    show(style(fig, height=300, legend=False))
    st.caption("Motorcycles are likely under-counted: they are small in 352×288 images "
               "(see Data Quality page for the measured error).")
    hourly = df.groupby(["hour", "is_weekend"])["relative_density"].mean().reset_index()
    hourly["week"] = hourly["is_weekend"].map({True: "Weekend", False: "Weekday"})
    fig = px.line(hourly, x="hour", y="relative_density", color="week", markers=True, color_discrete_map=WEEK_COLORS,
                  labels={"relative_density": "Relative density", "hour": "Hour"})
    fig.add_hline(y=1, line_dash="dot", line_color="#8A99A6")
    show(style(fig, height=250))

st.markdown("##### Busiest observed periods")
top = (df.groupby(["date", "hour"])["relative_density"].mean().sort_values(ascending=False).head(8).reset_index())
top["when"] = top.apply(lambda r: f"{pd.Timestamp(r['date']):%a %d %b} · {int(r['hour']):02d}:00", axis=1)
fig = px.bar(top, x="relative_density", y="when", orientation="h", color_discrete_sequence=[TEAL],
             labels={"relative_density": "Mean relative density (1.0 = normal for each camera)", "when": ""})
fig.update_yaxes(autorange="reversed", type="category")
show(style(fig, height=300, legend=False))

with st.expander("How to read this dashboard"):
    st.markdown("""
- **CCTV snapshots measure how many vehicles are visible**, not speed, flow or travel time. A queue of
  stopped cars and a busy free-flowing road can look similar.
- **Relative density** = vehicles in an image ÷ that camera's own median daytime count. 1.0 is a normal
  moment *for that camera*; 1.5 means 50% more vehicles than usual. This makes cameras with different
  road areas comparable.
- **Traffic index** = percentile (0–100) of an image within its own camera.
- All numbers come from one week (25–31 Aug 2026). Patterns describe this week, not Bangkok in general.
""")
