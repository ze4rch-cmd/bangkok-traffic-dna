"""Analysis 1 — general traffic conditions."""
from __future__ import annotations

from pathlib import Path

import plotly.express as px
import streamlit as st

from utils.charts import SEQ_SCALE, TEAL, VEHICLE_COLORS, show, style
from utils.data_loader import DAY_ORDER, ROOT, load_dataset
from utils.filters import empty_guard, sidebar_filters

df, opts = sidebar_filters(load_dataset())
st.title("1 · Traffic conditions")
st.caption("When and where Bangkok roads look busiest — measured as visible vehicles in CCTV snapshots.")
empty_guard(df)

metric = st.radio("Measure", ["relative_density", "total_vehicles"], horizontal=True,
                  format_func=lambda m: {"relative_density": "Relative density (camera-normalised)",
                                         "total_vehicles": "Raw vehicles per image"}[m])

c1, c2 = st.columns([1.2, 1])
with c1:
    hourly = df.groupby("hour")[metric].agg(["mean", "count"]).reset_index()
    fig = px.area(hourly, x="hour", y="mean", labels={"mean": metric.replace("_", " "), "hour": "Hour of day"},
                  color_discrete_sequence=[TEAL], title="Average through the day")
    show(style(fig, legend=False))
with c2:
    heat = df.pivot_table(index="day_of_week", columns="hour", values=metric, aggfunc="mean", observed=True)
    heat = heat.reindex([d for d in DAY_ORDER if d in heat.index])
    fig = px.imshow(heat, aspect="auto", color_continuous_scale=SEQ_SCALE, title="Day × hour heatmap",
                    labels=dict(color=metric.replace("_", " "), x="Hour", y=""))
    show(style(fig, legend=False))

st.markdown("##### Rush hours (weekdays)")
wd = df[~df["is_weekend"]].groupby("hour")["relative_density"].mean()
if len(wd):
    am = wd.loc[6:11].idxmax() if len(wd.loc[6:11]) else None
    pm = wd.loc[12:21].idxmax() if len(wd.loc[12:21]) else None
    a, b, c = st.columns(3)
    if am is not None:
        a.metric("Morning peak", f"{am:02d}:00", f"{(wd[am] - 1) * 100:+.0f}% vs normal")
    if pm is not None:
        b.metric("Afternoon / evening peak", f"{pm:02d}:00", f"{(wd[pm] - 1) * 100:+.0f}% vs normal")
    c.metric("Quietest daytime hour", f"{wd.loc[6:18].idxmin():02d}:00", f"{(wd.loc[6:18].min() - 1) * 100:+.0f}% vs normal")
    st.caption("“vs normal” compares with each camera's own median daytime count. "
               "Morning 07:15–08:45 has many blank frames (system outage), so the morning peak is measured on fewer images.")

st.markdown("##### Busiest and quietest cameras")
per_cam = (df.groupby(["camera_id", "camera_name"])
           .agg(median_vehicles=("total_vehicles", "median"), mean_vehicles=("total_vehicles", "mean"),
                peak_ratio=("relative_density", lambda s: s.quantile(0.9)), images=("image_id", "size"))
           .reset_index().sort_values("median_vehicles", ascending=False))
per_cam["label"] = per_cam["camera_id"] + " · " + per_cam["camera_name"].str.slice(0, 40)
k = st.slider("Show top / bottom", 5, 20, 10)
c1, c2 = st.columns(2)
for col, part, title in [(c1, per_cam.head(k), "Most visible vehicles (median per image)"),
                         (c2, per_cam.tail(k).iloc[::-1], "Fewest visible vehicles")]:
    fig = px.bar(part, x="median_vehicles", y="label", orientation="h", color_discrete_sequence=[TEAL],
                 hover_data=["mean_vehicles", "images"], title=title, labels={"median_vehicles": "Median vehicles", "label": ""})
    fig.update_yaxes(autorange="reversed")
    with col:
        show(style(fig, height=60 + 28 * k, legend=False))
st.caption("Raw counts depend on how much road each camera sees — a wide junction view always shows more cars "
           "than a narrow side street. Use them to rank *views*, and relative density to compare *patterns*.")

st.markdown("##### Vehicle composition by hour")
comp = df.groupby("hour")[["car_count", "motorcycle_count", "bus_count", "truck_count"]].sum()
comp = comp.div(comp.sum(axis=1), axis=0).reset_index().melt("hour", var_name="vehicle", value_name="share")
comp["vehicle"] = comp["vehicle"].str.replace("_count", "")
fig = px.bar(comp, x="hour", y="share", color="vehicle", color_discrete_map=VEHICLE_COLORS,
             labels={"share": "Share of detections", "hour": "Hour"})
show(style(fig, height=320))

st.markdown("##### Camera drill-down")
choice = st.selectbox("Camera", per_cam["label"].tolist())
cam_id = choice.split(" · ")[0]
one = df[df["camera_id"] == cam_id]
fig = px.scatter(one, x="timestamp", y="total_vehicles", color="weather_condition", opacity=0.75,
                 labels={"total_vehicles": "Vehicles", "timestamp": ""}, title="Every usable snapshot of this camera")
show(style(fig, height=300))
annotated = ROOT / "assets" / "annotated" / f"{cam_id}.jpg"
if annotated.exists():
    st.image(str(annotated), caption="Example YOLO detections for this camera (boxes drawn by the pipeline)", width=520)
else:
    st.caption("No annotated example saved for this camera.")
