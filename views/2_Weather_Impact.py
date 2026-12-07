"""Analysis 2 — weather and traffic."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.charts import AMBER, GREY, TEAL, WEATHER_COLORS, show, style
from utils.data_loader import load_dataset, load_findings, load_table
from utils.filters import WEATHER_ORDER, empty_guard, sidebar_filters

df, opts = sidebar_filters(load_dataset())
st.title("2 · Weather impact")
st.caption("Hourly Open-Meteo weather matched to every snapshot at the camera's location. "
           "Rain = ≥0.5 mm in the hour of the photo; dry = <0.1 mm; 0.1–0.5 mm is 'drizzle' and left out of rain-vs-dry tests.")
empty_guard(df)
day = df[df["light_condition"] != "night"]


def matched(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    """Rainy minus dry, inside the same camera × hour × weekday/weekend cell."""
    f = frame[frame["is_raining"].notna()]
    cell = f.groupby(["camera_id", "hour", "is_weekend", "is_raining"])[value].mean().unstack("is_raining")
    cell = cell.dropna().rename(columns={1.0: "rainy", 0.0: "dry"})
    if "rainy" not in cell or "dry" not in cell:
        return pd.DataFrame(columns=["rainy", "dry", "diff"])
    cell["diff"] = cell["rainy"] - cell["dry"]
    return cell.reset_index()


st.markdown("##### Fair comparison: rainy vs dry at the same camera and the same hour")
cells = matched(day, "relative_density")
moto = matched(day, "motorcycle_ratio")
conf = matched(day, "mean_confidence")
if len(cells) < 10:
    st.warning("Too few camera-hours with both rainy and dry images under these filters.")
else:
    rng = np.random.default_rng(0)
    boot = rng.choice(cells["diff"].to_numpy(), size=(2000, len(cells))).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    c1, c2, c3 = st.columns(3)
    c1.metric("Change in visible traffic when raining", f"{cells['diff'].mean() * 100:+.1f} pts",
              help="Difference in relative density (percentage points of a camera's normal level)")
    c1.caption(f"95% CI {lo * 100:+.1f} to {hi * 100:+.1f} pts · {len(cells)} matched camera-hours")
    c2.metric("Change in motorcycle share", f"{moto['diff'].mean() * 100:+.1f} pts" if len(moto) else "–")
    c3.metric("Change in YOLO confidence", f"{conf['diff'].mean():+.3f}" if len(conf) else "–",
              help="Lower confidence in rain would hint that the detector struggles, not that traffic changed")
    verdict = ("no clear difference" if lo < 0 < hi else
               "more vehicles visible when raining" if lo > 0 else "fewer vehicles visible when raining")
    st.info(f"**Reading:** with time of day and location held fixed, this week shows **{verdict}**. "
            "Rain may also hide vehicles from the camera (spray, glare, wet lens), so a small negative effect "
            "can be partly a detection effect.")
    fig = px.histogram(cells, x="diff", nbins=40, color_discrete_sequence=[TEAL],
                       labels={"diff": "Rainy − dry relative density (per camera-hour)"},
                       title="Distribution of matched differences")
    fig.add_vline(x=0, line_color=GREY, line_dash="dot")
    fig.add_vline(x=cells["diff"].mean(), line_color=AMBER)
    show(style(fig, height=300, legend=False))

c1, c2 = st.columns(2)
with c1:
    by = (day.groupby("weather_condition")
          .agg(relative_density=("relative_density", "mean"), images=("image_id", "size"))
          .reindex(WEATHER_ORDER).dropna().reset_index())
    fig = px.bar(by, x="weather_condition", y="relative_density", color="weather_condition", text="images",
                 color_discrete_map=WEATHER_COLORS, title="Average relative density by weather (unmatched)",
                 labels={"relative_density": "Relative density", "weather_condition": ""})
    fig.update_traces(texttemplate="n=%{text}", textposition="outside")
    fig.add_hline(y=1, line_dash="dot", line_color=GREY)
    show(style(fig, legend=False))
with c2:
    comp = day.groupby("weather_condition")[["car_count", "motorcycle_count", "bus_count", "truck_count"]].sum()
    comp = comp.reindex(WEATHER_ORDER).dropna()
    comp = comp.div(comp.sum(axis=1), axis=0).reset_index().melt("weather_condition", var_name="vehicle", value_name="share")
    comp["vehicle"] = comp["vehicle"].str.replace("_count", "")
    fig = px.bar(comp, x="weather_condition", y="share", color="vehicle", title="Vehicle mix by weather",
                 color_discrete_map={"car": "#2563EB", "motorcycle": "#F2A541", "bus": "#10A37F", "truck": "#7C5CC4"},
                 labels={"weather_condition": "", "share": "Share of detections"})
    show(style(fig))

c1, c2 = st.columns(2)
with c1:
    h = day.copy()
    h["weather"] = h["is_raining"].map({1.0: "Rain", 0.0: "Dry"}).fillna("Drizzle")
    prof = h[h["weather"] != "Drizzle"].groupby(["hour", "weather"])["relative_density"].mean().reset_index()
    fig = px.line(prof, x="hour", y="relative_density", color="weather", markers=True, title="Hourly profile: rain vs dry",
                  color_discrete_map={"Rain": "#2B6E9E", "Dry": "#E8B04B"}, labels={"relative_density": "Relative density"})
    show(style(fig))
with c2:
    samp = day.dropna(subset=["rainfall"]).sample(min(4000, len(day)), random_state=0)
    fig = px.scatter(samp, x="rainfall", y="relative_density", opacity=0.25, trendline="lowess",
                     color_discrete_sequence=[TEAL], title="Rainfall vs visible traffic (sample of 4,000 images)",
                     labels={"rainfall": "Rain in that hour (mm)", "relative_density": "Relative density"})
    show(style(fig, legend=False))

st.markdown("##### Rain works differently at different times of day (full week, matched)")
per = load_table("rain_effect_by_period.csv")
order = ["early_morning", "morning_rush", "midday", "evening_rush"]
per["time_period"] = pd.Categorical(per["time_period"], order, ordered=True)
per = per.sort_values("time_period")
fig = px.scatter(per, x="time_period", y="mean", error_y=per["ci_high"] - per["mean"],
                 error_y_minus=per["mean"] - per["ci_low"], hover_data=["count"], color_discrete_sequence=[TEAL],
                 labels={"mean": "Rainy − dry relative density", "time_period": ""})
fig.update_traces(marker=dict(size=14))
fig.add_hline(y=0, line_dash="dot", line_color=GREY)
show(style(fig, height=320, legend=False))
st.caption("Dots = mean matched difference, bars = 95% bootstrap CI. Morning rush (07–10h): more vehicles visible "
           "in rain; evening rush (16–19h): fewer. Possible reasons — people switching to cars in the morning, "
           "delaying the trip home in the evening, or the detector struggling in dark, wet dusk — cannot be "
           "separated with snapshot data. Evening rush ends 18:59, so part of it is twilight.")

st.markdown("##### Which locations change most in rain?")
cam_eff = matched(day, "relative_density")
if len(cam_eff):
    per = cam_eff.groupby("camera_id")["diff"].agg(["mean", "count"]).reset_index()
    per = per[per["count"] >= 3].merge(df.drop_duplicates("camera_id")[["camera_id", "camera_name", "dominant_area_type"]],
                                       on="camera_id")
    per = per.sort_values("mean")
    show_n = pd.concat([per.head(8), per.tail(8)])
    show_n["label"] = show_n["camera_id"] + " · " + show_n["camera_name"].str.slice(0, 38)
    fig = px.bar(show_n, x="mean", y="label", orientation="h", color="mean", color_continuous_scale=["#2B6E9E", "#EEE", "#D1495B"],
                 color_continuous_midpoint=0, hover_data=["count", "dominant_area_type"],
                 labels={"mean": "Rainy − dry relative density", "label": ""})
    show(style(fig, height=520, legend=False))
    st.caption("Per-camera effects rest on few matched hours (count ≥ 3) — treat single cameras as anecdotes.")

f = load_findings()["2_weather"]
with st.expander("Full-week statistics (all cameras, no filters)"):
    st.json({k: f[k] for k in ["relative_density", "motorcycle_ratio", "mean_confidence", "hour_share_by_condition"]})
