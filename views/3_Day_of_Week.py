"""Analysis 3 — day of week."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from utils.charts import GREY, SEQ_SCALE, TEAL, VEHICLE_COLORS, WEEK_COLORS, show, style
from utils.data_loader import DAY_ORDER, load_dataset
from utils.filters import empty_guard, sidebar_filters

df, opts = sidebar_filters(load_dataset())
st.title("3 · Day of week")
st.warning("The dataset covers exactly one week (Tue 25 – Mon 31 Aug 2026), so each weekday appears **once**. "
           "A day can look busy because of that day's weather or events, not because of the weekday itself. "
           "Thursday 27 Aug also lost most of its morning images to a camera-system outage.", icon="⚠️")
empty_guard(df)

day = df[df["hour"].between(7, 18)]
by = (day.groupby("day_of_week", observed=True)
      .agg(relative_density=("relative_density", "mean"), vehicles=("total_vehicles", "mean"),
           images=("image_id", "size"), rain_share=("is_raining", "mean")).reindex(DAY_ORDER).dropna(how="all").reset_index())
by["date"] = by["day_of_week"].map(df.drop_duplicates("day_of_week").set_index("day_of_week")["date"].astype(str).to_dict())
by["kind"] = by["day_of_week"].isin(["Saturday", "Sunday"]).map({True: "Weekend", False: "Weekday"})

c1, c2 = st.columns([1.2, 1])
with c1:
    fig = px.bar(by, x="day_of_week", y="relative_density", color="kind", color_discrete_map=WEEK_COLORS,
                 hover_data=["date", "images", "rain_share"], title="Average relative density, 07:00–18:59",
                 labels={"relative_density": "Relative density", "day_of_week": ""})
    fig.add_hline(y=1, line_dash="dot", line_color=GREY)
    show(style(fig))
with c2:
    wk = df.copy()
    wk["kind"] = wk["is_weekend"].map({True: "Weekend", False: "Weekday"})
    prof = wk.groupby(["hour", "kind"])["relative_density"].mean().reset_index()
    fig = px.line(prof, x="hour", y="relative_density", color="kind", markers=True, color_discrete_map=WEEK_COLORS,
                  title="Weekday vs weekend through the day", labels={"relative_density": "Relative density"})
    fig.add_hline(y=1, line_dash="dot", line_color=GREY)
    show(style(fig))

heat = df.pivot_table(index="day_of_week", columns="hour", values="relative_density", aggfunc="mean", observed=True)
heat = heat.reindex([d for d in DAY_ORDER if d in heat.index])
fig = px.imshow(heat, aspect="auto", color_continuous_scale=SEQ_SCALE, title="Day × hour — where the peaks move",
                labels=dict(color="Relative density", x="Hour", y=""))
show(style(fig, height=330))

c1, c2 = st.columns(2)
with c1:
    peaks = (df[df["hour"].between(6, 21)].groupby(["day_of_week", "hour"], observed=True)["relative_density"].mean()
             .reset_index())
    am = peaks[peaks["hour"] <= 11].loc[lambda d: d.groupby("day_of_week", observed=True)["relative_density"].idxmax()]
    pm = peaks[peaks["hour"] >= 12].loc[lambda d: d.groupby("day_of_week", observed=True)["relative_density"].idxmax()]
    table = am[["day_of_week", "hour"]].rename(columns={"hour": "morning peak"}).merge(
        pm[["day_of_week", "hour"]].rename(columns={"hour": "afternoon/evening peak"}), on="day_of_week")
    st.markdown("##### Does the rush hour move?")
    st.dataframe(table, hide_index=True, width="stretch")
with c2:
    comp = day.groupby("day_of_week", observed=True)[["car_count", "motorcycle_count", "bus_count", "truck_count"]].sum()
    comp = comp.div(comp.sum(axis=1), axis=0).reset_index().melt("day_of_week", var_name="vehicle", value_name="share")
    comp["vehicle"] = comp["vehicle"].str.replace("_count", "")
    fig = px.bar(comp, x="day_of_week", y="share", color="vehicle", color_discrete_map=VEHICLE_COLORS,
                 title="Vehicle mix by day", labels={"day_of_week": "", "share": "Share"})
    show(style(fig))

st.markdown("##### Friday vs Monday")
fm = df[df["day_of_week"].astype(str).isin(["Monday", "Friday"])].groupby(["hour", "day_of_week"], observed=True)[
    "relative_density"].mean().reset_index()
if fm["day_of_week"].nunique() == 2:
    fig = px.line(fm, x="hour", y="relative_density", color="day_of_week", markers=True,
                  color_discrete_map={"Monday": TEAL, "Friday": "#D1495B"}, labels={"relative_density": "Relative density"})
    show(style(fig, height=300))
    st.caption("Monday 31 Aug was also the last day of the month (a common payday) — one more reason to read single days carefully.")
