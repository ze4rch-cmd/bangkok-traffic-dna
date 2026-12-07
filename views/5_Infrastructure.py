"""Analysis 5 — what surrounds each camera (OpenStreetMap)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.charts import CATEGORY_COLORS, GREY, NAVY, show, style
from utils.data_loader import CATEGORIES, load_cameras, load_dataset, load_pois, load_table
from utils.filters import empty_guard, sidebar_filters

df, opts = sidebar_filters(load_dataset())
cams = load_cameras()
pois = load_pois()
st.title("5 · Surrounding infrastructure")
st.caption("Points of interest from OpenStreetMap within 500 m of each camera. A camera can be near several "
           "kinds of place at once. OSM coverage is good in central Bangkok but not complete — especially offices.")
empty_guard(df)

st.markdown("##### Cameras and nearby places")
show_cats = st.multiselect("Show places", CATEGORIES, default=["school", "mall", "station", "hospital"])
fig = go.Figure()
for cat in show_cats:
    p = pois[pois["category"] == cat]
    fig.add_trace(go.Scattermap(lat=p["latitude"], lon=p["longitude"], mode="markers", name=cat,
                                marker=dict(size=7, color=CATEGORY_COLORS[cat], opacity=0.75),
                                text=p["display_name"], hovertemplate="%{text}<extra>" + cat + "</extra>"))
cm = cams[cams["camera_id"].isin(df["camera_id"].unique())]
fig.add_trace(go.Scattermap(lat=cm["latitude"], lon=cm["longitude"], mode="markers", name="CCTV camera",
                            marker=dict(size=13, color=NAVY, symbol="circle"),
                            text=cm["camera_id"] + " · " + cm["location_en"].fillna("") + "<br>type: " + cm["dominant_area_type"].fillna(""),
                            hovertemplate="%{text}<extra></extra>"))
fig.update_layout(map=dict(style="carto-positron", zoom=11.3, center=dict(lat=13.765, lon=100.53)), height=560,
                  margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1, x=0, bgcolor="rgba(255,255,255,.85)"))
show(fig)

c1, c2 = st.columns(2)
with c1:
    counts = pd.DataFrame({"category": CATEGORIES,
                           "cameras near": [int(cams[f"near_{c}"].sum()) for c in CATEGORIES],
                           "places in OSM": [int((pois["category"] == c).sum()) for c in CATEGORIES]})
    fig = px.bar(counts, x="category", y="cameras near", color="category", color_discrete_map=CATEGORY_COLORS,
                 text="cameras near", title="How many of the 100 cameras have each place type within 500 m")
    show(style(fig, legend=False))
with c2:
    dom = cams["dominant_area_type"].value_counts().reset_index()
    dom.columns = ["dominant_area_type", "cameras"]
    fig = px.bar(dom, x="dominant_area_type", y="cameras", color="dominant_area_type",
                 color_discrete_map={**CATEGORY_COLORS, "mixed": GREY}, title="Dominant area type per camera",
                 labels={"dominant_area_type": ""})
    show(style(fig, legend=False))
    st.caption("Dominant type = the place category with the most POIs relative to an average camera (≥1.5×); otherwise 'mixed'.")

st.markdown("##### Hourly traffic shape near each kind of place")
pick = st.multiselect("Compare", CATEGORIES, default=["school", "mall", "office", "nightlife"], key="prof")
week = st.radio("Days", ["Weekday", "Weekend"], horizontal=True)
rows = []
sub_all = df[df["is_weekend"] == (week == "Weekend")]
for cat in pick:
    g = sub_all[sub_all[f"near_{cat}"]].groupby("hour")["relative_density"].mean().reset_index()
    g["group"] = cat
    rows.append(g)
g = sub_all.groupby("hour")["relative_density"].mean().reset_index()
g["group"] = "all cameras"
rows.append(g)
prof = pd.concat(rows)
fig = px.line(prof, x="hour", y="relative_density", color="group", color_discrete_map=CATEGORY_COLORS, markers=True,
              labels={"relative_density": "Relative density"})
fig.add_hline(y=1, line_dash="dot", line_color=GREY)
show(style(fig, height=380))

st.markdown("##### Near vs not near: camera-level comparison (full week)")
comp = load_table("infrastructure_comparison.csv")
metric_names = {"weekend_ratio": "Weekend ÷ weekday traffic", "morning_peak_ratio": "Morning peak ÷ midday",
                "evening_peak_ratio": "Evening peak ÷ midday", "late_evening_ratio": "19–21h ÷ midday",
                "motorcycle_share": "Motorcycle share", "heavy_share": "Bus + truck share"}
metric = st.selectbox("Measure", list(metric_names), format_func=metric_names.get)
part = comp[comp["metric"] == metric].copy()
part["significant"] = part["mann_whitney_p"] < 0.05
long = part.melt(id_vars=["category", "mann_whitney_p", "cameras_near"], value_vars=["median_near", "median_not_near"],
                 var_name="group", value_name="median")
long["group"] = long["group"].map({"median_near": "near", "median_not_near": "not near"})
fig = px.bar(long, x="category", y="median", color="group", barmode="group",
             color_discrete_map={"near": "#0E7C86", "not near": "#C9D3DA"}, hover_data=["mann_whitney_p", "cameras_near"],
             labels={"median": metric_names[metric] + " (median camera)", "category": ""})
show(style(fig, height=360))
sig = part[part["significant"]]
if len(sig):
    st.success("Differences with p < 0.05 (Mann-Whitney U): " + "; ".join(
        f"**{r.category}** near {r.median_near:.2f} vs not near {r.median_not_near:.2f} (p={r.mann_whitney_p:.3f}, "
        f"{r.cameras_near} cameras)" for r in sig.itertuples()))
else:
    st.info("No category shows a statistically clear difference on this measure (all p ≥ 0.05).")
st.caption(f"{int(comp['mann_whitney_p'].notna().sum())} tests are run across categories and measures, so about "
           "1 in 20 could reach p<0.05 by chance. Treat single significant results as leads, not proof. "
           "Categories overlap (a camera near a mall is often also near offices and a station).")
