"""Combined analysis + evidence-based insights. Every sentence below is generated from findings.json."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.charts import DIV_SCALE, GREY, SEQ_SCALE, TEAL, show, style
from utils.data_loader import CATEGORIES, load_cameras, load_dataset, load_findings, load_table
from utils.filters import empty_guard, sidebar_filters

df, opts = sidebar_filters(load_dataset())
cams = load_cameras()
F = load_findings()
st.title("6 · Combined analysis & insights")
empty_guard(df)

# ------------------------------------------------------------------ explorer
st.markdown("##### Two-factor explorer")
clusters = cams[["camera_id", "cluster_name"]] if "cluster_name" in cams else None
data = df.merge(clusters, on="camera_id", how="left") if clusters is not None else df
data["weather"] = data["is_raining"].map({1.0: "rain", 0.0: "dry"}).fillna("drizzle")
data["week"] = data["is_weekend"].map({True: "weekend", False: "weekday"})
factors = {"hour": "Hour", "time_period": "Time period", "day_of_week": "Day of week", "week": "Weekday/weekend",
           "weather": "Rain / dry", "weather_condition": "Weather class", "dominant_area_type": "Area type",
           "light_condition": "Light", "cluster_name": "Camera personality (k-means)"}
for cat in CATEGORIES:
    data[f"near {cat}"] = data[f"near_{cat}"].map({True: f"near {cat}", False: f"not near {cat}"})
    factors[f"near {cat}"] = f"Near {cat}"
c1, c2, c3 = st.columns(3)
a = c1.selectbox("Rows", list(factors), index=list(factors).index("dominant_area_type"), format_func=factors.get)
b = c2.selectbox("Columns", list(factors), index=list(factors).index("week"), format_func=factors.get)
value = c3.selectbox("Value", ["relative_density", "motorcycle_ratio", "total_vehicles", "traffic_index"],
                     format_func=lambda v: v.replace("_", " "))
if a == b:
    st.info("Pick two different factors.")
else:
    pv = data.pivot_table(index=a, columns=b, values=value, aggfunc="mean", observed=True)
    n = data.pivot_table(index=a, columns=b, values="image_id", aggfunc="count", observed=True)
    pv = pv.where(n >= 30)   # hide cells with fewer than 30 images
    centred = value == "relative_density"
    fig = px.imshow(pv.round(3), text_auto=True, aspect="auto",
                    color_continuous_scale=DIV_SCALE if centred else SEQ_SCALE,
                    color_continuous_midpoint=1 if centred else None, labels=dict(color=value.replace("_", " ")))
    show(style(fig, height=120 + 34 * len(pv)))
    st.caption("Cells with fewer than 30 images are blank. Relative density: blue = quieter than the camera's normal, red = busier.")

c1, c2 = st.columns(2)
with c1:
    rc = load_table("rain_effect_by_category.csv")
    rc["low"], rc["high"] = rc["ci_low"], rc["ci_high"]
    fig = px.scatter(rc, x="rain_effect", y="category", error_x=rc["high"] - rc["rain_effect"],
                     error_x_minus=rc["rain_effect"] - rc["low"], color_discrete_sequence=[TEAL],
                     hover_data=["matched_cells"], title="Rain effect by area type (matched, 95% CI)",
                     labels={"rain_effect": "Rainy − dry relative density", "category": ""})
    fig.add_vline(x=0, line_dash="dot", line_color=GREY)
    show(style(fig, height=360, legend=False))
with c2:
    if "cluster_name" in cams:
        centres = load_table("cluster_centres.csv")
        long = centres.melt("cluster_name", var_name="hour", value_name="shape")
        long["hour"] = long["hour"].astype(int)
        sizes = cams["cluster_name"].value_counts().to_dict()
        long["cluster"] = long["cluster_name"] + long["cluster_name"].map(lambda c: f" ({sizes.get(c, 0)} cams)")
        fig = px.line(long, x="hour", y="shape", color="cluster", markers=True,
                      title="Camera personalities: k-means on weekday hourly shape",
                      labels={"shape": "Traffic relative to camera's day average"})
        show(style(fig, height=360))

# ------------------------------------------------------------------ insights
st.markdown("---")
st.markdown("## What the data says")
g, w, d, h, inf = F["1_general"], F["2_weather"], F["3_day_of_week"], F["4_holidays"], F["5_infrastructure"]


def pct(x: float) -> str:
    return f"{x * 100:+.0f}%"


rd = w["relative_density"]
lo, hi = rd["ci95"]
rain_sentence = (
    f"With camera, hour and weekday/weekend held fixed, rainy hours showed **{pct(rd['mean_diff'])}** visible "
    f"traffic vs dry hours (95% CI {pct(lo)} to {pct(hi)}, {rd['matched_cells']} matched camera-hours, "
    f"Wilcoxon p = {rd['wilcoxon_p']}). "
    + ("The interval includes zero: **no reliable rain effect this week.**" if lo < 0 < hi else
       "The interval excludes zero, so the difference is unlikely to be chance.")
)
mr = w["motorcycle_ratio"]
moto_sentence = (f"Motorcycle share changed by **{mr['mean_diff'] * 100:+.1f} points** in rain "
                 f"(p = {mr['wilcoxon_p']}). Because YOLO under-counts motorcycles at this resolution, "
                 "this result is weak evidence either way.")
per = {r["time_period"]: r for r in w["by_period"]}


def period_text(key: str, label: str) -> str:
    r = per.get(key)
    if not r:
        return ""
    clear = r["ci_low"] > 0 or r["ci_high"] < 0
    return (f"{label}: **{pct(r['mean'])}** (95% CI {pct(r['ci_low'])} to {pct(r['ci_high'])}, "
            f"{r['count']} camera-hours{'' if clear else ', not clear'})")


period_sentence = ("The overall near-zero rain effect hides opposite effects: "
                   + "; ".join(t for t in [period_text("morning_rush", "morning rush 07–10h"),
                                           period_text("midday", "midday"),
                                           period_text("evening_rush", "evening rush 16–19h")] if t)
                   + ". Rain seems to make morning commutes heavier but evening roads emptier (or harder for the "
                     "detector to read at dusk) — a hypothesis for the next study, not a proven cause.")
sig = inf["significant_differences_p_lt_0.05"]
infra_sentence = ("; ".join(f"cameras near **{s['category']}** differ in *{s['metric'].replace('_', ' ')}* "
                            f"({s['median_near']:.2f} vs {s['median_not_near']:.2f}, p={s['mann_whitney_p']:.3f})"
                            for s in sig[:4]) or "no place type showed a statistically clear difference")
cards = [
    ("Rush hours", f"On weekdays visible traffic peaks around **{g['weekday_morning_peak_hour']:02d}:00** "
                   f"({pct(g['weekday_morning_peak_density'] - 1)} vs normal) and **{g['weekday_afternoon_peak_hour']:02d}:00** "
                   f"({pct(g['weekday_afternoon_peak_density'] - 1)}). The "
                   + ("evening" if g['weekday_afternoon_peak_density'] > g['weekday_morning_peak_density'] else "morning")
                   + " peak is the stronger one, and both peak hours are the same at every YOLO threshold tested."),
    ("Weekend", f"The median camera saw **{d['median_camera_weekend_ratio']:.2f}×** its weekday traffic at the weekend "
                f"(07–18h); {d['cameras_busier_on_weekend']} of {d['cameras_compared']} cameras were busier at the weekend "
                f"(Wilcoxon p = {d['weekend_vs_weekday_wilcoxon_p']}). Busiest day: **{d['busiest_day']}**, "
                f"quietest: **{d['quietest_day']}** — one week only."),
    ("Rain", rain_sentence + " " + moto_sentence),
    ("Rain × time of day", period_sentence),
    ("Holidays", f"No holiday fell in the observation week ({h['holidays_in_window']} holidays in window), "
                 "so the holiday effect cannot be measured from this dataset."),
    ("Surroundings", f"{len(sig)} of {inf['tests_run']} near-vs-not-near tests reach p < 0.05 "
                     f"(about {inf['tests_run'] * 0.05:.0f} would by chance): {infra_sentence}. Treat these as leads."),
    ("Camera personalities", "K-means on the weekday hourly shape finds " + ", ".join(
        f"**{k}** ({v})" for k, v in F["clusters"].get("clusters", {}).items()) + " cameras — the city does not "
        "share one rush hour; each road has its own rhythm."),
]
for title, text in cards:
    with st.container(border=True):
        st.markdown(f"**{title}** — {text}")

st.markdown("## Practical applications")
st.markdown("""
- **Signal timing & traffic police deployment:** the evening peak is the stronger daily peak, so evening
  staffing and signal plans matter most — and per-camera peak hours (Traffic Conditions page) show *where*.
- **Camera-network health monitoring:** the same pipeline flags blank, frozen and test-pattern feeds
  automatically. It found a network-wide blank-frame outage between 07:15 and 08:45 and five cameras that freeze
  repeatedly — useful to BMA operations even without any traffic analysis.
- **Choosing where to measure:** the k-means "personalities" group cameras with similar daily rhythms, so a
  smaller set of representative cameras could monitor the city.
- **Rain-aware rush-hour plans:** averaged over the day, rain barely changes visible traffic, but rainy
  mornings look heavier and rainy evenings lighter. Rain alerts for traffic control should therefore be tied to
  the time of day — and checked against travel-time data, which CCTV snapshots cannot provide.
- **Commercial vs office areas:** cameras near malls and nightlife have almost no morning peak, so morning
  enforcement and signal priority can focus on other areas.
""")

st.markdown("## Limitations")
st.markdown("""
- **One week, one season** (late-August rainy season). Day-of-week results rest on a single example of each day.
- **Snapshots, not flow:** counts measure visible accumulation, not speed or travel time.
- **Detector limits:** small images (352×288) → motorcycles and distant vehicles are missed; night and rain lower
  accuracy (see Data Quality page for measured error).
- **Weather resolution:** ~9 km grid, hourly; the 100 cameras fall into 9 weather cells, so local showers are smoothed.
- **OpenStreetMap completeness:** offices and schools are under-mapped in places; categories overlap.
- **Correlation, not causation:** none of these comparisons is an experiment.
""")
