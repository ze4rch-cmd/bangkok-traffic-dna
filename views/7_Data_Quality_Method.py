"""Methodology, data quality, YOLO validation and AI-use disclosure."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.charts import AMBER, GREY, RED, TEAL, show, style
from utils.data_loader import OUTPUTS, ROOT, load_dataset, load_findings

df = load_dataset()
F = load_findings()
st.title("7 · Methodology & data quality")

st.markdown("##### System architecture")
st.graphviz_chart("""
digraph G {
  rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#D5DDE3"];
  edge [color="#8A99A6"];
  subgraph cluster_src { label="Data sources"; fontname="Helvetica"; color="#D5DDE3";
    zip [label="CCTV images (zip)\\n61,319 · 100 cameras", fillcolor="#E6F2F3"];
    meta [label="cctv_info.csv\\ncamera coordinates", fillcolor="#E6F2F3"];
    om [label="Open-Meteo API\\nhourly weather", fillcolor="#FDF0DC"];
    hol [label="officeholidays.com\\nscraped (BeautifulSoup)", fillcolor="#FDF0DC"];
    osm [label="OpenStreetMap\\nOverpass API", fillcolor="#FDF0DC"]; }
  subgraph cluster_de { label="Data engineering"; fontname="Helvetica"; color="#D5DDE3";
    ext [label="extract_images\\nrename, manifest", fillcolor="white"];
    ins [label="inspect_dataset\\nquality: blank, frozen,\\nbrightness, blur", fillcolor="white"];
    yolo [label="detect_vehicles\\nYOLO11s · resumable", fillcolor="white"];
    build [label="build_dataset\\nclean · merge · features\\ntraffic index", fillcolor="white"]; }
  subgraph cluster_ds { label="Data science"; fontname="Helvetica"; color="#D5DDE3";
    ana [label="analysis.py\\nmatched comparisons,\\ntests, k-means", fillcolor="white"]; }
  dash [label="Streamlit dashboard\\n8 pages · filters", fillcolor="#0E7C86", fontcolor="white"];
  ins2 [label="Insights &\\nrecommendations", fillcolor="#14212B", fontcolor="white"];
  zip -> ext -> ins -> yolo -> build; meta -> build; om -> build; hol -> build; osm -> build;
  build -> ana -> dash -> ins2;
}
""")

st.markdown("##### External data sources")
st.dataframe(pd.DataFrame([
    ["Open-Meteo Historical Weather API", "REST API (JSON)", "Hourly temperature, humidity, precipitation, cloud, wind, weather code for all 100 camera coordinates, 25–31 Aug 2026", "src/collect_weather.py"],
    ["officeholidays.com — Thailand 2026", "Web scraping (Requests + BeautifulSoup)", "29 holidays with type: national / government / regional / observance", "src/scrape_holidays.py"],
    ["OpenStreetMap via Overpass API", "Query API (CSV)", "3,574 schools, universities, malls, offices, hospitals, stations, markets, nightlife inside the camera area", "src/collect_osm.py"],
], columns=["Source", "Method", "What we collected", "Code"]), hide_index=True, width="stretch")
st.caption("The Bank of Thailand holiday calendar was tried first; its data endpoint returned a maintenance page on 4 Dec 2026.")

st.markdown("##### Image quality")
flags = df["image_quality_flag"].value_counts().reset_index()
flags.columns = ["flag", "images"]
c1, c2 = st.columns([1, 1.4])
with c1:
    fig = px.bar(flags, x="flag", y="images", color="flag", text="images",
                 color_discrete_map={"ok": TEAL, "frozen": AMBER, "blank": RED, "no_signal": GREY},
                 title="Images by quality flag")
    show(style(fig, legend=False))
    st.markdown("""
- **blank** — pure white frame (brightness 255, no texture)
- **frozen** — almost identical to the camera's previous image (mean pixel difference < 0.5/255)
- **no_signal** — 246×205 colour-bar test pattern
- Unusable images keep **NA** vehicle counts — never 0 — so they can't pose as empty roads.
""")
with c2:
    bad = df[df["image_quality_flag"] != "ok"].copy()
    bad["slot"] = bad["timestamp"].dt.floor("15min").dt.strftime("%H:%M")
    t = bad.groupby(["slot", "image_quality_flag"]).size().reset_index(name="images")
    fig = px.bar(t, x="slot", y="images", color="image_quality_flag", title="When problems happen (15-minute slots, all days)",
                 color_discrete_map={"frozen": AMBER, "blank": RED, "no_signal": GREY}, labels={"slot": ""})
    show(style(fig))
    st.caption("Blank frames cluster in 07:15–08:45 across all cameras on several days — a system-wide outage in the morning rush.")

c1, c2 = st.columns(2)
with c1:
    per_day = df.groupby(["date", "is_usable"]).size().unstack(fill_value=0).rename(columns={True: "usable", False: "unusable"})
    fig = px.bar(per_day.reset_index().melt("date", var_name="status", value_name="images"), x="date", y="images",
                 color="status", color_discrete_map={"usable": TEAL, "unusable": RED}, title="Images per day")
    show(style(fig))
with c2:
    ok = df[df["is_usable"]]
    fig = px.box(ok.sample(min(6000, len(ok)), random_state=0), x="light_condition", y="mean_confidence",
                 category_orders={"light_condition": ["day", "twilight", "night"]}, color_discrete_sequence=[TEAL],
                 title="YOLO confidence by light condition", labels={"mean_confidence": "Mean box confidence", "light_condition": ""})
    show(style(fig, legend=False))

st.markdown("##### YOLO counting accuracy")
val_path = OUTPUTS / "validation" / "yolo_validation.csv"
if val_path.exists():
    val = pd.read_csv(val_path)
    summary_path = OUTPUTS / "validation" / "yolo_validation_summary.csv"
    if summary_path.exists():
        st.dataframe(pd.read_csv(summary_path), hide_index=True, width="stretch")
    fig = px.scatter(val, x="reference_total", y="yolo_total", color="light_condition", hover_data=["image_id"],
                     title="YOLO count vs reference count (per image)", labels={"reference_total": "Reference count",
                                                                                "yolo_total": "YOLO count"})
    mx = max(val["reference_total"].max(), val["yolo_total"].max()) + 1
    fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(color=GREY, dash="dot"))
    show(style(fig, height=380))
    st.caption((ROOT / "outputs" / "validation" / "yolo_validation_note.md").read_text(encoding="utf-8")
               if (ROOT / "outputs" / "validation" / "yolo_validation_note.md").exists() else "")
else:
    st.info("Validation file not found: run the validation step (see README).")

sens_path = OUTPUTS / "validation" / "threshold_sensitivity.csv"
rob_path = ROOT / "data" / "processed" / "analysis" / "robustness_thresholds.csv"
c1, c2 = st.columns(2)
if sens_path.exists():
    with c1:
        st.markdown("**Choosing the confidence threshold** (40 validation images)")
        st.dataframe(pd.read_csv(sens_path), hide_index=True, width="stretch")
        st.caption("0.25 is YOLO's usual default; here it misses ~70% of vehicles. 0.07 balances misses and false boxes.")
if rob_path.exists():
    with c2:
        st.markdown("**Do the conclusions depend on the threshold?**")
        rob = pd.read_csv(rob_path)
        st.dataframe(rob, hide_index=True, width="stretch")
        st.caption("Headline results recomputed from counts at every saved threshold. Stable rows = robust findings.")

st.markdown("##### Traffic index — how cameras are made comparable")
st.markdown("""
Each camera sees a different amount of road, so raw counts can't be compared across cameras.
For every camera we take its **median daytime vehicle count** as "normal". An image's **relative density** is its
count divided by that median (1.0 = normal, 2.0 = twice as many vehicles as usual). The **traffic index** is the
image's percentile within its own camera (0–100). Cameras whose median is 0 get no relative density.
These measure *visible accumulation*, not speed or congestion.
""")

st.markdown("##### Generative AI disclosure")
st.markdown("""
We used **Claude (Anthropic)** as a coding and analysis assistant:
- **Where:** writing and debugging the pipeline code (extraction, inspection, YOLO batch runner, scrapers/API
  collectors, cleaning/merge, analysis, this dashboard), designing the statistical comparisons, and drafting
  documentation and presentation text.
- **Why:** to build a complete, tested end-to-end pipeline within the project deadline and to check methods
  (e.g. matched rain comparisons, multiple-testing caveats).
- **Not AI-generated:** the CCTV data, weather, holiday and OSM data are real downloads; every number in the
  dashboard is computed from them by the code in `src/`. The YOLO reference counts were made by visual inspection
  with AI assistance (see the validation note above), not by a human annotator.
- The group reviewed the code and results and is responsible for the conclusions.
""")
