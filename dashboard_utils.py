# Dashboard helpers: data loading, chart style, sidebar filters.
# The dashboard only reads the processed files - it never runs YOLO.
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
ANALYSIS = PROCESSED / "analysis"
IMPORT_DIR = ROOT / "data_import"
VALIDATION = ROOT / "outputs" / "validation"

CATEGORIES = ["school", "university", "mall", "office", "hospital", "station", "market", "nightlife"]
VEHICLES = ["car", "motorcycle", "bus", "truck"]
COUNT_COLS = [f"{v}_count" for v in VEHICLES]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEATHER_ORDER = ["dry", "drizzle", "light_rain", "moderate_rain", "heavy_rain"]

# colours
TEAL, NAVY, AMBER, RED, GREY = "#0E7C86", "#14212B", "#F2A541", "#D1495B", "#8A99A6"
VEHICLE_COLORS = {"car": "#2563EB", "motorcycle": "#F2A541", "bus": "#10A37F", "truck": "#7C5CC4"}
WEATHER_COLORS = {"dry": "#E8B04B", "drizzle": "#9CC7D9", "light_rain": "#4F9FC4", "moderate_rain": "#2B6E9E",
                  "heavy_rain": "#173F66", "unknown": GREY}
WEEK_COLORS = {"Weekday": TEAL, "Weekend": AMBER}
CATEGORY_COLORS = {"school": "#E07A5F", "university": "#9C6ADE", "mall": "#E5A00D", "office": "#3D5A80",
                   "hospital": "#D1495B", "station": "#0E7C86", "market": "#81B29A", "nightlife": "#B5179E",
                   "all cameras": "#14212B"}
SEQ_SCALE = ["#F1F7F8", "#BFE0E3", "#6FB8C0", "#0E7C86", "#0B4F57"]
DIV_SCALE = ["#2B6E9E", "#9CC7D9", "#F5F5F5", "#F2C18B", "#D1495B"]

# columns the dashboard needs (keeps memory low on Streamlit Cloud)
COLUMNS = [
    "image_id", "image_path", "camera_id", "camera_name", "camera_name_th", "latitude", "longitude",
    "timestamp", "date", "hour", "minute_of_day", "day_of_week", "is_weekend", "time_period", "light_condition",
    "image_quality_flag", "is_usable", "detection_status", *COUNT_COLS, "total_vehicles", "mean_confidence",
    "motorcycle_ratio", "heavy_vehicle_ratio", "traffic_index", "relative_density", "traffic_level",
    "image_brightness", "image_blurriness", "temperature", "relative_humidity", "rainfall", "rainfall_prev_hour",
    "weather_condition", "is_raining", "weather_cell", "is_holiday", "holiday_name", "days_since_public_holiday",
    "days_to_public_holiday", "dominant_area_type", "area_tags", *[f"near_{c}" for c in CATEGORIES],
    *[f"nearby_{c}_count" for c in CATEGORIES],
]


# ---------------------------------------------------------------- loading
def require(path):
    if not path.exists():
        st.error(f"Missing file: `{path.relative_to(ROOT)}`. Run the pipeline first (see README).")
        st.stop()
    return path


@st.cache_data(show_spinner="Loading traffic dataset...")
def load_dataset():
    df = pd.read_parquet(require(PROCESSED / "traffic_dataset.parquet"))
    df = df[[c for c in COLUMNS if c in df.columns]].copy()
    for col in COUNT_COLS + ["total_vehicles"]:
        df[col] = df[col].astype("float")
    df["is_raining"] = df["is_raining"].astype("float")      # 1 rain, 0 dry, NaN drizzle
    df["day_of_week"] = pd.Categorical(df["day_of_week"].astype(str), categories=DAY_ORDER, ordered=True)
    return df


@st.cache_data
def load_cameras():
    cams = pd.read_csv(require(PROCESSED / "cameras.csv"), dtype={"camera_id": str})
    clusters = pd.read_csv(require(ANALYSIS / "camera_clusters.csv"), dtype={"camera_id": str})
    return cams.merge(clusters[["camera_id", "cluster_name"]], on="camera_id", how="left")


@st.cache_data
def load_pois():
    return pd.read_csv(require(IMPORT_DIR / "osm_pois.csv"))


@st.cache_data
def load_table(name):
    return pd.read_csv(require(ANALYSIS / name))


@st.cache_data
def load_findings():
    return json.loads(require(ANALYSIS / "findings.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- charts
def style(fig, height=380, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=44, b=10), font=dict(family="Inter, sans-serif", size=13, color=NAVY),
        plot_bgcolor="white", paper_bgcolor="white", showlegend=legend, title_font=dict(size=15),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title_text=""),
        hoverlabel=dict(bgcolor="white", font_size=12))
    fig.update_xaxes(showgrid=False, linecolor="#D5DDE3", ticks="outside", tickcolor="#D5DDE3")
    fig.update_yaxes(gridcolor="#EDF1F4", zeroline=False)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def map_layout(fig, height, zoom=11.2):
    fig.update_layout(map=dict(style="carto-positron", zoom=zoom, center=dict(lat=13.765, lon=100.53)),
                      height=height, margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(orientation="h", y=1.0, x=0, bgcolor="rgba(255,255,255,.85)"))
    return fig


def camera_map(cams, color, size, hover, height=520):
    # coloured + sized camera dots (go.Scattermap renders more reliably than px.scatter_map)
    text = cams["location_en"].fillna("").astype(str) + "<br>" + cams[hover].astype(str).apply(
        lambda r: "<br>".join(f"{k}: {v}" for k, v in r.items()), axis=1)
    sv = cams[size].astype(float)
    marker = dict(color=cams[color].astype(float), colorscale=SEQ_SCALE, showscale=True,
                  size=7 + 14 * (sv - sv.min()) / max(sv.max() - sv.min(), 1e-9),
                  colorbar=dict(thickness=10, len=0.6, title=dict(text=color.replace("_", " "))))
    fig = go.Figure(go.Scattermap(lat=cams["latitude"], lon=cams["longitude"], mode="markers", marker=marker,
                                  text=text, hovertemplate="%{text}<extra></extra>", showlegend=False))
    return map_layout(fig, height)


def shares(df, by):
    # share of each vehicle type per group, in long format for stacked bars
    comp = df.groupby(by, observed=True)[COUNT_COLS].sum()
    comp = comp.div(comp.sum(axis=1), axis=0).reset_index().melt(by, var_name="vehicle", value_name="share")
    comp["vehicle"] = comp["vehicle"].str.replace("_count", "")
    return comp


def day_hour_heat(df, value):
    heat = df.pivot_table(index="day_of_week", columns="hour", values=value, aggfunc="mean", observed=True)
    return heat.reindex([d for d in DAY_ORDER if d in heat.index])


def week_label(is_weekend):
    return is_weekend.map({True: "Weekend", False: "Weekday"})


# ---------------------------------------------------------------- filters (shared by every page)
def sidebar_filters(df):
    st.sidebar.markdown("### Filters")
    st.sidebar.caption("Apply to every page. Only usable images are analysed.")
    dates = sorted(df["date"].unique())
    date_range = st.sidebar.select_slider("Dates", options=dates, value=(dates[0], dates[-1]), key="f_dates")
    hours = st.sidebar.slider("Hours", 6, 21, (6, 21), key="f_hours")
    days = st.sidebar.multiselect("Days of week", DAY_ORDER, default=DAY_ORDER, key="f_days")
    weather = st.sidebar.multiselect("Weather", WEATHER_ORDER, default=WEATHER_ORDER, key="f_weather",
                                     format_func=lambda s: s.replace("_", " "))
    area = st.sidebar.multiselect("Near (within 500 m)", CATEGORIES, default=[], key="f_area",
                                  help="Keep cameras that have at least one of these within 500 m.")
    names = df.drop_duplicates("camera_id").sort_values("camera_name")
    labels = {r.camera_id: f"{r.camera_id} · {r.camera_name}"[:60] for r in names.itertuples()}
    cams = st.sidebar.multiselect("Cameras", list(labels), default=[], key="f_cams",
                                  format_func=lambda c: labels[c], help="Empty = all cameras")
    vehicle = st.sidebar.selectbox("Vehicle type", ["all"] + VEHICLES, key="f_vehicle")
    st.sidebar.caption("Holiday filter: no public holiday falls inside the 25–31 Aug 2026 window, so it is omitted.")

    mask = (df["is_usable"] & df["date"].between(*date_range) & df["hour"].between(*hours)
            & df["day_of_week"].astype(str).isin(days) & df["weather_condition"].isin(weather))
    if area:
        mask &= df[[f"near_{a}" for a in area]].any(axis=1)
    if cams:
        mask &= df["camera_id"].isin(cams)
    out = df[mask].copy()
    if vehicle != "all":
        out["total_vehicles"] = out[f"{vehicle}_count"]
    st.sidebar.markdown(f"**{len(out):,}** images · **{out['camera_id'].nunique()}** cameras selected")
    return out


def filtered_data():
    df = sidebar_filters(load_dataset())
    if len(df) < 30:
        st.warning(f"Only {len(df)} images match the filters — widen them to see reliable patterns.")
        st.stop()
    return df
