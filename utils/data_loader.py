"""Cached loaders for the dashboard. The dashboard only reads processed files — it never runs YOLO."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
ANALYSIS = PROCESSED / "analysis"
EXTERNAL = ROOT / "data" / "external"
OUTPUTS = ROOT / "outputs"

CATEGORIES = ["school", "university", "mall", "office", "hospital", "station", "market", "nightlife"]
VEHICLES = ["car", "motorcycle", "bus", "truck"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

DASHBOARD_COLUMNS = [
    "image_id", "image_path", "camera_id", "camera_name", "camera_name_th", "latitude", "longitude",
    "timestamp", "date", "hour", "minute_of_day", "day_of_week", "is_weekend", "time_period", "light_condition",
    "image_quality_flag", "is_usable", "detection_status", "car_count", "motorcycle_count", "bus_count",
    "truck_count", "total_vehicles", "mean_confidence", "motorcycle_ratio", "heavy_vehicle_ratio",
    "traffic_index", "relative_density", "traffic_level", "image_brightness", "image_blurriness",
    "temperature", "relative_humidity", "rainfall", "rainfall_prev_hour", "weather_condition", "is_raining",
    "weather_cell", "is_holiday", "holiday_name", "days_since_public_holiday", "days_to_public_holiday",
    "dominant_area_type", "area_tags", *[f"near_{c}" for c in CATEGORIES],
    *[f"nearby_{c}_count" for c in CATEGORIES],
]


def require(path: Path) -> Path:
    if not path.exists():
        st.error(f"Missing file: `{path.relative_to(ROOT)}`. Run the pipeline first (see README).")
        st.stop()
    return path


@st.cache_data(show_spinner="Loading traffic dataset…")
def load_dataset() -> pd.DataFrame:
    df = pd.read_parquet(require(PROCESSED / "traffic_dataset.parquet"))
    df = df[[c for c in DASHBOARD_COLUMNS if c in df.columns]].copy()
    for col in ["car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicles"]:
        df[col] = df[col].astype("float")
    df["is_raining"] = df["is_raining"].astype("float")      # 1 rain, 0 dry, NaN drizzle
    df["day_of_week"] = pd.Categorical(df["day_of_week"].astype(str), categories=DAY_ORDER, ordered=True)
    return df


@st.cache_data
def load_cameras() -> pd.DataFrame:
    cams = pd.read_csv(require(PROCESSED / "cameras.csv"), dtype={"camera_id": str})
    clusters = ANALYSIS / "camera_clusters.csv"
    if clusters.exists():
        cams = cams.merge(pd.read_csv(clusters, dtype={"camera_id": str})[["camera_id", "cluster_name"]],
                          on="camera_id", how="left")
    return cams


@st.cache_data
def load_pois() -> pd.DataFrame:
    return pd.read_csv(require(EXTERNAL / "osm" / "pois.csv"))


@st.cache_data
def load_table(name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(require(ANALYSIS / name), **kwargs)


@st.cache_data
def load_findings() -> dict:
    return json.loads(require(ANALYSIS / "findings.json").read_text(encoding="utf-8"))


def read_text(rel: str) -> str:
    path = ROOT / rel
    return path.read_text(encoding="utf-8") if path.exists() else ""
