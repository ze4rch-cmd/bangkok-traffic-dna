"""Global sidebar filters, shared by every page through st.session_state."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.data_loader import CATEGORIES, DAY_ORDER, VEHICLES

WEATHER_ORDER = ["dry", "drizzle", "light_rain", "moderate_rain", "heavy_rain"]


def sidebar_filters(df: pd.DataFrame, show_vehicle: bool = True) -> tuple[pd.DataFrame, dict]:
    """Draw the filters and return (filtered usable images, chosen options)."""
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
    vehicle = st.sidebar.selectbox("Vehicle type", ["all"] + VEHICLES, key="f_vehicle") if show_vehicle else "all"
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
    return out, {"dates": date_range, "hours": hours, "days": days, "weather": weather, "area": area,
                 "cameras": cams, "vehicle": vehicle}


def empty_guard(df: pd.DataFrame, minimum: int = 30) -> None:
    if len(df) < minimum:
        st.warning(f"Only {len(df)} images match the filters — widen them to see reliable patterns.")
        st.stop()
