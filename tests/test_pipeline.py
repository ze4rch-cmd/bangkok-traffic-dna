"""Unit tests for the parts of the pipeline where a silent mistake would corrupt results.
Run:  python -m pytest tests/test_pipeline.py -q      (no data needed)"""
from datetime import datetime

import numpy as np
import pandas as pd

from src.build_dataset import add_traffic_index, add_weather, quality_flags
from src.collect_osm import classify, haversine_m
from src.common import parse_timestamp_from_path
from src.extract_images import NAME_RE
from pathlib import Path


def test_zip_name_pattern():
    m = NAME_RE.match("1028_แยกสะพานแดง_แยกสะพานแดง_20260825_061012.jpg")
    assert m and m["cam"] == "1028" and m["date"] == "20260825" and m["time"] == "061012"
    # labels may contain underscores and dashes
    m = NAME_RE.match("939_TF-KP-04-แยกมหาดไทย_แยกมหาดไทย_20260831_205506.jpg")
    assert m and m["cam"] == "939"


def test_timestamp_from_standard_path():
    ts, source = parse_timestamp_from_path(Path("1028/1028_20260825_061012.jpg"))
    assert ts == datetime(2026, 8, 25, 6, 10, 12) and source.startswith("filename")


def test_quality_flags_never_hide_problems():
    df = pd.DataFrame({
        "is_frozen": [False, True, False, False, False],
        "image_width": [352, 352, 246, 400, 352], "image_height": [288, 288, 205, 266, 288],
        "image_brightness": [110, 110, 120, 255, np.nan], "image_blurriness": [1500, 1500, 2000, 0, np.nan],
        "is_readable": [True, True, True, True, False]})
    assert quality_flags(df).tolist() == ["ok", "frozen", "no_signal", "blank", "unreadable"]


def test_traffic_index_is_per_camera_and_ignores_unusable():
    df = pd.DataFrame({"camera_id": ["a"] * 4 + ["b"] * 4,
                       "total_vehicles": pd.array([1, 2, 3, None, 10, 20, 30, 40], dtype="Int64"),
                       "motorcycle_count": pd.array([0, 1, 1, None, 5, 5, 5, 5], dtype="Int64"),
                       "bus_count": pd.array([0] * 3 + [None] + [0] * 4, dtype="Int64"),
                       "truck_count": pd.array([0] * 3 + [None] + [0] * 4, dtype="Int64"),
                       "is_usable": [True, True, True, False, True, True, True, True],
                       "light_condition": ["day"] * 8})
    out = add_traffic_index(df)
    assert out.loc[2, "traffic_index"] == out.loc[7, "traffic_index"] == 100      # top of each camera
    assert pd.isna(out.loc[3, "traffic_index"])                                   # unusable stays NA
    assert out.loc[1, "relative_density"] == 1.0                                  # 2 / median(1,2,3)
    assert out.loc[5, "relative_density"] == 20 / 25                              # camera b median 25


def test_weather_uses_the_hour_ending_after_the_photo():
    tz = "Asia/Bangkok"
    images = pd.DataFrame({"camera_id": ["1"], "timestamp": [pd.Timestamp("2026-08-25 14:20", tz=tz)]})
    hours = pd.date_range("2026-08-25 13:00", periods=4, freq="h", tz=tz)
    weather = pd.DataFrame({"camera_id": "1", "weather_hour": hours.astype(str), "temperature_2m": 30.0,
                            "relative_humidity_2m": 70, "precipitation": [0.0, 0.0, 3.0, 0.0],  # 15:00 = rain 14-15h
                            "cloud_cover": 100, "wind_speed_10m": 5, "weather_code": 61,
                            "grid_latitude": 13.7, "grid_longitude": 100.5})
    cfg = {"drizzle_threshold_mm": 0.1, "rain_threshold_mm": 0.5, "heavy_rain_threshold_mm": 7.6}
    out = add_weather(images, weather, cfg)
    assert out.loc[0, "rainfall"] == 3.0 and bool(out.loc[0, "is_raining"])
    assert out.loc[0, "weather_condition"] == "moderate_rain"
    assert out.loc[0, "rainfall_prev_hour"] == 0.0


def test_osm_classification_and_distance():
    assert classify({"amenity": "school"}) == "school"
    assert classify({"shop": "mall", "office": "company"}) == "mall"
    assert classify({"railway": "station"}) == "station"
    assert classify({"amenity": "cafe"}) is None
    # 0.001 degree of latitude is about 111 m
    assert abs(haversine_m(13.75, 100.5, 13.751, 100.5) - 111) < 1
