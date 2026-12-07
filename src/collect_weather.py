"""External source 1: historical hourly weather from the Open-Meteo Historical Weather API.

One request covers all cameras (the API accepts comma-separated coordinates) for the CCTV
date range, in Asia/Bangkok time. The raw JSON response is cached; nothing is re-downloaded
unless --refresh is given.

Writes  data/external/weather/raw/open_meteo_<start>_<end>.json   (cached API response)
        data/external/weather/weather_hourly.csv   one row per camera per hour

Usage:  python -m src.collect_weather
        python -m src.collect_weather --print-url        (show the request URL only)
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
import requests

from src.common import get_logger, load_config

API = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["temperature_2m", "relative_humidity_2m", "precipitation", "rain",
          "cloud_cover", "wind_speed_10m", "weather_code"]


def load_cameras(config) -> pd.DataFrame:
    cams = pd.read_csv(config["paths"]["raw_metadata"] / "cctv_info.csv")
    return cams[["camera_id", "latitude", "longitude"]].sort_values("camera_id").reset_index(drop=True)


def date_range(config) -> tuple[str, str]:
    ts = pd.read_parquet(config["paths"]["intermediate"] / "image_index.parquet", columns=["timestamp"])["timestamp"]
    return ts.min().date().isoformat(), ts.max().date().isoformat()


def build_url(cams: pd.DataFrame, start: str, end: str) -> str:
    lat = ",".join(f"{v:.5f}" for v in cams["latitude"])
    lon = ",".join(f"{v:.5f}" for v in cams["longitude"])
    return (f"{API}?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}"
            f"&hourly={','.join(HOURLY)}&timezone=Asia%2FBangkok")


def to_table(response: list, cams: pd.DataFrame) -> pd.DataFrame:
    """Turn the API's list of per-location results into one long table."""
    if isinstance(response, dict):  # a single location returns an object, not a list
        response = [response]
    if len(response) != len(cams):
        raise ValueError(f"expected {len(cams)} locations, got {len(response)}")
    frames = []
    for cam, loc in zip(cams.itertuples(), response):
        frame = pd.DataFrame(loc["hourly"])
        frame.insert(0, "camera_id", cam.camera_id)
        frame["grid_latitude"], frame["grid_longitude"] = loc["latitude"], loc["longitude"]
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    table["weather_hour"] = pd.to_datetime(table.pop("time")).dt.tz_localize("Asia/Bangkok")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Download historical weather")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--print-url", action="store_true")
    args = parser.parse_args()

    config = load_config()
    out_dir = config["paths"]["external_weather"]
    log = get_logger("weather", config["paths"]["outputs"] / "logs" / "weather.log")
    cams = load_cameras(config)
    start, end = date_range(config)
    url = build_url(cams, start, end)
    if args.print_url:
        print(url)
        return

    cache = out_dir / "raw" / f"open_meteo_{start}_{end}.json"
    if cache.exists() and not args.refresh:
        log.info("using cached %s", cache.name)
        response = json.loads(cache.read_text(encoding="utf-8"))
    else:
        reply = requests.get(url, timeout=60)
        reply.raise_for_status()
        response = reply.json()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(response), encoding="utf-8")
        log.info("downloaded weather for %d cameras %s..%s", len(cams), start, end)

    table = to_table(response, cams)
    table.to_csv(out_dir / "weather_hourly.csv", index=False)
    cells = table.drop_duplicates(["grid_latitude", "grid_longitude", "weather_hour"])
    log.info("weather rows=%d, grid cells=%d, weekly rain per cell: %s mm", len(table),
             cells[["grid_latitude", "grid_longitude"]].drop_duplicates().shape[0],
             cells.groupby(["grid_latitude", "grid_longitude"])["precipitation"].sum().round(1).tolist())


if __name__ == "__main__":
    main()
