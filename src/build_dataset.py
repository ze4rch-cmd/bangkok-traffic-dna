"""Stage 3: clean, merge and engineer features -> the final analysis table.

Inputs  data/intermediate/image_index.parquet      (src.inspect_dataset)
        data/intermediate/detections.parquet       (src.detect_vehicles)
        data/raw/metadata/cctv_info.csv
        data/external/weather/weather_hourly.csv   (src.collect_weather)
        data/external/holidays/holidays.csv        (src.scrape_holidays)
        data/external/osm/camera_poi_counts.csv    (src.collect_osm)
Output  data/processed/traffic_dataset.parquet     one row per image (all images kept)
        data/processed/cameras.csv                 one row per camera (metadata + OSM + stats)
        outputs/validation/merge_report.md         row counts and checks after every merge

Rules
- Nothing is deleted. Bad images get image_quality_flag != "ok" and is_usable = False.
- Failed or missing detections stay NA (never 0), so they cannot look like empty roads.
- Very busy images are kept: they are real traffic, not outliers.

Usage:  python -m src.build_dataset
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import get_logger, load_config

TZ = "Asia/Bangkok"
COUNT_COLS = ["car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicles"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def quality_flags(df: pd.DataFrame) -> pd.Series:
    flag = pd.Series("ok", index=df.index, dtype="string")
    flag[df["is_frozen"]] = "frozen"
    flag[(df["image_width"] == 246) & (df["image_height"] == 205)] = "no_signal"   # test pattern
    flag[(df["image_brightness"] >= 250) & (df["image_blurriness"] < 1)] = "blank"  # white frame
    flag[~df["is_readable"]] = "unreadable"
    return flag


def time_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["timestamp"]
    df["date"] = ts.dt.strftime("%Y-%m-%d")
    df["hour"] = ts.dt.hour.astype("Int64")
    df["minute_of_day"] = (ts.dt.hour * 60 + ts.dt.minute).astype("Int64")
    df["day_of_week"] = pd.Categorical(ts.dt.day_name(), categories=DAY_ORDER, ordered=True)
    df["day_of_week_num"] = ts.dt.dayofweek.astype("Int64")
    df["is_weekend"] = df["day_of_week_num"] >= 5
    hours = ts.dt.hour
    df["time_period"] = np.select(
        [hours < 7, hours < 10, hours < 16, hours < 20], ["early_morning", "morning_rush", "midday", "evening_rush"],
        default="night")
    # Bangkok, late August: sunrise ~06:00, sunset ~18:30. Night images are harder for YOLO.
    minutes = df["minute_of_day"].astype(int)
    df["light_condition"] = np.select([minutes < 6 * 60 + 30, minutes < 18 * 60 + 15, minutes < 19 * 60],
                                      ["twilight", "day", "twilight"], default="night")
    return df


def add_traffic_index(df: pd.DataFrame) -> pd.DataFrame:
    """Camera-normalised density. Each camera sees a different road area, so raw counts are
    not comparable across cameras. traffic_index = percentile rank (0-100) of an image's
    vehicle count among that camera's own usable images; relative_density = count / camera
    median. Both measure visible accumulation, not speed or flow."""
    usable = df["is_usable"]
    counts = df["total_vehicles"].astype("float")
    df["traffic_index"] = np.nan
    df.loc[usable, "traffic_index"] = (counts[usable].groupby(df.loc[usable, "camera_id"])
                                       .rank(pct=True, method="average") * 100).round(1)
    medians = counts[usable & (df["light_condition"] == "day")].groupby(df["camera_id"]).median()
    df["camera_median_vehicles"] = df["camera_id"].map(medians)
    df["relative_density"] = np.where(usable & (df["camera_median_vehicles"] > 0),
                                      counts / df["camera_median_vehicles"], np.nan)
    df["traffic_level"] = pd.cut(df["traffic_index"], [-0.1, 33.3, 66.7, 100.1],
                                 labels=["low", "medium", "high"]).astype("string")
    total = df["total_vehicles"].astype("float")
    df["motorcycle_ratio"] = np.where(total > 0, df["motorcycle_count"].astype("float") / total, np.nan)
    df["heavy_vehicle_ratio"] = np.where(
        total > 0, (df["bus_count"].astype("float") + df["truck_count"].astype("float")) / total, np.nan)
    return df


def add_weather(df: pd.DataFrame, weather: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Open-Meteo hourly precipitation at time T is the total for the hour ending at T, so an
    image taken at 14:20 is matched to the 15:00 value (rain during 14:00-15:00)."""
    weather = weather.copy()
    weather["camera_id"] = weather["camera_id"].astype(str)
    weather["weather_hour"] = pd.to_datetime(weather["weather_hour"], utc=True).dt.tz_convert(TZ)
    df["weather_hour"] = df["timestamp"].dt.ceil("h")
    keep = ["camera_id", "weather_hour", "temperature_2m", "relative_humidity_2m", "precipitation",
            "cloud_cover", "wind_speed_10m", "weather_code", "grid_latitude", "grid_longitude"]
    df = df.merge(weather[keep], on=["camera_id", "weather_hour"], how="left", validate="many_to_one")
    df = df.rename(columns={"temperature_2m": "temperature", "relative_humidity_2m": "relative_humidity",
                            "precipitation": "rainfall", "wind_speed_10m": "wind_speed"})
    df["weather_cell"] = (df["grid_latitude"].round(3).astype(str) + "," + df["grid_longitude"].round(3).astype(str))
    drizzle, rain, heavy = cfg["drizzle_threshold_mm"], cfg["rain_threshold_mm"], cfg["heavy_rain_threshold_mm"]
    # Reanalysis data reports many hours of tiny drizzle, so 0.1-0.5 mm/h is its own class and
    # is_raining is NA there: rain-vs-dry comparisons use clearly dry vs clearly rainy hours.
    df["weather_condition"] = np.select(
        [df["rainfall"].isna(), df["rainfall"] < drizzle, df["rainfall"] < rain, df["rainfall"] < 2.5,
         df["rainfall"] < heavy],
        ["unknown", "dry", "drizzle", "light_rain", "moderate_rain"], default="heavy_rain")
    df["is_raining"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    df.loc[df["weather_condition"] == "dry", "is_raining"] = False
    df.loc[df["rainfall"] >= rain, "is_raining"] = True
    # Rain in the previous hour too (wet roads, people delaying trips)
    prev = weather[["camera_id", "weather_hour", "precipitation"]].copy()
    prev["weather_hour"] = prev["weather_hour"] + pd.Timedelta(hours=1)
    df = df.merge(prev.rename(columns={"precipitation": "rainfall_prev_hour"}),
                  on=["camera_id", "weather_hour"], how="left", validate="many_to_one")
    return df


def add_holidays(df: pd.DataFrame, holidays: pd.DataFrame) -> pd.DataFrame:
    hol = holidays.copy()
    hol["date"] = pd.to_datetime(hol["date"]).dt.strftime("%Y-%m-%d")
    first = hol.sort_values("is_public_holiday", ascending=False).drop_duplicates("date")
    df = df.merge(first[["date", "holiday_name", "holiday_type"]], on="date", how="left", validate="many_to_one")
    df["is_holiday"] = df["holiday_name"].notna()
    public = pd.to_datetime(hol.loc[hol["is_public_holiday"], "date"]).sort_values().to_numpy()
    days = pd.to_datetime(df["date"]).to_numpy()
    pos = np.searchsorted(public, days)
    prev_h = public[np.clip(pos - 1, 0, len(public) - 1)]
    next_h = public[np.clip(pos, 0, len(public) - 1)]
    df["days_since_public_holiday"] = ((days - prev_h) / np.timedelta64(1, "D")).astype(int)
    df["days_to_public_holiday"] = ((next_h - days) / np.timedelta64(1, "D")).astype(int)
    df["is_month_end"] = pd.to_datetime(df["date"]).dt.is_month_end   # common Thai payday
    return df


def area_profile(osm: pd.DataFrame) -> pd.DataFrame:
    cats = [c.replace("nearby_", "").replace("_count", "") for c in osm.columns if c.startswith("nearby_")]
    for cat in cats:
        osm[f"near_{cat}"] = osm[f"nearby_{cat}_count"] > 0
    # Dominant type = category whose count is highest relative to the average camera
    ratios = pd.DataFrame({cat: osm[f"nearby_{cat}_count"] / max(osm[f"nearby_{cat}_count"].mean(), 1e-9)
                           for cat in cats})
    osm["dominant_area_type"] = np.where(ratios.max(axis=1) >= 1.5, ratios.idxmax(axis=1), "mixed")
    osm["area_tags"] = ratios.apply(lambda r: ",".join(c for c in cats if osm.loc[r.name, f"near_{c}"]), axis=1)
    return osm


def main() -> None:
    config = load_config()
    paths = config["paths"]
    log = get_logger("build", paths["outputs"] / "logs" / "build.log")
    report = ["# Merge and cleaning report", ""]

    def step(name: str, frame: pd.DataFrame, before: int | None = None):
        msg = f"- **{name}**: {len(frame):,} rows" + (f" (before {before:,})" if before is not None else "")
        report.append(msg)
        log.info(msg)
        if before is not None and len(frame) != before:
            raise RuntimeError(f"row count changed at step {name}: merge created duplicates")

    index = pd.read_parquet(paths["intermediate"] / "image_index.parquet")
    index["camera_id"] = index["camera_id"].astype(str)
    step("image index", index)

    det = pd.read_parquet(paths["intermediate"] / "detections.parquet")
    n = len(index)
    df = index.merge(det.drop(columns=["error"], errors="ignore"), on="image_path", how="left", validate="one_to_one")
    df["detection_status"] = df["detection_status"].fillna("not_processed")
    step("+ detections", df, n)

    cams = pd.read_csv(paths["raw_metadata"] / "cctv_info.csv")
    cams["camera_id"] = cams["camera_id"].astype(str)
    bad_coords = cams[~cams["latitude"].between(13.4, 14.2) | ~cams["longitude"].between(100.2, 101.0)]
    report.append(f"- cameras with coordinates outside Bangkok: {bad_coords['camera_id'].tolist()}")
    df = df.merge(cams[["camera_id", "location", "location_en", "location_detail_en", "latitude", "longitude"]]
                  .rename(columns={"location": "camera_name_th", "location_en": "camera_name"}),
                  on="camera_id", how="left", validate="many_to_one")
    step("+ camera metadata", df, n)

    df["image_quality_flag"] = quality_flags(df)
    df["is_usable"] = (df["image_quality_flag"] == "ok") & (df["detection_status"] == "ok")
    extra_cols = [c for c in df.columns if c.startswith(("total_vehicles_c", "motorcycle_count_c"))]
    for col in COUNT_COLS + extra_cols:   # counts from unusable images are not trusted -> NA, never 0
        df[col] = df[col].astype("Int64").where(df["is_usable"])
    df = time_features(df)
    df = add_traffic_index(df)

    weather = pd.read_csv(paths["external_weather"] / "weather_hourly.csv")
    df = add_weather(df, weather, config["weather"])
    step("+ weather", df, n)
    report.append(f"  - images without weather match: {int(df['rainfall'].isna().sum())}")

    holidays = pd.read_csv(paths["external_holidays"] / "holidays.csv")
    df = add_holidays(df, holidays)
    step("+ holidays", df, n)
    report.append(f"  - images on a holiday: {int(df['is_holiday'].sum())}")

    osm = area_profile(pd.read_csv(paths["external_osm"] / "camera_poi_counts.csv"))
    osm["camera_id"] = osm["camera_id"].astype(str)
    df = df.merge(osm.drop(columns=["radius_m"]), on="camera_id", how="left", validate="many_to_one")
    step("+ OSM counts", df, n)

    df["image_id"] = df["image_id"].astype("string")
    out = paths["processed"] / "traffic_dataset.parquet"
    df.to_parquet(out, index=False)

    # Camera table for maps and the infrastructure analysis
    usable = df[df["is_usable"]]
    stats = usable.groupby("camera_id").agg(
        usable_images=("image_id", "size"), mean_vehicles=("total_vehicles", "mean"),
        median_vehicles=("total_vehicles", "median"), p90_vehicles=("total_vehicles", lambda s: s.quantile(0.9)),
        mean_motorcycle_ratio=("motorcycle_ratio", "mean"))
    camera_table = (cams.merge(osm, on="camera_id", how="left")
                    .merge(stats.reset_index(), on="camera_id", how="left")
                    .merge(df.groupby("camera_id")["image_quality_flag"].value_counts().unstack(fill_value=0)
                           .add_prefix("images_").reset_index(), on="camera_id", how="left"))
    camera_table.to_csv(paths["processed"] / "cameras.csv", index=False, encoding="utf-8-sig")

    report += ["", "## Quality flags", "", "| flag | images |", "|---|---|",
               *[f"| {k} | {v:,} |" for k, v in df["image_quality_flag"].value_counts().items()],
               "", f"- detection status: {df['detection_status'].value_counts().to_dict()}",
               f"- usable images: {int(df['is_usable'].sum()):,} of {len(df):,}",
               f"- output: `{out.relative_to(config['paths']['processed'].parents[1])}`  "
               f"({len(df.columns)} columns)"]
    (paths["outputs"] / "validation").mkdir(parents=True, exist_ok=True)
    (paths["outputs"] / "validation" / "merge_report.md").write_text("\n".join(report), encoding="utf-8")
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
