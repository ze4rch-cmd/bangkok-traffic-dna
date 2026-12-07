# Step 3: clean the data, merge everything, add features -> data/processed/traffic_dataset.parquet
#
#   python -m src.build_dataset
#
# Rules: nothing is deleted (bad images get is_usable = False), and counts of unusable
# images stay NA (never 0) so they cannot look like empty roads.
import numpy as np
import pandas as pd

from src.helpers import (CAMERA_INFO, DRIZZLE_MM, HEAVY_RAIN_MM, IMPORT_DIR, INTERMEDIATE, PROCESSED,
                         RAIN_MM, ROOT, TZ, VALIDATION)

COUNT_COLS = ["car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicles"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def quality_flags(df):
    flag = pd.Series("ok", index=df.index, dtype="string")
    flag[df["is_frozen"]] = "frozen"
    flag[(df["image_width"] == 246) & (df["image_height"] == 205)] = "no_signal"   # test pattern
    flag[(df["image_brightness"] >= 250) & (df["image_blurriness"] < 1)] = "blank"  # white frame
    flag[~df["is_readable"]] = "unreadable"
    return flag


def time_features(df):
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
    # late-August Bangkok: sunrise ~06:00, sunset ~18:30
    minutes = df["minute_of_day"].astype(int)
    df["light_condition"] = np.select([minutes < 6 * 60 + 30, minutes < 18 * 60 + 15, minutes < 19 * 60],
                                      ["twilight", "day", "twilight"], default="night")
    return df


def add_traffic_index(df):
    # cameras see different road areas, so compare each image with its own camera:
    # traffic_index = percentile 0-100 within the camera, relative_density = count / camera median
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


def add_weather(df, weather):
    # Open-Meteo rain at 15:00 = rain during 14:00-15:00, so a 14:20 photo uses the 15:00 value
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
    drizzle, rain, heavy = DRIZZLE_MM, RAIN_MM, HEAVY_RAIN_MM
    # drizzle (0.1-0.5 mm) gets is_raining = NA, so rain-vs-dry tests use clear cases only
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


def add_holidays(df, holidays):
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


def area_profile(osm):
    cats = [c.replace("nearby_", "").replace("_count", "") for c in osm.columns if c.startswith("nearby_")]
    for cat in cats:
        osm[f"near_{cat}"] = osm[f"nearby_{cat}_count"] > 0
    # dominant type = category most above the average camera (>= 1.5x), else "mixed"
    ratios = pd.DataFrame({cat: osm[f"nearby_{cat}_count"] / max(osm[f"nearby_{cat}_count"].mean(), 1e-9)
                           for cat in cats})
    osm["dominant_area_type"] = np.where(ratios.max(axis=1) >= 1.5, ratios.idxmax(axis=1), "mixed")
    osm["area_tags"] = ratios.apply(lambda r: ",".join(c for c in cats if osm.loc[r.name, f"near_{c}"]), axis=1)
    return osm


def camera_table(df, cams, osm):
    # one row per camera: metadata + OSM counts + traffic stats (for maps and analysis 5)
    usable = df[df["is_usable"]]
    stats = usable.groupby("camera_id").agg(
        usable_images=("image_id", "size"), mean_vehicles=("total_vehicles", "mean"),
        median_vehicles=("total_vehicles", "median"), p90_vehicles=("total_vehicles", lambda s: s.quantile(0.9)),
        mean_motorcycle_ratio=("motorcycle_ratio", "mean"))
    flags = df.groupby("camera_id")["image_quality_flag"].value_counts().unstack(fill_value=0).add_prefix("images_")
    return (cams.merge(osm, on="camera_id", how="left").merge(stats.reset_index(), on="camera_id", how="left")
            .merge(flags.reset_index(), on="camera_id", how="left"))


def build():
    report = ["# Merge and cleaning report", ""]

    def check(name, frame, before=None):
        # after every merge the row count must stay the same (no duplicates)
        report.append(f"- **{name}**: {len(frame):,} rows" + (f" (before {before:,})" if before is not None else ""))
        if before is not None and len(frame) != before:
            raise RuntimeError(f"row count changed at step {name}: merge created duplicates")

    index = pd.read_parquet(INTERMEDIATE / "image_index.parquet")
    index["camera_id"] = index["camera_id"].astype(str)
    check("image index", index)
    n = len(index)

    det = pd.read_parquet(INTERMEDIATE / "detections.parquet")
    df = index.merge(det.drop(columns=["error"], errors="ignore"), on="image_path", how="left", validate="one_to_one")
    df["detection_status"] = df["detection_status"].fillna("not_processed")
    check("+ detections", df, n)

    cams = pd.read_csv(CAMERA_INFO)
    cams["camera_id"] = cams["camera_id"].astype(str)
    bad_coords = cams[~cams["latitude"].between(13.4, 14.2) | ~cams["longitude"].between(100.2, 101.0)]
    report.append(f"- cameras with coordinates outside Bangkok: {bad_coords['camera_id'].tolist()}")
    df = df.merge(cams[["camera_id", "location", "location_en", "location_detail_en", "latitude", "longitude"]]
                  .rename(columns={"location": "camera_name_th", "location_en": "camera_name"}),
                  on="camera_id", how="left", validate="many_to_one")
    check("+ camera metadata", df, n)

    df["image_quality_flag"] = quality_flags(df)
    df["is_usable"] = (df["image_quality_flag"] == "ok") & (df["detection_status"] == "ok")
    extra_cols = [c for c in df.columns if c.startswith(("total_vehicles_c", "motorcycle_count_c"))]
    for col in COUNT_COLS + extra_cols:   # unusable image -> NA, never 0
        df[col] = df[col].astype("Int64").where(df["is_usable"])
    df = time_features(df)
    df = add_traffic_index(df)

    df = add_weather(df, pd.read_csv(IMPORT_DIR / "weather_hourly.csv"))
    check("+ weather", df, n)
    report.append(f"  - images without weather match: {int(df['rainfall'].isna().sum())}")

    df = add_holidays(df, pd.read_csv(IMPORT_DIR / "holidays.csv"))
    check("+ holidays", df, n)
    report.append(f"  - images on a holiday: {int(df['is_holiday'].sum())}")

    osm = area_profile(pd.read_csv(IMPORT_DIR / "camera_poi_counts.csv"))
    osm["camera_id"] = osm["camera_id"].astype(str)
    df = df.merge(osm.drop(columns=["radius_m"]), on="camera_id", how="left", validate="many_to_one")
    check("+ OSM counts", df, n)

    df["image_id"] = df["image_id"].astype("string")
    out = PROCESSED / "traffic_dataset.parquet"
    df.to_parquet(out, index=False)
    camera_table(df, cams, osm).to_csv(PROCESSED / "cameras.csv", index=False, encoding="utf-8-sig")

    report += ["", "## Quality flags", "", "| flag | images |", "|---|---|",
               *[f"| {k} | {v:,} |" for k, v in df["image_quality_flag"].value_counts().items()],
               "", f"- detection status: {df['detection_status'].value_counts().to_dict()}",
               f"- usable images: {int(df['is_usable'].sum()):,} of {len(df):,}",
               f"- output: `{out.relative_to(ROOT)}`  ({len(df.columns)} columns)"]
    VALIDATION.mkdir(parents=True, exist_ok=True)
    (VALIDATION / "merge_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    return df


# ---------------------------------------------------------------- schema doc (docs/schema.md)
MEANING = {
    "image_id": "camera_id + timestamp, unique per image", "image_path": "path under data/raw/images",
    "camera_id": "BMA camera number (from cctv_info.csv)", "timestamp_text": "YYYYMMDD_HHMMSS from the file name",
    "location_label": "Thai label from the original file name", "original_name": "file name inside the zip",
    "zip_size_bytes": "size inside the zip", "status": "extraction status",
    "file_md5": "hash of the file bytes", "is_readable": "image opened without error",
    "image_width": "pixels", "image_height": "pixels", "image_brightness": "mean grey level 0-255",
    "image_blurriness": "variance of Laplacian (low = blurry/flat)", "file_size_bytes": "bytes on disk",
    "timestamp": "photo time, Asia/Bangkok", "timestamp_source": "where the time came from",
    "is_frozen": "identical/near-identical to previous image of the camera",
    "diff_from_prev": "mean abs pixel difference to previous image (32x24 grey)",
    "minutes_since_prev": "gap to previous image of the camera",
    "detection_status": "ok / not_processed / failed", "car_count": "YOLO cars (NA if image unusable)",
    "motorcycle_count": "YOLO motorcycles", "bus_count": "YOLO buses", "truck_count": "YOLO trucks",
    "total_vehicles": "sum of the four classes at the primary threshold (0.07)",
    "mean_confidence": "mean YOLO box confidence", "model_name": "YOLO weights", "image_size": "YOLO input size",
    "confidence_threshold": "primary threshold",
    "camera_name": "English location (cctv_info.location_en)", "camera_name_th": "Thai location",
    "location_detail_en": "direction / detail", "latitude": "camera latitude", "longitude": "camera longitude",
    "image_quality_flag": "ok / frozen / blank / no_signal / unreadable",
    "is_usable": "quality ok AND detection ok — only these are analysed",
    "date": "YYYY-MM-DD", "hour": "0-23", "minute_of_day": "minutes after midnight", "day_of_week": "Monday..Sunday",
    "day_of_week_num": "0 = Monday", "is_weekend": "Saturday or Sunday",
    "time_period": "early_morning / morning_rush / midday / evening_rush / night",
    "light_condition": "day / twilight / night (from clock time, late-August sun)",
    "traffic_index": "percentile 0-100 of total_vehicles within the camera",
    "camera_median_vehicles": "camera's median daytime total_vehicles",
    "relative_density": "total_vehicles / camera_median_vehicles (1 = normal for that camera)",
    "traffic_level": "low / medium / high (traffic_index terciles)",
    "motorcycle_ratio": "motorcycles / total (NA if 0 vehicles)", "heavy_vehicle_ratio": "(bus+truck) / total",
    "weather_hour": "Open-Meteo hour matched (end of the hour containing the photo)",
    "temperature": "deg C", "relative_humidity": "%", "rainfall": "mm in the matched hour",
    "cloud_cover": "%", "wind_speed": "km/h", "weather_code": "WMO code",
    "grid_latitude": "Open-Meteo grid cell", "grid_longitude": "Open-Meteo grid cell", "weather_cell": "grid cell id",
    "weather_condition": "dry <0.1 / drizzle 0.1-0.5 / light 0.5-2.5 / moderate 2.5-7.6 / heavy >=7.6 mm/h",
    "is_raining": "True >=0.5 mm, False <0.1 mm, NA for drizzle", "rainfall_prev_hour": "mm in the hour before",
    "holiday_name": "holiday on that date (none in this dataset)", "holiday_type": "public / government_only / ...",
    "is_holiday": "date is in the holiday table", "days_since_public_holiday": "days after the last public holiday",
    "days_to_public_holiday": "days before the next public holiday", "is_month_end": "last day of the month",
    "dominant_area_type": "OSM category most over-represented near the camera, else mixed",
    "area_tags": "all OSM categories within 500 m",
}


def write_schema(df):
    lines = ["# Final dataset schema", "", f"`data/processed/traffic_dataset.parquet` — {len(df):,} rows "
             f"(one per CCTV image), {len(df.columns)} columns. Generated by `python -m src.build_dataset`.", "",
             "| column | type | non-null | example | meaning |", "|---|---|---|---|---|"]
    for col in df.columns:
        s = df[col]
        example = str(s.dropna().iloc[0] if s.notna().any() else "")[:28].replace("|", "/")
        meaning = MEANING.get(col, "")
        if not meaning and col.startswith("nearby_"):
            meaning = f"OSM {col.split('_')[1]} POIs within 500 m"
        elif not meaning and col.startswith("near_"):
            meaning = f"at least one OSM {col[5:]} within 500 m"
        elif not meaning and col.startswith("nearest_"):
            meaning = f"distance (m) to nearest OSM {col.split('_')[1]}"
        elif not meaning and col.startswith(("total_vehicles_c", "motorcycle_count_c")):
            meaning = f"same count at confidence 0.{col[-2:]} (sensitivity check)"
        lines.append(f"| `{col}` | {s.dtype} | {int(s.notna().sum()):,} | {example} | {meaning} |")
    (ROOT / "docs" / "schema.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    write_schema(build())
