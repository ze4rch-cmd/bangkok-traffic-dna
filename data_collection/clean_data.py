# cleans + merges everything into 1 table: data/processed/traffic_dataset.parquet
#   python data_collection/clean_data.py
# rule: nothing gets deleted, bad images just get is_usable = False and NA counts (never 0)
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAMS_FILE = ROOT / "data" / "raw" / "metadata" / "cctv_info.csv"
MID = ROOT / "data" / "intermediate"
OUT = ROOT / "data" / "processed"
REPORTS = ROOT / "data" / "reports" / "validation"
TZ = "Asia/Bangkok"
DRIZZLE, RAIN, HEAVY = 0.1, 0.5, 7.6    # mm of rain per hour

COUNTS = ["car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicles"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def quality_flags(df):
    flag = pd.Series("ok", index=df.index, dtype="string")
    flag[df["is_frozen"]] = "frozen"
    flag[(df["image_width"] == 246) & (df["image_height"] == 205)] = "no_signal"   # colour bar test pattern
    flag[(df["image_brightness"] >= 250) & (df["image_blurriness"] < 1)] = "blank"  # all white
    flag[~df["is_readable"]] = "unreadable"
    return flag


def time_features(df):
    ts = df["timestamp"]
    df["date"] = ts.dt.strftime("%Y-%m-%d")
    df["hour"] = ts.dt.hour.astype("Int64")
    df["minute_of_day"] = (ts.dt.hour * 60 + ts.dt.minute).astype("Int64")
    df["day_of_week"] = pd.Categorical(ts.dt.day_name(), categories=DAYS, ordered=True)
    df["day_of_week_num"] = ts.dt.dayofweek.astype("Int64")
    df["is_weekend"] = df["day_of_week_num"] >= 5
    h = ts.dt.hour
    df["time_period"] = np.select([h < 7, h < 10, h < 16, h < 20],
                                  ["early_morning", "morning_rush", "midday", "evening_rush"], default="night")
    # sunrise ~06:00, sunset ~18:30 in late august
    mins = df["minute_of_day"].astype(int)
    df["light_condition"] = np.select([mins < 6 * 60 + 30, mins < 18 * 60 + 15, mins < 19 * 60],
                                      ["twilight", "day", "twilight"], default="night")
    return df


def add_traffic_index(df):
    # each camera sees a different amount of road, so compare every image with its own camera
    ok = df["is_usable"]
    n = df["total_vehicles"].astype("float")
    df["traffic_index"] = np.nan
    df.loc[ok, "traffic_index"] = (n[ok].groupby(df.loc[ok, "camera_id"]).rank(pct=True, method="average") * 100).round(1)
    meds = n[ok & (df["light_condition"] == "day")].groupby(df["camera_id"]).median()
    df["camera_median_vehicles"] = df["camera_id"].map(meds)
    df["relative_density"] = np.where(ok & (df["camera_median_vehicles"] > 0), n / df["camera_median_vehicles"], np.nan)
    df["traffic_level"] = pd.cut(df["traffic_index"], [-0.1, 33.3, 66.7, 100.1],
                                 labels=["low", "medium", "high"]).astype("string")
    tot = df["total_vehicles"].astype("float")
    df["motorcycle_ratio"] = np.where(tot > 0, df["motorcycle_count"].astype("float") / tot, np.nan)
    df["heavy_vehicle_ratio"] = np.where(
        tot > 0, (df["bus_count"].astype("float") + df["truck_count"].astype("float")) / tot, np.nan)
    return df


def add_weather(df, wx):
    # open-meteo rain at 15:00 = rain from 14:00-15:00, so a 14:20 photo gets the 15:00 row
    wx = wx.copy()
    wx["camera_id"] = wx["camera_id"].astype(str)
    wx["weather_hour"] = pd.to_datetime(wx["weather_hour"], utc=True).dt.tz_convert(TZ)
    df["weather_hour"] = df["timestamp"].dt.ceil("h")
    keep = ["camera_id", "weather_hour", "temperature_2m", "relative_humidity_2m", "precipitation",
            "cloud_cover", "wind_speed_10m", "weather_code", "grid_latitude", "grid_longitude"]
    df = df.merge(wx[keep], on=["camera_id", "weather_hour"], how="left", validate="many_to_one")
    df = df.rename(columns={"temperature_2m": "temperature", "relative_humidity_2m": "relative_humidity",
                            "precipitation": "rainfall", "wind_speed_10m": "wind_speed"})
    df["weather_cell"] = (df["grid_latitude"].round(3).astype(str) + "," + df["grid_longitude"].round(3).astype(str))
    r = df["rainfall"]
    df["weather_condition"] = np.select([r.isna(), r < DRIZZLE, r < RAIN, r < 2.5, r < HEAVY],
                                        ["unknown", "dry", "drizzle", "light_rain", "moderate_rain"],
                                        default="heavy_rain")
    # drizzle gets NA so rain vs dry only uses clear cases
    df["is_raining"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    df.loc[df["weather_condition"] == "dry", "is_raining"] = False
    df.loc[r >= RAIN, "is_raining"] = True
    prev = wx[["camera_id", "weather_hour", "precipitation"]].copy()
    prev["weather_hour"] = prev["weather_hour"] + pd.Timedelta(hours=1)
    df = df.merge(prev.rename(columns={"precipitation": "rainfall_prev_hour"}),
                  on=["camera_id", "weather_hour"], how="left", validate="many_to_one")
    return df


def add_holidays(df, hols):
    temp = hols.copy()
    temp["date"] = pd.to_datetime(temp["date"]).dt.strftime("%Y-%m-%d")
    first = temp.sort_values("is_public_holiday", ascending=False).drop_duplicates("date")
    df = df.merge(first[["date", "holiday_name", "holiday_type"]], on="date", how="left", validate="many_to_one")
    df["is_holiday"] = df["holiday_name"].notna()
    pub = pd.to_datetime(temp.loc[temp["is_public_holiday"], "date"]).sort_values().to_numpy()
    days = pd.to_datetime(df["date"]).to_numpy()
    pos = np.searchsorted(pub, days)
    before = pub[np.clip(pos - 1, 0, len(pub) - 1)]
    after = pub[np.clip(pos, 0, len(pub) - 1)]
    df["days_since_public_holiday"] = ((days - before) / np.timedelta64(1, "D")).astype(int)
    df["days_to_public_holiday"] = ((after - days) / np.timedelta64(1, "D")).astype(int)
    df["is_month_end"] = pd.to_datetime(df["date"]).dt.is_month_end   # payday in thailand
    return df


def area_profile(osm):
    cats = [c.replace("nearby_", "").replace("_count", "") for c in osm.columns if c.startswith("nearby_")]
    for c in cats:
        osm[f"near_{c}"] = osm[f"nearby_{c}_count"] > 0
    # main area type = category way above the average camera (>= 1.5x), otherwise "mixed"
    lol = pd.DataFrame({c: osm[f"nearby_{c}_count"] / max(osm[f"nearby_{c}_count"].mean(), 1e-9) for c in cats})
    osm["dominant_area_type"] = np.where(lol.max(axis=1) >= 1.5, lol.idxmax(axis=1), "mixed")
    osm["area_tags"] = lol.apply(lambda r: ",".join(c for c in cats if osm.loc[r.name, f"near_{c}"]), axis=1)
    return osm


def camera_table(df, cams, osm):
    # 1 row per camera, used for maps
    ok = df[df["is_usable"]]
    stats = ok.groupby("camera_id").agg(
        usable_images=("image_id", "size"), mean_vehicles=("total_vehicles", "mean"),
        median_vehicles=("total_vehicles", "median"), p90_vehicles=("total_vehicles", lambda s: s.quantile(0.9)),
        mean_motorcycle_ratio=("motorcycle_ratio", "mean"))
    flags = df.groupby("camera_id")["image_quality_flag"].value_counts().unstack(fill_value=0).add_prefix("images_")
    return (cams.merge(osm, on="camera_id", how="left").merge(stats.reset_index(), on="camera_id", how="left")
            .merge(flags.reset_index(), on="camera_id", how="left"))


def build():
    notes = ["# Merge and cleaning report", ""]

    def check(name, thing, before=None):
        # row count has to stay the same after every merge (no duplicates)
        notes.append(f"- **{name}**: {len(thing):,} rows" + (f" (before {before:,})" if before is not None else ""))
        if before is not None and len(thing) != before:
            raise RuntimeError(f"row count changed at {name}, the merge made duplicates")

    idx = pd.read_parquet(MID / "image_index.parquet")
    idx["camera_id"] = idx["camera_id"].astype(str)
    check("image index", idx)
    n = len(idx)

    det = pd.read_parquet(MID / "detections.parquet")
    df = idx.merge(det.drop(columns=["error"], errors="ignore"), on="image_path", how="left", validate="one_to_one")
    df["detection_status"] = df["detection_status"].fillna("not_processed")
    check("+ detections", df, n)

    cams = pd.read_csv(CAMS_FILE)
    cams["camera_id"] = cams["camera_id"].astype(str)
    weird = cams[~cams["latitude"].between(13.4, 14.2) | ~cams["longitude"].between(100.2, 101.0)]
    notes.append(f"- cameras with coordinates outside Bangkok: {weird['camera_id'].tolist()}")
    df = df.merge(cams[["camera_id", "location", "location_en", "location_detail_en", "latitude", "longitude"]]
                  .rename(columns={"location": "camera_name_th", "location_en": "camera_name"}),
                  on="camera_id", how="left", validate="many_to_one")
    check("+ camera metadata", df, n)

    df["image_quality_flag"] = quality_flags(df)
    df["is_usable"] = (df["image_quality_flag"] == "ok") & (df["detection_status"] == "ok")
    extra = [c for c in df.columns if c.startswith(("total_vehicles_c", "motorcycle_count_c"))]
    for col in COUNTS + extra:
        df[col] = df[col].astype("Int64").where(df["is_usable"])   # unusable -> NA, never 0
    df = time_features(df)
    df = add_traffic_index(df)

    df = add_weather(df, pd.read_csv(HERE / "weather_hourly.csv"))
    check("+ weather", df, n)
    notes.append(f"  - images without weather match: {int(df['rainfall'].isna().sum())}")

    df = add_holidays(df, pd.read_csv(HERE / "holidays.csv"))
    check("+ holidays", df, n)
    notes.append(f"  - images on a holiday: {int(df['is_holiday'].sum())}")

    osm = area_profile(pd.read_csv(HERE / "camera_poi_counts.csv"))
    osm["camera_id"] = osm["camera_id"].astype(str)
    df = df.merge(osm.drop(columns=["radius_m"]), on="camera_id", how="left", validate="many_to_one")
    check("+ OSM counts", df, n)

    df["image_id"] = df["image_id"].astype("string")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "traffic_dataset.parquet", index=False)
    camera_table(df, cams, osm).to_csv(OUT / "cameras.csv", index=False, encoding="utf-8-sig")

    notes += ["", "## Quality flags", "", "| flag | images |", "|---|---|",
              *[f"| {k} | {v:,} |" for k, v in df["image_quality_flag"].value_counts().items()],
              "", f"- detection status: {df['detection_status'].value_counts().to_dict()}",
              f"- usable images: {int(df['is_usable'].sum()):,} of {len(df):,}",
              f"- output: `data/processed/traffic_dataset.parquet`  ({len(df.columns)} columns)"]
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "merge_report.md").write_text("\n".join(notes), encoding="utf-8")
    print("\n".join(notes))


if __name__ == "__main__":
    build()
