# Step 4: the 5 analyses + combined analyses -> data/processed/analysis/*.csv + findings.json
#
#   python -m src.analysis
#
# Only usable images are analysed. relative_density = vehicles / camera's median daytime count
# (1.0 = normal for that camera). Rain effects compare rainy vs dry images of the SAME camera,
# hour and weekday/weekend ("matched"), tested with Wilcoxon; camera groups with Mann-Whitney.
import json

import numpy as np
import pandas as pd
from scipy import stats

from src.helpers import ANALYSIS, CATEGORIES as CATS, IMPORT_DIR, PROCESSED

VEHICLES = ["car_count", "motorcycle_count", "bus_count", "truck_count"]


def bootstrap_ci(values, n=2000, seed=0):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 3:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return (round(float(low), 4), round(float(high), 4))


# ---------------------------------------------------------------- 1. general conditions
def general(df, cams, out):
    hourly = (df.groupby(["hour", "is_weekend"])
              .agg(mean_relative_density=("relative_density", "mean"), mean_vehicles=("total_vehicles", "mean"),
                   mean_traffic_index=("traffic_index", "mean"), images=("image_id", "size"))
              .reset_index())
    hourly.to_csv(out / "hourly_profile.csv", index=False)
    comp = df[VEHICLES].sum()
    comp_share = (comp / comp.sum()).round(4)
    pd.DataFrame({"vehicle": [v.replace("_count", "") for v in VEHICLES], "detections": comp.values,
                  "share": comp_share.values}).to_csv(out / "composition.csv", index=False)
    weekday = hourly[~hourly["is_weekend"]]
    day_hours = weekday[weekday["hour"].between(6, 18)]
    am = day_hours[day_hours["hour"] < 12].sort_values("mean_relative_density").iloc[-1]
    pm = day_hours[day_hours["hour"] >= 12].sort_values("mean_relative_density").iloc[-1]
    quiet = day_hours.sort_values("mean_relative_density").iloc[0]
    ranking = cams.dropna(subset=["median_vehicles"]).sort_values("median_vehicles", ascending=False)
    ranking[["camera_id", "location_en", "median_vehicles", "mean_vehicles", "p90_vehicles", "usable_images"]] \
        .to_csv(out / "camera_ranking.csv", index=False)
    return {
        "weekday_morning_peak_hour": int(am["hour"]), "weekday_morning_peak_density": round(am["mean_relative_density"], 3),
        "weekday_afternoon_peak_hour": int(pm["hour"]), "weekday_afternoon_peak_density": round(pm["mean_relative_density"], 3),
        "weekday_quietest_day_hour": int(quiet["hour"]), "weekday_quietest_density": round(quiet["mean_relative_density"], 3),
        "composition_share": {k.replace("_count", ""): float(v) for k, v in comp_share.items()},
        "busiest_cameras": ranking.head(5)[["camera_id", "location_en", "median_vehicles"]].to_dict("records"),
        "quietest_cameras": ranking.tail(5)[["camera_id", "location_en", "median_vehicles"]].to_dict("records"),
    }


# ---------------------------------------------------------------- 2. weather
def matched_rain_effect(df, value, by=None):
    # rainy minus dry mean inside each camera x hour x weekend cell
    keys = ["camera_id", "hour", "is_weekend"] + (by or [])
    df = df[df["is_raining"].notna()].assign(is_raining=lambda d: d["is_raining"].astype(bool))
    cell = (df.groupby(keys + ["is_raining"])[value].mean().unstack("is_raining")
            .dropna(subset=[True, False]))
    cell = cell.rename(columns={True: "rainy", False: "dry"}).reset_index()
    cell["diff"] = cell["rainy"] - cell["dry"]
    return cell


def weather(df, out):
    day = df[df["light_condition"] != "night"]
    res = {}
    for value in ["relative_density", "motorcycle_ratio", "mean_confidence"]:
        cells = matched_rain_effect(day, value)
        cells.to_csv(out / f"rain_matched_{value}.csv", index=False)
        diffs = cells["diff"].to_numpy()
        test = stats.wilcoxon(diffs) if len(diffs) >= 10 else None
        res[value] = {"matched_cells": int(len(cells)), "mean_dry": round(cells["dry"].mean(), 4),
                      "mean_rainy": round(cells["rainy"].mean(), 4), "mean_diff": round(float(np.nanmean(diffs)), 4),
                      "ci95": bootstrap_ci(diffs), "wilcoxon_p": (round(float(test.pvalue), 5) if test else None)}
    order = ["dry", "drizzle", "light_rain", "moderate_rain", "heavy_rain"]
    by_cond = (day.groupby("weather_condition")
               .agg(images=("image_id", "size"), mean_relative_density=("relative_density", "mean"),
                    motorcycle_ratio=("motorcycle_ratio", "mean"), mean_confidence=("mean_confidence", "mean"))
               .reindex(order).reset_index())
    by_cond.to_csv(out / "weather_condition_summary.csv", index=False)
    res["by_condition"] = by_cond.round(4).to_dict("records")
    # rain effect by time period (combined analysis)
    cells_p = matched_rain_effect(day, "relative_density", ["time_period"])
    period = cells_p.groupby("time_period")["diff"].agg(["mean", "count"]).round(4)
    cis = cells_p.groupby("time_period")["diff"].apply(lambda d: bootstrap_ci(d.to_numpy()))
    period["ci_low"] = [c[0] for c in cis.reindex(period.index)]
    period["ci_high"] = [c[1] for c in cis.reindex(period.index)]
    period = period.reset_index()
    period.to_csv(out / "rain_effect_by_period.csv", index=False)
    res["by_period"] = period.to_dict("records")
    # rain effect per camera (which locations are most affected)
    cam = matched_rain_effect(day, "relative_density").groupby("camera_id")["diff"].agg(["mean", "count"]).reset_index()
    cam = cam[cam["count"] >= 3].sort_values("mean")
    cam.to_csv(out / "rain_effect_by_camera.csv", index=False)
    rain_hours = df.drop_duplicates(["weather_cell", "weather_hour"])
    res["hour_share_by_condition"] = rain_hours["weather_condition"].value_counts(normalize=True).round(3).to_dict()
    return res


# ---------------------------------------------------------------- 3. day of week
def day_of_week(df, out):
    day = df[df["hour"].between(7, 18)]          # same hours for every day -> fair comparison
    by_day = (day.groupby("day_of_week", observed=True)
              .agg(mean_relative_density=("relative_density", "mean"), mean_vehicles=("total_vehicles", "mean"),
                   motorcycle_ratio=("motorcycle_ratio", "mean"), images=("image_id", "size"),
                   cameras=("camera_id", "nunique"),
                   rainy_share=("is_raining", lambda s: float(s.astype("float").mean())))
              .reset_index())
    by_day.to_csv(out / "day_of_week.csv", index=False)
    heat = df.pivot_table(index="day_of_week", columns="hour", values="relative_density", aggfunc="mean", observed=True)
    heat.to_csv(out / "day_hour_heatmap.csv")
    # camera-level weekend ratio, same hours
    cam = day.groupby(["camera_id", "is_weekend"])["total_vehicles"].mean().unstack()
    cam["weekend_ratio"] = cam[True] / cam[False]
    cam = cam.dropna()
    test = stats.wilcoxon(cam[True] - cam[False])
    images_by_day = df.groupby("day_of_week", observed=True)["image_id"].size()
    return {
        "by_day": by_day.round(4).to_dict("records"),
        "busiest_day": str(by_day.sort_values("mean_relative_density").iloc[-1]["day_of_week"]),
        "quietest_day": str(by_day.sort_values("mean_relative_density").iloc[0]["day_of_week"]),
        "median_camera_weekend_ratio": round(float(cam["weekend_ratio"].median()), 3),
        "cameras_busier_on_weekend": int((cam["weekend_ratio"] > 1).sum()), "cameras_compared": int(len(cam)),
        "weekend_vs_weekday_wilcoxon_p": round(float(test.pvalue), 6),
        "usable_images_by_day": {str(k): int(v) for k, v in images_by_day.items()},
    }


# ---------------------------------------------------------------- 4. holidays
def holidays(df_all, holiday_table, out):
    start, end = df_all["date"].min(), df_all["date"].max()
    hol = holiday_table.copy()
    hol["in_window"] = hol["date"].between(start, end)
    hol.to_csv(out / "holiday_calendar.csv", index=False)
    public = hol[hol["is_public_holiday"]]
    before = public[public["date"] < start].tail(1)
    after = public[public["date"] > end].head(1)
    return {"window": [start, end], "holidays_in_window": int(hol["in_window"].sum()),
            "nearest_before": before[["date", "holiday_name"]].to_dict("records"),
            "nearest_after": after[["date", "holiday_name"]].to_dict("records"),
            "images_on_holidays": int(df_all["is_holiday"].sum())}


# ---------------------------------------------------------------- 5. infrastructure
def camera_metrics(df):
    # per-camera traffic shape, relative to the camera's own level
    wd = df[~df["is_weekend"]]

    def ratio(mask_a, mask_b, frame):
        a = frame[mask_a].groupby("camera_id")["total_vehicles"].mean()
        b = frame[mask_b].groupby("camera_id")["total_vehicles"].mean()
        return a / b

    day_hours = df["hour"].between(7, 18)
    m = pd.DataFrame({
        "weekend_ratio": ratio(df["is_weekend"] & day_hours, ~df["is_weekend"] & day_hours, df),
        "morning_peak_ratio": ratio(wd["hour"].between(7, 9), wd["hour"].between(10, 15), wd),
        "evening_peak_ratio": ratio(wd["hour"].between(16, 18), wd["hour"].between(10, 15), wd),
        "late_evening_ratio": ratio(df["hour"].between(19, 21), df["hour"].between(10, 15), df),
        "motorcycle_share": df.groupby("camera_id")["motorcycle_count"].sum() / df.groupby("camera_id")["total_vehicles"].sum(),
        "heavy_share": (df.groupby("camera_id")["bus_count"].sum() + df.groupby("camera_id")["truck_count"].sum())
                       / df.groupby("camera_id")["total_vehicles"].sum(),
    })
    return m.reset_index()


def infrastructure(df, cams, out):
    metrics = camera_metrics(df).merge(cams[["camera_id"] + [f"near_{c}" for c in CATS] + ["dominant_area_type"]],
                                       on="camera_id", how="left")
    metrics.to_csv(out / "camera_metrics.csv", index=False)
    rows = []
    for cat in CATS:
        near = metrics[metrics[f"near_{cat}"] == True]   # noqa: E712
        far = metrics[metrics[f"near_{cat}"] == False]   # noqa: E712
        for metric in ["weekend_ratio", "morning_peak_ratio", "evening_peak_ratio", "late_evening_ratio",
                       "motorcycle_share", "heavy_share"]:
            a, b = near[metric].dropna(), far[metric].dropna()
            p = stats.mannwhitneyu(a, b).pvalue if len(a) >= 5 and len(b) >= 5 else np.nan
            rows.append({"category": cat, "metric": metric, "cameras_near": len(a), "cameras_not_near": len(b),
                         "median_near": a.median(), "median_not_near": b.median(),
                         "difference": a.median() - b.median(), "mann_whitney_p": p})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(out / "infrastructure_comparison.csv", index=False)
    # hourly profiles by category (weekday & weekend)
    prof = []
    for cat in CATS:
        sub = df[df[f"near_{cat}"] == True]   # noqa: E712
        g = sub.groupby(["is_weekend", "hour"])["relative_density"].mean().reset_index()
        g["category"] = cat
        prof.append(g)
    g = df.groupby(["is_weekend", "hour"])["relative_density"].mean().reset_index()
    g["category"] = "all cameras"
    prof.append(g)
    pd.concat(prof).to_csv(out / "category_hourly_profile.csv", index=False)
    strongest = comparison[comparison["mann_whitney_p"] < 0.05].sort_values("mann_whitney_p")
    return {"significant_differences_p_lt_0.05": strongest.round(4).to_dict("records"),
            "tests_run": int(comparison["mann_whitney_p"].notna().sum())}


# ---------------------------------------------------------------- combined
def combined(df, out):
    day = df[df["light_condition"] != "night"]
    rows = []
    for cat in CATS:
        cells = matched_rain_effect(day[day[f"near_{cat}"] == True], "relative_density")   # noqa: E712
        low, high = bootstrap_ci(cells["diff"].to_numpy())
        rows.append({"category": cat, "matched_cells": len(cells), "rain_effect": cells["diff"].mean(),
                     "ci_low": low, "ci_high": high})
    rain_cat = pd.DataFrame(rows)
    rain_cat.to_csv(out / "rain_effect_by_category.csv", index=False)
    wk = df[df["hour"].between(7, 18)].groupby(["dominant_area_type", "day_of_week"], observed=True)[
        "relative_density"].mean().unstack()
    wk.to_csv(out / "area_type_by_day.csv")
    return {"rain_effect_by_category": rain_cat.round(4).to_dict("records")}


def clustering(df, cams, out, k=4):
    # k-means on each camera's weekday hourly shape (06-21h) -> camera "personalities"
    from sklearn.cluster import KMeans
    wd = df[~df["is_weekend"]]
    shape = wd.pivot_table(index="camera_id", columns="hour", values="relative_density", aggfunc="mean")
    shape = shape.loc[:, 6:21].dropna()
    if len(shape) < k * 3:
        return {"skipped": "too few cameras"}
    X = shape.to_numpy()
    X = X / X.mean(axis=1, keepdims=True)
    km = KMeans(n_clusters=k, n_init=20, random_state=0).fit(X)
    labels = pd.DataFrame({"camera_id": shape.index, "cluster": km.labels_})
    centres = pd.DataFrame(km.cluster_centers_, columns=shape.columns)
    names = {}
    for i, row in centres.iterrows():   # describe each centre's daily shape in words
        if row.loc[7:8].max() >= 1.35:
            name = "Morning rush"
        elif row.loc[16:18].max() >= 1.8:
            name = "Sharp evening rush"
        elif row.loc[19:21].mean() >= 0.8:
            name = "Busy into the night"
        else:
            name = "Daytime plateau"
        names[i] = name if name not in names.values() else f"{name} ({i + 1})"
    labels["cluster_name"] = labels["cluster"].map(names)
    labels.to_csv(out / "camera_clusters.csv", index=False)
    centres.insert(0, "cluster_name", centres.index.map(names))
    centres.to_csv(out / "cluster_centres.csv", index=False)
    return {"clusters": labels["cluster_name"].value_counts().to_dict()}


def robustness(df, out):
    # redo the headline results with the other YOLO thresholds: a finding should not depend on one
    rows = []
    for col in ["total_vehicles"] + sorted(c for c in df.columns if c.startswith("total_vehicles_c")):
        d = df.copy()
        d["total_vehicles"] = d[col].astype(float)
        med = d[d["light_condition"] == "day"].groupby("camera_id")["total_vehicles"].median()
        d["relative_density"] = d["total_vehicles"] / d["camera_id"].map(med).replace(0, np.nan)
        cells = matched_rain_effect(d[d["light_condition"] != "night"], "relative_density")
        wk = d[d["hour"].between(7, 18)].groupby(["camera_id", "is_weekend"])["total_vehicles"].mean().unstack()
        wd = d[~d["is_weekend"]].groupby("hour")["relative_density"].mean()
        rows.append({"counts": "primary (0.07)" if col == "total_vehicles" else f"threshold 0.{col[-2:]}",
                     "rain_effect": round(float(cells["diff"].mean()), 4),
                     "rain_ci95": bootstrap_ci(cells["diff"].to_numpy()),
                     "median_weekend_ratio": round(float((wk[True] / wk[False]).median()), 3),
                     "weekday_peak_hour": int(wd.loc[12:21].idxmax()),
                     "weekday_morning_peak_hour": int(wd.loc[6:11].idxmax())})
    table = pd.DataFrame(rows)
    table.to_csv(out / "robustness_thresholds.csv", index=False)
    return {"by_threshold": table.to_dict("records")}


def main():
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    out = ANALYSIS
    df_all = pd.read_parquet(PROCESSED / "traffic_dataset.parquet")
    df = df_all[df_all["is_usable"]].copy()
    for col in VEHICLES + ["total_vehicles"] + [c for c in df.columns if c.startswith("total_vehicles_c")]:
        df[col] = df[col].astype(float)
    cams = pd.read_csv(PROCESSED / "cameras.csv", dtype={"camera_id": str})
    hol = pd.read_csv(IMPORT_DIR / "holidays.csv")
    print(f"usable images: {len(df)} of {len(df_all)}, cameras: {df['camera_id'].nunique()}")

    findings = {
        "dataset": {"images_total": len(df_all), "images_usable": len(df), "cameras": int(df["camera_id"].nunique()),
                    "first": str(df_all["timestamp"].min()), "last": str(df_all["timestamp"].max()),
                    "vehicle_detections": int(df["total_vehicles"].sum()),
                    "quality_flags": df_all["image_quality_flag"].value_counts().to_dict()},
        "1_general": general(df, cams, out),
        "2_weather": weather(df, out),
        "3_day_of_week": day_of_week(df, out),
        "4_holidays": holidays(df_all, hol, out),
        "5_infrastructure": infrastructure(df, cams, out),
        "combined": combined(df, out),
        "clusters": clustering(df, cams, out),
        "robustness": robustness(df, out),
    }
    (out / "findings.json").write_text(json.dumps(findings, indent=2, default=str), encoding="utf-8")
    print("saved", out / "findings.json")


if __name__ == "__main__":
    main()
