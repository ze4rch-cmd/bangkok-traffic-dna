# Step 2: count vehicles in every image with YOLO, check the counts, save example pictures.
#
#   python -m src.detect_vehicles detect [--limit 200]   (resumes if stopped)
#   python -m src.detect_vehicles combine                (merge the saved chunks)
#   python -m src.detect_vehicles validate               (compare with 40 reference counts)
#   python -m src.detect_vehicles examples               (one annotated image per camera)
#
# Broken images get detection_status="failed" and NA counts (never 0).
import argparse
import time

import numpy as np
import pandas as pd

from src.helpers import (BATCH_SIZE, CLASS_NAMES, CONFIDENCE, EXTRA_THRESHOLDS, IMAGE_SIZE, INTERMEDIATE,
                         RAW_IMAGES, ROOT, TZ, VALIDATION, YOLO_MODEL)

DET_DIR = INTERMEDIATE / "detections"
RUN_CONF = min([CONFIDENCE, *EXTRA_THRESHOLDS])   # YOLO runs once at the lowest threshold


def load_model():
    from ultralytics import YOLO
    return YOLO(YOLO_MODEL)


def predict(model, files, conf=RUN_CONF):
    return model.predict(files, imgsz=IMAGE_SIZE, conf=conf, classes=list(CLASS_NAMES), verbose=False)


def count_result(result, min_conf=0.0):
    # count boxes per vehicle class above min_conf
    counts = {f"{name}_count": 0 for name in CLASS_NAMES.values()}
    confidences = []
    for cls, conf in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        name = CLASS_NAMES.get(int(cls))
        if name and conf >= min_conf:
            counts[f"{name}_count"] += 1
            confidences.append(conf)
    counts["total_vehicles"] = sum(counts.values())
    counts["mean_confidence"] = sum(confidences) / len(confidences) if confidences else None
    return counts


def all_counts(result):
    # main threshold + extra columns for the other thresholds (e.g. total_vehicles_c25)
    row = count_result(result, CONFIDENCE)
    for t in EXTRA_THRESHOLDS:
        extra = count_result(result, t)
        row[f"total_vehicles_c{int(t * 100):02d}"] = extra["total_vehicles"]
        row[f"motorcycle_count_c{int(t * 100):02d}"] = extra["motorcycle_count"]
    return row


# ---------------------------------------------------------------- detect
def detect(limit=None, chunk_size=500):
    DET_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(INTERMEDIATE / "image_manifest.csv", dtype=str)
    todo = manifest.loc[manifest["status"] != "unparsed_name", "image_path"].tolist()[:limit]
    done = set()
    for part in DET_DIR.glob("part_*.parquet"):
        done.update(pd.read_parquet(part, columns=["image_path"])["image_path"])
    todo = [p for p in todo if p not in done]
    print(f"{len(done)} images already done, {len(todo)} to process")
    if not todo:
        return
    model = load_model()
    next_part = len(list(DET_DIR.glob("part_*.parquet")))
    start = time.time()
    for offset in range(0, len(todo), chunk_size):
        chunk_paths = todo[offset: offset + chunk_size]
        rows = []
        for i in range(0, len(chunk_paths), BATCH_SIZE):
            group = chunk_paths[i: i + BATCH_SIZE]
            files = [str(RAW_IMAGES / p) for p in group]
            try:
                for rel, res in zip(group, predict(model, files)):
                    rows.append({"image_path": rel, "detection_status": "ok", **all_counts(res)})
            except Exception:
                # retry one by one so one bad file doesn't fail the whole batch
                for rel, file in zip(group, files):
                    try:
                        rows.append({"image_path": rel, "detection_status": "ok", **all_counts(predict(model, file)[0])})
                    except Exception as error:
                        rows.append({"image_path": rel, "detection_status": "failed", "error": repr(error)[:200]})
        chunk = pd.DataFrame(rows)
        for col in ["car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicles"]:
            chunk[col] = chunk.get(col, pd.Series(dtype="Int64")).astype("Int64")
        chunk["model_name"], chunk["image_size"], chunk["confidence_threshold"] = YOLO_MODEL, IMAGE_SIZE, CONFIDENCE
        chunk.to_parquet(DET_DIR / f"part_{next_part:04d}.parquet", index=False)   # saved chunk = resumable
        next_part += 1
        finished = offset + len(chunk_paths)
        rate = finished / (time.time() - start)
        print(f"{finished}/{len(todo)} images, {rate:.1f} img/s, ~{(len(todo) - finished) / rate / 60:.0f} min left")
    combine()


def combine():
    parts = sorted(DET_DIR.glob("part_*.parquet"))
    data = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).drop_duplicates("image_path", keep="last")
    data.to_parquet(INTERMEDIATE / "detections.parquet", index=False)
    print(f"combined {len(parts)} chunks: {len(data)} rows, {data['detection_status'].value_counts().to_dict()}")


# ---------------------------------------------------------------- validate
# Reference counts (outputs/validation/reference_counts.csv) were made by visual inspection with
# Claude (AI), not by a human. Replace that file with human counts to re-validate.
def summarise(g):
    ref_sum, ref_moto = g["reference_total"].sum(), g["reference_motorcycle"].sum()
    return pd.Series({
        "images": len(g), "MAE (vehicles)": round(g["abs_error"].mean(), 2),
        "mean error (bias)": round(g["error"].mean(), 2),
        "YOLO / reference total": round(g["yolo_total"].sum() / ref_sum, 2) if ref_sum else np.nan,
        "motorcycles found / reference": round(g["yolo_motorcycle"].sum() / ref_moto, 2) if ref_moto else np.nan,
        "rank correlation": round(g["yolo_total"].corr(g["reference_total"], method="spearman"), 2)
        if len(g) > 3 else np.nan})


def validate():
    sample = pd.read_csv(VALIDATION / "validation_sample.csv")
    ref = pd.read_csv(VALIDATION / "reference_counts.csv")
    (VALIDATION / "annotated").mkdir(exist_ok=True)
    model = load_model()
    files = [str(RAW_IMAGES / p) for p in sample["image_path"]]
    results = []
    for i in range(0, len(files), BATCH_SIZE):   # same batches as the main run
        results += predict(model, files[i: i + BATCH_SIZE])
    rows, sens = [], []
    for r, res in zip(sample.itertuples(), results):
        c = count_result(res, CONFIDENCE)
        for t in sorted({CONFIDENCE, *EXTRA_THRESHOLDS}):
            sens.append({"sample_no": r.sample_no, "threshold": t, "yolo_total": count_result(res, t)["total_vehicles"]})
        res.boxes = res.boxes[res.boxes.conf >= CONFIDENCE]
        res.save(filename=str(VALIDATION / "annotated" / f"{r.sample_no:02d}.jpg"))
        rows.append({"sample_no": r.sample_no, "image_id": r.image_id, "light_condition": r.light_condition,
                     "is_raining": r.is_raining, "yolo_total": c["total_vehicles"], "yolo_motorcycle": c["motorcycle_count"]})
    val = pd.DataFrame(rows).merge(ref, on="sample_no")
    val["error"] = val["yolo_total"] - val["reference_total"]
    val["abs_error"] = val["error"].abs()
    val["moto_error"] = val["yolo_motorcycle"] - val["reference_motorcycle"]
    val.to_csv(VALIDATION / "yolo_validation.csv", index=False)

    groups = [("all", val)] + [(f"light: {k}", g) for k, g in val.groupby("light_condition")] + \
             [(f"rain: {k}", g) for k, g in val.groupby("is_raining")] + \
             [(f"scene: {k}", g) for k, g in val.groupby("scene_density")]
    summary = pd.DataFrame({name: summarise(g) for name, g in groups}).T.reset_index(names="group")
    summary.to_csv(VALIDATION / "yolo_validation_summary.csv", index=False)
    print(summary.to_string(index=False))

    sens = pd.DataFrame(sens).merge(ref[["sample_no", "reference_total"]], on="sample_no")
    table = sens.groupby("threshold").apply(lambda g: pd.Series({
        "found / reference": round(g["yolo_total"].sum() / g["reference_total"].sum(), 2),
        "MAE": round((g["yolo_total"] - g["reference_total"]).abs().mean(), 2),
        "images over-counted": int((g["yolo_total"] > g["reference_total"]).sum()),
        "rank correlation": round(g["yolo_total"].corr(g["reference_total"], method="spearman"), 2)}),
        include_groups=False).reset_index()
    table.to_csv(VALIDATION / "threshold_sensitivity.csv", index=False)
    print(table.to_string(index=False))


# ---------------------------------------------------------------- examples for the dashboard
def examples():
    # one clear daytime image per camera, closest to Wed 26 Aug 10:00
    idx = pd.read_parquet(INTERMEDIATE / "image_index.parquet")
    idx = idx[(~idx["is_frozen"]) & (idx["image_width"] >= 300) & (idx["image_brightness"] < 250)]
    idx = idx[idx["timestamp"].dt.hour.between(9, 15)].copy()
    idx["gap"] = (idx["timestamp"] - pd.Timestamp("2026-08-26 10:00", tz=TZ)).abs()
    picks = idx.sort_values("gap").drop_duplicates("camera_id")
    out = ROOT / "assets" / "annotated"
    out.mkdir(parents=True, exist_ok=True)
    model = load_model()
    for r in picks.itertuples():
        res = predict(model, str(RAW_IMAGES / r.image_path), conf=CONFIDENCE)[0]
        res.save(filename=str(out / f"{r.camera_id}.jpg"), conf=False, font_size=8, line_width=1)
    print(f"saved {len(picks)} examples to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["detect", "combine", "validate", "examples"])
    parser.add_argument("--limit", type=int, default=None, help="test mode: only the first N images")
    args = parser.parse_args()
    {"detect": lambda: detect(args.limit), "combine": combine, "validate": validate, "examples": examples}[args.step]()
