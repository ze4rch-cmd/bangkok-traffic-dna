"""Stage 2b: compare YOLO counts with reference counts on a stratified sample of 40 images.

Inputs  outputs/validation/validation_sample.csv   40 images: 22 day / 6 twilight / 12 night,
                                                   16 of them taken in rain (fixed seed)
        outputs/validation/reference_counts.csv    reference counts for those images
Writes  outputs/validation/yolo_validation.csv, yolo_validation_summary.csv,
        outputs/validation/annotated/<sample_no>.jpg  (YOLO boxes drawn)

Reference counts: made by visual inspection of each image enlarged 2x, by Claude (AI
assistant) — NOT by a human annotator. Dense scenes carry roughly ±20% uncertainty.
Replace reference_counts.csv with human counts to re-validate; nothing else changes.

Usage:  python -m src.validate_yolo
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from ultralytics import YOLO

from src.common import load_config
from src.detect_vehicles import CLASS_NAMES, count_result


def main() -> None:
    config = load_config()
    det_cfg, paths = config["detection"], config["paths"]
    vdir = paths["outputs"] / "validation"
    sample = pd.read_csv(vdir / "validation_sample.csv")
    ref = pd.read_csv(vdir / "reference_counts.csv")
    model = YOLO(det_cfg["model"])
    primary, extras = det_cfg["confidence"], det_cfg.get("extra_thresholds", [])
    run_conf = min([primary, *extras])
    rows, sens = [], []
    (vdir / "annotated").mkdir(exist_ok=True)
    # same procedure as detect_vehicles: batches of `batch_size`, run once at the lowest
    # threshold, then filter at each threshold
    files = [str(paths["raw_cctv"] / p) for p in sample["image_path"]]
    size = det_cfg["batch_size"]
    results = []
    for i in range(0, len(files), size):
        results += model.predict(files[i: i + size], imgsz=det_cfg["image_size"], conf=run_conf,
                                 classes=list(CLASS_NAMES), verbose=False)
    for r, res in zip(sample.itertuples(), results):
        c = count_result(res, primary)
        for t in sorted({primary, *extras}):
            sens.append({"sample_no": r.sample_no, "threshold": t, "yolo_total": count_result(res, t)["total_vehicles"]})
        keep = res.boxes.conf >= primary
        res.boxes = res.boxes[keep]
        res.save(filename=str(vdir / "annotated" / f"{r.sample_no:02d}.jpg"))
        rows.append({"sample_no": r.sample_no, "image_id": r.image_id, "light_condition": r.light_condition,
                     "is_raining": r.is_raining, "yolo_total": c["total_vehicles"],
                     "yolo_motorcycle": c["motorcycle_count"]})
    val = pd.DataFrame(rows).merge(ref, on="sample_no")
    val["error"] = val["yolo_total"] - val["reference_total"]
    val["abs_error"] = val["error"].abs()
    val["moto_error"] = val["yolo_motorcycle"] - val["reference_motorcycle"]
    val.to_csv(vdir / "yolo_validation.csv", index=False)

    def summarise(g: pd.DataFrame) -> pd.Series:
        ref_sum = g["reference_total"].sum()
        return pd.Series({
            "images": len(g), "MAE (vehicles)": round(g["abs_error"].mean(), 2),
            "mean error (bias)": round(g["error"].mean(), 2),
            "YOLO / reference total": round(g["yolo_total"].sum() / ref_sum, 2) if ref_sum else np.nan,
            "motorcycles found / reference": round(g["yolo_motorcycle"].sum() / g["reference_motorcycle"].sum(), 2)
            if g["reference_motorcycle"].sum() else np.nan,
            "rank correlation": round(g["yolo_total"].corr(g["reference_total"], method="spearman"), 2)
            if len(g) > 3 else np.nan})

    parts = [("all", val)] + [(f"light: {k}", g) for k, g in val.groupby("light_condition")] + \
            [(f"rain: {k}", g) for k, g in val.groupby("is_raining")] + \
            [(f"scene: {k}", g) for k, g in val.groupby("scene_density")]
    summary = pd.DataFrame({name: summarise(g) for name, g in parts}).T.reset_index(names="group")
    summary.to_csv(vdir / "yolo_validation_summary.csv", index=False)
    print(summary.to_string(index=False))
    sens = pd.DataFrame(sens).merge(ref[["sample_no", "reference_total"]], on="sample_no")
    table = sens.groupby("threshold").apply(lambda g: pd.Series({
        "found / reference": round(g["yolo_total"].sum() / g["reference_total"].sum(), 2),
        "MAE": round((g["yolo_total"] - g["reference_total"]).abs().mean(), 2),
        "images over-counted": int((g["yolo_total"] > g["reference_total"]).sum()),
        "rank correlation": round(g["yolo_total"].corr(g["reference_total"], method="spearman"), 2)}),
        include_groups=False).reset_index()
    table.to_csv(vdir / "threshold_sensitivity.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
