"""Save one annotated example per camera (YOLO boxes drawn) for the dashboard drill-down.

Picks a usable daytime image near 10:00 on Wednesday 26 Aug for each camera (fallback: any usable
daytime image), runs YOLO with the project settings and writes assets/annotated/<camera_id>.jpg.

Usage:  python -m src.make_annotated_examples
"""
from __future__ import annotations

import pandas as pd
from ultralytics import YOLO

from src.common import PROJECT_ROOT, load_config
from src.detect_vehicles import CLASS_NAMES


def main() -> None:
    config = load_config()
    det, paths = config["detection"], config["paths"]
    idx = pd.read_parquet(paths["intermediate"] / "image_index.parquet")
    idx = idx[(~idx["is_frozen"]) & (idx["image_width"] >= 300) & (idx["image_brightness"] < 250)]
    idx = idx[idx["timestamp"].dt.hour.between(9, 15)].copy()
    target = pd.Timestamp("2026-08-26 10:00", tz="Asia/Bangkok")
    idx["gap"] = (idx["timestamp"] - target).abs()
    picks = idx.sort_values("gap").drop_duplicates("camera_id")
    out = PROJECT_ROOT / "assets" / "annotated"
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(det["model"])
    for r in picks.itertuples():
        res = model.predict(str(paths["raw_cctv"] / r.image_path), imgsz=det["image_size"], conf=det["confidence"],
                            classes=list(CLASS_NAMES), verbose=False)[0]
        res.save(filename=str(out / f"{r.camera_id}.jpg"), conf=False, font_size=8, line_width=1)
    print(f"saved {len(picks)} examples to {out}")


if __name__ == "__main__":
    main()
