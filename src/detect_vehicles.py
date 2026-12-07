"""Stage 2: count vehicles in every CCTV image with a pretrained YOLO model.

Reads   data/intermediate/image_manifest.csv
Writes  data/intermediate/detections/part_*.parquet   (one file per chunk -> resumable)
        data/intermediate/detections.parquet          (all chunks combined, with --combine)
        outputs/logs/detect_failed.csv                 images that could not be processed

Failed images get detection_status="failed" and NA counts — never 0 — so a broken image
is never mistaken for an empty road.

Usage:
  python -m src.detect_vehicles --limit 200           # test mode
  python -m src.detect_vehicles                       # full run (resumes automatically)
  python -m src.detect_vehicles --combine             # merge chunks when finished
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from src.common import get_logger, load_config

CLASS_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def pick_device() -> str:
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def count_result(result, min_conf: float = 0.0) -> dict:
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


def combine(det_dir, out_path, log) -> None:
    parts = sorted(det_dir.glob("part_*.parquet"))
    data = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    data = data.drop_duplicates("image_path", keep="last")
    data.to_parquet(out_path, index=False)
    log.info("combined %d chunks -> %s (%d rows, status %s)", len(parts), out_path, len(data),
             data["detection_status"].value_counts().to_dict())


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO vehicle counting")
    parser.add_argument("--limit", type=int, default=None, help="test mode: first N images")
    parser.add_argument("--chunk", type=int, default=500, help="images per saved chunk")
    parser.add_argument("--combine", action="store_true", help="only merge finished chunks")
    args = parser.parse_args()

    config = load_config()
    paths, det_cfg = config["paths"], config["detection"]
    det_dir = paths["intermediate"] / "detections"
    det_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("detect", paths["outputs"] / "logs" / "detect.log")

    if args.combine:
        combine(det_dir, paths["intermediate"] / "detections.parquet", log)
        return

    manifest = pd.read_csv(paths["intermediate"] / "image_manifest.csv", dtype=str)
    todo = manifest.loc[manifest["status"] != "unparsed_name", "image_path"].tolist()
    if args.limit:
        todo = todo[: args.limit]
    done = set()
    for part in det_dir.glob("part_*.parquet"):
        done.update(pd.read_parquet(part, columns=["image_path"])["image_path"])
    todo = [p for p in todo if p not in done]
    log.info("%d images already done, %d to process", len(done), len(todo))
    if not todo:
        return

    from ultralytics import YOLO  # imported late so --combine works without torch
    model = YOLO(det_cfg["model"])
    device = pick_device()
    primary = det_cfg["confidence"]
    extras = det_cfg.get("extra_thresholds", [])
    run_conf = min([primary, *extras])
    log.info("model=%s imgsz=%s primary conf=%s (YOLO runs at %s, extra thresholds %s) device=%s",
             det_cfg["model"], det_cfg["image_size"], primary, run_conf, extras, device)

    def counts(res) -> dict:
        row = count_result(res, primary)
        for t in extras:
            extra = count_result(res, t)
            row[f"total_vehicles_c{int(t * 100):02d}"] = extra["total_vehicles"]
            row[f"motorcycle_count_c{int(t * 100):02d}"] = extra["motorcycle_count"]
        return row

    next_part = len(list(det_dir.glob("part_*.parquet")))
    start = time.time()
    for offset in range(0, len(todo), args.chunk):
        batch_paths = todo[offset: offset + args.chunk]
        rows = []
        for i in range(0, len(batch_paths), det_cfg["batch_size"]):
            group = batch_paths[i: i + det_cfg["batch_size"]]
            files = [str(paths["raw_cctv"] / p) for p in group]
            try:
                results = model.predict(files, imgsz=det_cfg["image_size"], conf=run_conf,
                                        classes=list(CLASS_NAMES), device=device, verbose=False)
                for rel, res in zip(group, results):
                    rows.append({"image_path": rel, "detection_status": "ok", **counts(res)})
            except Exception:
                # Retry one by one so a single bad file doesn't fail the whole group
                for rel, file in zip(group, files):
                    try:
                        res = model.predict(file, imgsz=det_cfg["image_size"], conf=run_conf,
                                            classes=list(CLASS_NAMES), device=device, verbose=False)[0]
                        rows.append({"image_path": rel, "detection_status": "ok", **counts(res)})
                    except Exception as error:
                        rows.append({"image_path": rel, "detection_status": "failed",
                                     "error": repr(error)[:200]})
        chunk = pd.DataFrame(rows)
        for col in ["car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicles"]:
            chunk[col] = chunk.get(col, pd.Series(dtype="Int64")).astype("Int64")
        chunk["model_name"] = det_cfg["model"]
        chunk["image_size"] = det_cfg["image_size"]
        chunk["confidence_threshold"] = primary
        chunk.to_parquet(det_dir / f"part_{next_part:04d}.parquet", index=False)
        next_part += 1
        finished = offset + len(batch_paths)
        rate = finished / (time.time() - start)
        log.info("%d/%d images  %.1f img/s  ~%.0f min left", finished, len(todo), rate,
                 (len(todo) - finished) / rate / 60)

    combine(det_dir, paths["intermediate"] / "detections.parquet", log)


if __name__ == "__main__":
    main()
