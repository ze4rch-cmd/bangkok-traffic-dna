"""Stage 1: inspect the raw CCTV dataset and measure basic image quality.

Reads   data/intermediate/image_manifest.csv   (from src.extract_images)
        data/raw/metadata/cctv_info.csv        (camera metadata from the course Drive)
Writes  data/intermediate/image_index.parquet  one row per image: timestamp, size, md5,
                                               readability, brightness, blur, frozen flag
        outputs/inspection/camera_summary.csv  coverage per camera
        outputs/inspection/report.md           human-readable findings

Nothing is dropped here: problems are flagged so later stages can decide.

Usage:  python -m src.inspect_dataset            (all images, ~5-10 min on a laptop)
        python -m src.inspect_dataset --limit 2000   (test mode)
"""
from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.common import get_logger, load_config, progress

TZ = "Asia/Bangkok"


def measure_image(path: str) -> dict:
    """Read one image; return size, md5, readability, brightness and a blur score."""
    result = {"file_md5": None, "is_readable": False, "image_width": None, "image_height": None,
              "image_brightness": np.nan, "image_blurriness": np.nan, "thumb": None}
    try:
        raw = Path(path).read_bytes()
        result["file_md5"] = hashlib.md5(raw).hexdigest()
        with Image.open(path) as img:
            img.load()
            result["image_width"], result["image_height"] = img.size
            grey = np.asarray(img.convert("L").resize((320, 180)), dtype=np.float32)
        result["is_readable"] = True
        result["image_brightness"] = float(grey.mean())
        # Variance of a Laplacian filter: low value = blurry or flat (e.g. blank frame)
        lap = (-4 * grey[1:-1, 1:-1] + grey[:-2, 1:-1] + grey[2:, 1:-1]
               + grey[1:-1, :-2] + grey[1:-1, 2:])
        result["image_blurriness"] = float(lap.var())
        # 32x24 thumbnail kept for frozen-frame detection (camera re-sends the same view)
        thumb = Image.fromarray(grey.astype(np.uint8)).resize((32, 24))
        result["thumb"] = np.asarray(thumb, dtype=np.uint8).tobytes()
    except Exception as error:  # corrupted / truncated / missing file
        result["error"] = repr(error)[:200]
    return result


def build_index(manifest: pd.DataFrame, image_root: Path, workers: int) -> pd.DataFrame:
    paths = [str(image_root / p) for p in manifest["image_path"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        measured = list(progress(pool.map(measure_image, paths, chunksize=64),
                                 total=len(paths), desc="inspect", unit="img", mininterval=10))
    index = pd.concat([manifest.reset_index(drop=True), pd.DataFrame(measured)], axis=1)
    index["file_size_bytes"] = [Path(p).stat().st_size if Path(p).exists() else pd.NA for p in paths]
    index["timestamp"] = (pd.to_datetime(index["timestamp_text"], format="%Y%m%d_%H%M%S")
                          .dt.tz_localize(TZ))
    index["timestamp_source"] = "filename"
    index["camera_id"] = index["camera_id"].astype(str)
    index["image_id"] = index["camera_id"] + "_" + index["timestamp_text"]
    index = index.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)
    # Frozen feed: identical bytes to the previous image from the same camera
    index["is_frozen"] = index["file_md5"].notna() & (
        index["file_md5"] == index.groupby("camera_id")["file_md5"].shift(1))
    # Near-duplicate frames: mean absolute pixel difference to the previous image (0-255).
    # A live camera always changes a little (traffic, noise); a frozen feed gives ~0.
    thumbs = index["thumb"].apply(lambda b: np.frombuffer(b, np.uint8).astype(np.int16) if b else None)
    prev = thumbs.groupby(index["camera_id"]).shift(1)
    index["diff_from_prev"] = [float(np.abs(a - b).mean()) if a is not None and b is not None else np.nan
                               for a, b in zip(thumbs, prev)]
    index["is_frozen"] = index["is_frozen"] | (index["diff_from_prev"] < 0.5)
    index = index.drop(columns="thumb")
    index["minutes_since_prev"] = (index.groupby("camera_id")["timestamp"].diff()
                                   .dt.total_seconds() / 60)
    return index


def camera_summary(index: pd.DataFrame, cameras: pd.DataFrame) -> pd.DataFrame:
    grouped = index.groupby("camera_id")
    summary = pd.DataFrame({
        "images": grouped.size(),
        "first": grouped["timestamp"].min(),
        "last": grouped["timestamp"].max(),
        "days_covered": grouped["timestamp"].apply(lambda s: s.dt.date.nunique()),
        "median_interval_min": grouped["minutes_since_prev"].median().round(1),
        "gaps_over_30min": grouped["minutes_since_prev"].apply(lambda s: int((s > 30).sum())),
        "unreadable": grouped["is_readable"].apply(lambda s: int((~s).sum())),
        "frozen": grouped["is_frozen"].sum().astype(int),
        "median_brightness": grouped["image_brightness"].median().round(1),
    })
    cams = cameras.assign(camera_id=cameras["camera_id"].astype(str)).set_index("camera_id")
    summary = summary.join(cams[["location_en", "latitude", "longitude", "image_count"]], how="outer")
    summary["count_matches_metadata"] = summary["images"] == summary["image_count"]
    return summary.reset_index().rename(columns={"index": "camera_id"})


def write_report(index: pd.DataFrame, summary: pd.DataFrame, cameras: pd.DataFrame, path: Path) -> None:
    ts = index["timestamp"]
    by_day = index.groupby(ts.dt.strftime("%a %d %b"), sort=False).size()
    hours = ts.dt.hour
    small = index["file_size_bytes"].astype(float) < 5000
    lines = [
        "# Dataset inspection report", "",
        "Generated by `python -m src.inspect_dataset`. All numbers computed from the files.", "",
        "## Overview",
        f"- Images: **{len(index):,}** from **{index['camera_id'].nunique()}** camera folders",
        f"- Cameras in cctv_info.csv: **{len(cameras)}**; folders without metadata: "
        f"{sorted(set(index['camera_id']) - set(cameras['camera_id'].astype(str)))}",
        f"- Time range: **{ts.min():%a %d %b %Y %H:%M}** to **{ts.max():%a %d %b %Y %H:%M}** (Asia/Bangkok)",
        f"- Hours of day present: {hours.min()}:00 to {hours.max()}:59",
        f"- Median interval between images of one camera: **{index['minutes_since_prev'].median():.1f} min**",
        f"- Image sizes (w x h): {index.groupby(['image_width','image_height']).size().sort_values(ascending=False).head(5).to_dict()}",
        "", "## Quality flags",
        f"- Unreadable files: {int((~index['is_readable']).sum())}",
        f"- Very small files (< 5 KB, likely blank): {int(small.sum())}",
        f"- Frozen frames (identical to previous image): {int(index['is_frozen'].sum())}",
        f"- Gaps > 30 min inside a camera's series: {int((index['minutes_since_prev'] > 30).sum())}",
        f"- Cameras whose image count differs from cctv_info.csv: "
        f"{summary.loc[~summary['count_matches_metadata'], 'camera_id'].tolist()}",
        "", "## Images per day", "", "| Day | Images |", "|---|---|",
        *[f"| {day} | {n:,} |" for day, n in by_day.items()],
        "", "## Images per hour of day", "", "| Hour | Images |", "|---|---|",
        *[f"| {h:02d} | {n:,} |" for h, n in hours.value_counts().sort_index().items()],
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect CCTV dataset")
    parser.add_argument("--limit", type=int, default=None, help="test mode: first N images")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    config = load_config()
    paths = config["paths"]
    log = get_logger("inspect", paths["outputs"] / "logs" / "inspect.log")

    manifest = pd.read_csv(paths["intermediate"] / "image_manifest.csv", dtype={"camera_id": str,
                           "timestamp_text": str})
    manifest = manifest[manifest["status"] != "unparsed_name"]
    if args.limit:
        manifest = manifest.head(args.limit)
    cameras = pd.read_csv(paths["raw_metadata"] / "cctv_info.csv")

    index = build_index(manifest, paths["raw_cctv"], args.workers)
    out_dir = paths["outputs"] / "inspection"
    out_dir.mkdir(parents=True, exist_ok=True)
    index.to_parquet(paths["intermediate"] / "image_index.parquet", index=False)
    summary = camera_summary(index, cameras)
    summary.to_csv(out_dir / "camera_summary.csv", index=False, encoding="utf-8-sig")
    write_report(index, summary, cameras, out_dir / "report.md")
    log.info("index -> %s", paths["intermediate"] / "image_index.parquet")
    log.info("report -> %s", out_dir / "report.md")


if __name__ == "__main__":
    main()
