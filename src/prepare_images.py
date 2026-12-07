# Step 1: download the course dataset, extract the images, and check image quality.
#
#   python -m src.prepare_images download
#   python -m src.prepare_images extract  [--limit 500]
#   python -m src.prepare_images inspect  [--limit 500]
import argparse
import hashlib
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.helpers import CAMERA_INFO, INTERMEDIATE, OUTPUTS, RAW_IMAGES, ROOT, TZ

ZIP_PATH = ROOT / "data" / "raw" / "cctv_images.zip"
DRIVE_IDS = {CAMERA_INFO: "1VSCzWeNOV7ds_d9BNJ9i20_9JzyncL2F", ZIP_PATH: "1mHP-N0qtbBy5IxhjZVovP_8g1Hw2H7dO"}
# e.g. 1028_แยกสะพานแดง_แยกสะพานแดง_20260825_061012.jpg
NAME_RE = re.compile(r"^(?P<cam>\d+)_(?P<label>.*)_(?P<date>20\d{6})_(?P<time>\d{6})\.(?P<ext>jpe?g|png)$", re.I)


# ---------------------------------------------------------------- download (Google Drive)
def download():
    import gdown
    for target, file_id in DRIVE_IDS.items():
        if target.exists():
            print("already have", target)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=file_id, output=str(target), quiet=False)


# ---------------------------------------------------------------- extract
def decode_name(info):
    # Thai names without the UTF-8 flag are read as cp437 by Python -> undo that
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename


def extract(limit=None):
    # save as data/raw/images/<camera>/<camera>_<YYYYMMDD_HHMMSS>.jpg (short names, no Thai)
    rows = []
    with zipfile.ZipFile(ZIP_PATH) as archive:
        entries = [i for i in archive.infolist() if not i.is_dir()][:limit]
        for info in tqdm(entries, desc="extract", mininterval=5):
            original = decode_name(info)
            parts = original.split("/")
            name, folder = parts[-1], (parts[-2] if len(parts) >= 2 else "")
            match = NAME_RE.match(name)
            if not match:
                rows.append({"original_name": original, "status": "unparsed_name"})
                continue
            cam, stamp = match["cam"], f"{match['date']}_{match['time']}"
            rel = Path(cam) / f"{cam}_{stamp}.{match['ext'].lower()}"
            status = "ok" if (not folder or folder == cam) else "folder_mismatch"
            if (RAW_IMAGES / rel).exists():
                status = "duplicate_name"
            else:
                (RAW_IMAGES / rel).parent.mkdir(parents=True, exist_ok=True)
                (RAW_IMAGES / rel).write_bytes(archive.read(info))
            rows.append({"image_path": rel.as_posix(), "camera_id": cam, "timestamp_text": stamp,
                         "location_label": match["label"], "original_name": original,
                         "zip_size_bytes": info.file_size, "status": status})
    manifest = pd.DataFrame(rows)
    INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(INTERMEDIATE / "image_manifest.csv", index=False, encoding="utf-8-sig")
    print(manifest["status"].value_counts().to_dict())


# ---------------------------------------------------------------- inspect (image quality)
def measure_image(path):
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
        # Laplacian variance: low = blurry or flat (blank frame)
        lap = (-4 * grey[1:-1, 1:-1] + grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:])
        result["image_blurriness"] = float(lap.var())
        # small thumbnail to spot frozen frames
        thumb = Image.fromarray(grey.astype(np.uint8)).resize((32, 24))
        result["thumb"] = np.asarray(thumb, dtype=np.uint8).tobytes()
    except Exception as error:   # broken / missing file
        result["error"] = repr(error)[:200]
    return result


def build_index(manifest, workers):
    paths = [str(RAW_IMAGES / p) for p in manifest["image_path"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        measured = list(tqdm(pool.map(measure_image, paths, chunksize=64), total=len(paths), desc="inspect",
                             mininterval=10))
    index = pd.concat([manifest.reset_index(drop=True), pd.DataFrame(measured)], axis=1)
    index["file_size_bytes"] = [Path(p).stat().st_size if Path(p).exists() else pd.NA for p in paths]
    index["timestamp"] = pd.to_datetime(index["timestamp_text"], format="%Y%m%d_%H%M%S").dt.tz_localize(TZ)
    index["timestamp_source"] = "filename"
    index["camera_id"] = index["camera_id"].astype(str)
    index["image_id"] = index["camera_id"] + "_" + index["timestamp_text"]
    index = index.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)
    # frozen = same bytes as the previous image, or almost no pixel change (< 0.5 of 255)
    index["is_frozen"] = index["file_md5"].notna() & (index["file_md5"] == index.groupby("camera_id")["file_md5"].shift(1))
    thumbs = index["thumb"].apply(lambda b: np.frombuffer(b, np.uint8).astype(np.int16) if b else None)
    prev = thumbs.groupby(index["camera_id"]).shift(1)
    index["diff_from_prev"] = [float(np.abs(a - b).mean()) if a is not None and b is not None else np.nan
                               for a, b in zip(thumbs, prev)]
    index["is_frozen"] = index["is_frozen"] | (index["diff_from_prev"] < 0.5)
    index = index.drop(columns="thumb")
    index["minutes_since_prev"] = index.groupby("camera_id")["timestamp"].diff().dt.total_seconds() / 60
    return index


def camera_summary(index, cameras):
    g = index.groupby("camera_id")
    summary = pd.DataFrame({
        "images": g.size(), "first": g["timestamp"].min(), "last": g["timestamp"].max(),
        "days_covered": g["timestamp"].apply(lambda s: s.dt.date.nunique()),
        "median_interval_min": g["minutes_since_prev"].median().round(1),
        "gaps_over_30min": g["minutes_since_prev"].apply(lambda s: int((s > 30).sum())),
        "unreadable": g["is_readable"].apply(lambda s: int((~s).sum())),
        "frozen": g["is_frozen"].sum().astype(int),
        "median_brightness": g["image_brightness"].median().round(1)})
    cams = cameras.assign(camera_id=cameras["camera_id"].astype(str)).set_index("camera_id")
    summary = summary.join(cams[["location_en", "latitude", "longitude", "image_count"]], how="outer")
    summary["count_matches_metadata"] = summary["images"] == summary["image_count"]
    return summary.reset_index().rename(columns={"index": "camera_id"})


def write_report(index, summary, cameras, path):
    ts, hours = index["timestamp"], index["timestamp"].dt.hour
    by_day = index.groupby(ts.dt.strftime("%a %d %b"), sort=False).size()
    sizes = index.groupby(["image_width", "image_height"]).size().sort_values(ascending=False).head(5).to_dict()
    lines = [
        "# Dataset inspection report", "",
        "Generated by `python -m src.prepare_images inspect`. All numbers computed from the files.", "",
        "## Overview",
        f"- Images: **{len(index):,}** from **{index['camera_id'].nunique()}** camera folders",
        f"- Cameras in cctv_info.csv: **{len(cameras)}**; folders without metadata: "
        f"{sorted(set(index['camera_id']) - set(cameras['camera_id'].astype(str)))}",
        f"- Time range: **{ts.min():%a %d %b %Y %H:%M}** to **{ts.max():%a %d %b %Y %H:%M}** (Asia/Bangkok)",
        f"- Hours of day present: {hours.min()}:00 to {hours.max()}:59",
        f"- Median interval between images of one camera: **{index['minutes_since_prev'].median():.1f} min**",
        f"- Image sizes (w x h): {sizes}",
        "", "## Quality flags",
        f"- Unreadable files: {int((~index['is_readable']).sum())}",
        f"- Very small files (< 5 KB, likely blank): {int((index['file_size_bytes'].astype(float) < 5000).sum())}",
        f"- Frozen frames (identical to previous image): {int(index['is_frozen'].sum())}",
        f"- Gaps > 30 min inside a camera's series: {int((index['minutes_since_prev'] > 30).sum())}",
        f"- Cameras whose image count differs from cctv_info.csv: "
        f"{summary.loc[~summary['count_matches_metadata'], 'camera_id'].tolist()}",
        "", "## Images per day", "", "| Day | Images |", "|---|---|",
        *[f"| {day} | {n:,} |" for day, n in by_day.items()],
        "", "## Images per hour of day", "", "| Hour | Images |", "|---|---|",
        *[f"| {h:02d} | {n:,} |" for h, n in hours.value_counts().sort_index().items()],
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def inspect(limit=None, workers=2):
    manifest = pd.read_csv(INTERMEDIATE / "image_manifest.csv", dtype={"camera_id": str, "timestamp_text": str})
    manifest = manifest[manifest["status"] != "unparsed_name"].head(limit)
    cameras = pd.read_csv(CAMERA_INFO)
    index = build_index(manifest, workers)
    index.to_parquet(INTERMEDIATE / "image_index.parquet", index=False)
    out = OUTPUTS / "inspection"
    out.mkdir(parents=True, exist_ok=True)
    summary = camera_summary(index, cameras)
    summary.to_csv(out / "camera_summary.csv", index=False, encoding="utf-8-sig")
    write_report(index, summary, cameras, out / "report.md")
    print(f"image index: {len(index)} rows -> {out / 'report.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["download", "extract", "inspect"])
    parser.add_argument("--limit", type=int, default=None, help="test mode: only the first N images")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.step == "download":
        download()
    elif args.step == "extract":
        extract(args.limit)
    else:
        inspect(args.limit, args.workers)
