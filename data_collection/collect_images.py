# everything about the CCTV images: download, extract, quality check, YOLO counting
#   python data_collection/collect_images.py download
#   python data_collection/collect_images.py extract   [--limit 500]
#   python data_collection/collect_images.py inspect   [--limit 500]
#   python data_collection/collect_images.py detect    [--limit 200]   (can resume)
#   python data_collection/collect_images.py combine
#   python data_collection/collect_images.py validate
#   python data_collection/collect_images.py examples
import argparse
import hashlib
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "raw" / "images"
ZIP_FILE = ROOT / "data" / "raw" / "cctv_images.zip"
CAMS_FILE = ROOT / "data" / "raw" / "metadata" / "cctv_info.csv"
MID = ROOT / "data" / "intermediate"
CHUNKS = MID / "detections"
REPORTS = ROOT / "data" / "reports"
PICS = ROOT / "streamlit_app" / "pictures"
TZ = "Asia/Bangkok"

# yolo settings
MODEL = "yolo11s.pt"
CONF = 0.07                  # main threshold (picked with the 40 check images)
EXTRA = [0.05, 0.10, 0.25]   # also saved, to check results don't depend on CONF
SIZE = 416
BATCH = 16
VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}   # coco class ids
LOWEST = min([CONF, *EXTRA])

DRIVE = {CAMS_FILE: "1VSCzWeNOV7ds_d9BNJ9i20_9JzyncL2F", ZIP_FILE: "1mHP-N0qtbBy5IxhjZVovP_8g1Hw2H7dO"}
# file names look like 1028_แยกสะพานแดง_แยกสะพานแดง_20260825_061012.jpg
NAME_RE = re.compile(r"^(?P<cam>\d+)_(?P<label>.*)_(?P<date>20\d{6})_(?P<time>\d{6})\.(?P<ext>jpe?g|png)$", re.I)


# ===== download + extract =====
def download():
    import gdown
    for where, fid in DRIVE.items():
        if where.exists():
            print("already have", where)
            continue
        where.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=fid, output=str(where), quiet=False)


def fix_name(info):
    # thai names come out as cp437 garbage unless the utf-8 flag is set
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename


def extract(limit=None):
    # saves as data/raw/images/<camera>/<camera>_<YYYYMMDD_HHMMSS>.jpg
    rows = []
    with zipfile.ZipFile(ZIP_FILE) as z:
        stuff = [i for i in z.infolist() if not i.is_dir()][:limit]
        for info in tqdm(stuff, desc="extract", mininterval=5):
            og = fix_name(info)
            bits = og.split("/")
            name, folder = bits[-1], (bits[-2] if len(bits) >= 2 else "")
            m = NAME_RE.match(name)
            if not m:
                rows.append({"original_name": og, "status": "unparsed_name"})
                continue
            cam, stamp = m["cam"], f"{m['date']}_{m['time']}"
            rel = Path(cam) / f"{cam}_{stamp}.{m['ext'].lower()}"
            status = "ok" if (not folder or folder == cam) else "folder_mismatch"
            if (IMAGES / rel).exists():
                status = "duplicate_name"
            else:
                (IMAGES / rel).parent.mkdir(parents=True, exist_ok=True)
                (IMAGES / rel).write_bytes(z.read(info))
            rows.append({"image_path": rel.as_posix(), "camera_id": cam, "timestamp_text": stamp,
                         "location_label": m["label"], "original_name": og,
                         "zip_size_bytes": info.file_size, "status": status})
    thing = pd.DataFrame(rows)
    MID.mkdir(parents=True, exist_ok=True)
    thing.to_csv(MID / "image_manifest.csv", index=False, encoding="utf-8-sig")
    print(thing["status"].value_counts().to_dict())


# ===== inspect (image quality) =====
def measure(path):
    res = {"file_md5": None, "is_readable": False, "image_width": None, "image_height": None,
           "image_brightness": np.nan, "image_blurriness": np.nan, "thumb": None}
    try:
        raw = Path(path).read_bytes()
        res["file_md5"] = hashlib.md5(raw).hexdigest()
        with Image.open(path) as img:
            img.load()
            res["image_width"], res["image_height"] = img.size
            g = np.asarray(img.convert("L").resize((320, 180)), dtype=np.float32)
        res["is_readable"] = True
        res["image_brightness"] = float(g.mean())
        # laplacian variance, low = blurry or blank
        lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
        res["image_blurriness"] = float(lap.var())
        small = Image.fromarray(g.astype(np.uint8)).resize((32, 24))
        res["thumb"] = np.asarray(small, dtype=np.uint8).tobytes()   # tiny copy to find frozen frames
    except Exception as e:
        res["error"] = repr(e)[:200]
    return res


def build_index(manifest, workers):
    paths = [str(IMAGES / p) for p in manifest["image_path"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        got = list(tqdm(pool.map(measure, paths, chunksize=64), total=len(paths), desc="inspect", mininterval=10))
    idx = pd.concat([manifest.reset_index(drop=True), pd.DataFrame(got)], axis=1)
    idx["file_size_bytes"] = [Path(p).stat().st_size if Path(p).exists() else pd.NA for p in paths]
    idx["timestamp"] = pd.to_datetime(idx["timestamp_text"], format="%Y%m%d_%H%M%S").dt.tz_localize(TZ)
    idx["timestamp_source"] = "filename"
    idx["camera_id"] = idx["camera_id"].astype(str)
    idx["image_id"] = idx["camera_id"] + "_" + idx["timestamp_text"]
    idx = idx.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)
    # frozen = same file as last time, or barely any pixel change (< 0.5 of 255)
    idx["is_frozen"] = idx["file_md5"].notna() & (idx["file_md5"] == idx.groupby("camera_id")["file_md5"].shift(1))
    th = idx["thumb"].apply(lambda b: np.frombuffer(b, np.uint8).astype(np.int16) if b else None)
    prev = th.groupby(idx["camera_id"]).shift(1)
    idx["diff_from_prev"] = [float(np.abs(a - b).mean()) if a is not None and b is not None else np.nan
                             for a, b in zip(th, prev)]
    idx["is_frozen"] = idx["is_frozen"] | (idx["diff_from_prev"] < 0.5)
    idx = idx.drop(columns="thumb")
    idx["minutes_since_prev"] = idx.groupby("camera_id")["timestamp"].diff().dt.total_seconds() / 60
    return idx


def camera_summary(idx, cams):
    g = idx.groupby("camera_id")
    temp = pd.DataFrame({
        "images": g.size(), "first": g["timestamp"].min(), "last": g["timestamp"].max(),
        "days_covered": g["timestamp"].apply(lambda s: s.dt.date.nunique()),
        "median_interval_min": g["minutes_since_prev"].median().round(1),
        "gaps_over_30min": g["minutes_since_prev"].apply(lambda s: int((s > 30).sum())),
        "unreadable": g["is_readable"].apply(lambda s: int((~s).sum())),
        "frozen": g["is_frozen"].sum().astype(int),
        "median_brightness": g["image_brightness"].median().round(1)})
    c = cams.assign(camera_id=cams["camera_id"].astype(str)).set_index("camera_id")
    temp = temp.join(c[["location_en", "latitude", "longitude", "image_count"]], how="outer")
    temp["count_matches_metadata"] = temp["images"] == temp["image_count"]
    return temp.reset_index().rename(columns={"index": "camera_id"})


def write_report(idx, summ, cams, path):
    ts, hrs = idx["timestamp"], idx["timestamp"].dt.hour
    per_day = idx.groupby(ts.dt.strftime("%a %d %b"), sort=False).size()
    sizes = idx.groupby(["image_width", "image_height"]).size().sort_values(ascending=False).head(5).to_dict()
    lines = [
        "# Dataset inspection report", "",
        "Generated by `python data_collection/collect_images.py inspect`. All numbers computed from the files.", "",
        "## Overview",
        f"- Images: **{len(idx):,}** from **{idx['camera_id'].nunique()}** camera folders",
        f"- Cameras in cctv_info.csv: **{len(cams)}**; folders without metadata: "
        f"{sorted(set(idx['camera_id']) - set(cams['camera_id'].astype(str)))}",
        f"- Time range: **{ts.min():%a %d %b %Y %H:%M}** to **{ts.max():%a %d %b %Y %H:%M}** (Asia/Bangkok)",
        f"- Hours of day present: {hrs.min()}:00 to {hrs.max()}:59",
        f"- Median interval between images of one camera: **{idx['minutes_since_prev'].median():.1f} min**",
        f"- Image sizes (w x h): {sizes}",
        "", "## Quality flags",
        f"- Unreadable files: {int((~idx['is_readable']).sum())}",
        f"- Very small files (< 5 KB, likely blank): {int((idx['file_size_bytes'].astype(float) < 5000).sum())}",
        f"- Frozen frames (identical to previous image): {int(idx['is_frozen'].sum())}",
        f"- Gaps > 30 min inside a camera's series: {int((idx['minutes_since_prev'] > 30).sum())}",
        f"- Cameras whose image count differs from cctv_info.csv: "
        f"{summ.loc[~summ['count_matches_metadata'], 'camera_id'].tolist()}",
        "", "## Images per day", "", "| Day | Images |", "|---|---|",
        *[f"| {d} | {n:,} |" for d, n in per_day.items()],
        "", "## Images per hour of day", "", "| Hour | Images |", "|---|---|",
        *[f"| {h:02d} | {n:,} |" for h, n in hrs.value_counts().sort_index().items()],
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def inspect(limit=None, workers=2):
    mani = pd.read_csv(MID / "image_manifest.csv", dtype={"camera_id": str, "timestamp_text": str})
    mani = mani[mani["status"] != "unparsed_name"].head(limit)
    cams = pd.read_csv(CAMS_FILE)
    idx = build_index(mani, workers)
    idx.to_parquet(MID / "image_index.parquet", index=False)
    out = REPORTS / "inspection"
    out.mkdir(parents=True, exist_ok=True)
    summ = camera_summary(idx, cams)
    summ.to_csv(out / "camera_summary.csv", index=False, encoding="utf-8-sig")
    write_report(idx, summ, cams, out / "report.md")
    print(f"image index: {len(idx)} rows -> {out / 'report.md'}")


# ===== YOLO =====
def load_yolo():
    from ultralytics import YOLO
    return YOLO(MODEL)


def predict(model, files, conf=LOWEST):
    return model.predict(files, imgsz=SIZE, conf=conf, classes=list(VEHICLES), verbose=False)


def count_result(result, min_conf=0.0):
    tally = {f"{v}_count": 0 for v in VEHICLES.values()}
    confs = []
    for cls, c in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        v = VEHICLES.get(int(cls))
        if v and c >= min_conf:
            tally[f"{v}_count"] += 1
            confs.append(c)
    tally["total_vehicles"] = sum(tally.values())
    tally["mean_confidence"] = sum(confs) / len(confs) if confs else None
    return tally


def all_counts(result):
    # main count + extra columns for the other thresholds (like total_vehicles_c25)
    row = count_result(result, CONF)
    for t in EXTRA:
        temp = count_result(result, t)
        row[f"total_vehicles_c{int(t * 100):02d}"] = temp["total_vehicles"]
        row[f"motorcycle_count_c{int(t * 100):02d}"] = temp["motorcycle_count"]
    return row


def detect(limit=None, chunk=500):
    # broken images get detection_status = failed and NA counts (never 0)
    CHUNKS.mkdir(parents=True, exist_ok=True)
    mani = pd.read_csv(MID / "image_manifest.csv", dtype=str)
    todo = mani.loc[mani["status"] != "unparsed_name", "image_path"].tolist()[:limit]
    done = set()
    for part in CHUNKS.glob("part_*.parquet"):
        done.update(pd.read_parquet(part, columns=["image_path"])["image_path"])
    todo = [p for p in todo if p not in done]
    print(f"{len(done)} images already done, {len(todo)} to go")
    if not todo:
        return
    model = load_yolo()
    n = len(list(CHUNKS.glob("part_*.parquet")))
    t0 = time.time()
    for start in range(0, len(todo), chunk):
        these = todo[start: start + chunk]
        rows = []
        for i in range(0, len(these), BATCH):
            group = these[i: i + BATCH]
            files = [str(IMAGES / p) for p in group]
            try:
                for rel, res in zip(group, predict(model, files)):
                    rows.append({"image_path": rel, "detection_status": "ok", **all_counts(res)})
            except Exception:
                # one bad file shouldn't kill the whole batch, so retry one by one
                for rel, f in zip(group, files):
                    try:
                        rows.append({"image_path": rel, "detection_status": "ok", **all_counts(predict(model, f)[0])})
                    except Exception as e:
                        rows.append({"image_path": rel, "detection_status": "failed", "error": repr(e)[:200]})
        pog = pd.DataFrame(rows)
        for col in ["car_count", "motorcycle_count", "bus_count", "truck_count", "total_vehicles"]:
            pog[col] = pog.get(col, pd.Series(dtype="Int64")).astype("Int64")
        pog["model_name"], pog["image_size"], pog["confidence_threshold"] = MODEL, SIZE, CONF
        pog.to_parquet(CHUNKS / f"part_{n:04d}.parquet", index=False)   # saved chunk = can resume
        n += 1
        finished = start + len(these)
        speed = finished / (time.time() - t0)
        print(f"{finished}/{len(todo)} images, {speed:.1f} img/s, ~{(len(todo) - finished) / speed / 60:.0f} min left")
    combine()


def combine():
    parts = sorted(CHUNKS.glob("part_*.parquet"))
    thing = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).drop_duplicates("image_path", keep="last")
    thing.to_parquet(MID / "detections.parquet", index=False)
    print(f"combined {len(parts)} chunks: {len(thing)} rows, {thing['detection_status'].value_counts().to_dict()}")


# ===== check YOLO against 40 reference counts =====
# note: reference_counts.csv was counted by looking with Claude (AI), not by a human
def sum_up(g):
    ref, ref_moto = g["reference_total"].sum(), g["reference_motorcycle"].sum()
    return pd.Series({
        "images": len(g), "MAE (vehicles)": round(g["abs_error"].mean(), 2),
        "mean error (bias)": round(g["error"].mean(), 2),
        "YOLO / reference total": round(g["yolo_total"].sum() / ref, 2) if ref else np.nan,
        "motorcycles found / reference": round(g["yolo_motorcycle"].sum() / ref_moto, 2) if ref_moto else np.nan,
        "rank correlation": round(g["yolo_total"].corr(g["reference_total"], method="spearman"), 2)
        if len(g) > 3 else np.nan})


def validate():
    val_dir = REPORTS / "validation"
    sample = pd.read_csv(val_dir / "validation_sample.csv")
    ref = pd.read_csv(val_dir / "reference_counts.csv")
    (val_dir / "annotated").mkdir(exist_ok=True)
    model = load_yolo()
    files = [str(IMAGES / p) for p in sample["image_path"]]
    results = []
    for i in range(0, len(files), BATCH):   # same batches as the real run
        results += predict(model, files[i: i + BATCH])
    rows, sens = [], []
    for r, res in zip(sample.itertuples(), results):
        c = count_result(res, CONF)
        for t in sorted({CONF, *EXTRA}):
            sens.append({"sample_no": r.sample_no, "threshold": t, "yolo_total": count_result(res, t)["total_vehicles"]})
        res.boxes = res.boxes[res.boxes.conf >= CONF]
        res.save(filename=str(val_dir / "annotated" / f"{r.sample_no:02d}.jpg"))
        rows.append({"sample_no": r.sample_no, "image_id": r.image_id, "light_condition": r.light_condition,
                     "is_raining": r.is_raining, "yolo_total": c["total_vehicles"], "yolo_motorcycle": c["motorcycle_count"]})
    val = pd.DataFrame(rows).merge(ref, on="sample_no")
    val["error"] = val["yolo_total"] - val["reference_total"]
    val["abs_error"] = val["error"].abs()
    val["moto_error"] = val["yolo_motorcycle"] - val["reference_motorcycle"]
    val.to_csv(val_dir / "yolo_validation.csv", index=False)

    groups = [("all", val)] + [(f"light: {k}", g) for k, g in val.groupby("light_condition")] + \
             [(f"rain: {k}", g) for k, g in val.groupby("is_raining")] + \
             [(f"scene: {k}", g) for k, g in val.groupby("scene_density")]
    summ = pd.DataFrame({name: sum_up(g) for name, g in groups}).T.reset_index(names="group")
    summ.to_csv(val_dir / "yolo_validation_summary.csv", index=False)
    print(summ.to_string(index=False))

    sens = pd.DataFrame(sens).merge(ref[["sample_no", "reference_total"]], on="sample_no")
    tab = sens.groupby("threshold").apply(lambda g: pd.Series({
        "found / reference": round(g["yolo_total"].sum() / g["reference_total"].sum(), 2),
        "MAE": round((g["yolo_total"] - g["reference_total"]).abs().mean(), 2),
        "images over-counted": int((g["yolo_total"] > g["reference_total"]).sum()),
        "rank correlation": round(g["yolo_total"].corr(g["reference_total"], method="spearman"), 2)}),
        include_groups=False).reset_index()
    tab.to_csv(val_dir / "threshold_sensitivity.csv", index=False)
    print(tab.to_string(index=False))


def examples():
    # 1 clear daytime picture per camera (closest to Wed 26 Aug 10:00) for the website
    idx = pd.read_parquet(MID / "image_index.parquet")
    idx = idx[(~idx["is_frozen"]) & (idx["image_width"] >= 300) & (idx["image_brightness"] < 250)]
    idx = idx[idx["timestamp"].dt.hour.between(9, 15)].copy()
    idx["gap"] = (idx["timestamp"] - pd.Timestamp("2026-08-26 10:00", tz=TZ)).abs()
    picks = idx.sort_values("gap").drop_duplicates("camera_id")
    PICS.mkdir(parents=True, exist_ok=True)
    model = load_yolo()
    for r in picks.itertuples():
        res = predict(model, str(IMAGES / r.image_path), conf=CONF)[0]
        res.save(filename=str(PICS / f"{r.camera_id}.jpg"), conf=False, font_size=8, line_width=1)
    print(f"saved {len(picks)} pictures to {PICS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["download", "extract", "inspect", "detect", "combine", "validate", "examples"])
    ap.add_argument("--limit", type=int, default=None, help="test mode: only the first N images")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.step == "download":
        download()
    elif args.step == "extract":
        extract(args.limit)
    elif args.step == "inspect":
        inspect(args.limit, args.workers)
    elif args.step == "detect":
        detect(args.limit)
    elif args.step == "combine":
        combine()
    elif args.step == "validate":
        validate()
    else:
        examples()
