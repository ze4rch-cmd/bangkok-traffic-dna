"""Stage 0: extract cctv_images.zip into short, standard filenames.

The zip stores Thai filenames such as
    1028/1028_แยกสะพานแดง_แยกสะพานแดง_20260825_061012.jpg
which many unzip tools mangle and which can exceed path limits (Windows: 260 chars).
We extract every image to   data/raw/images/<camera_id>/<camera_id>_<YYYYMMDD_HHMMSS>.jpg
and record the original name in data/intermediate/image_manifest.csv.

Usage:  python -m src.extract_images --zip path/to/cctv_images.zip
        python -m src.extract_images --zip path/to/cctv_images.zip --limit 500   (test mode)
"""
from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

import pandas as pd

from src.common import get_logger, load_config, progress

NAME_RE = re.compile(r"^(?P<cam>\d+)_(?P<label>.*)_(?P<date>20\d{6})_(?P<time>\d{6})\.(?P<ext>jpe?g|png)$", re.I)


def decode_name(info: zipfile.ZipInfo) -> str:
    """Zip entries without the UTF-8 flag are decoded as cp437 by Python; undo that."""
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CCTV zip to standard filenames")
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None, help="test mode: extract only N images")
    args = parser.parse_args()

    config = load_config()
    out_dir = config["paths"]["raw_cctv"]
    manifest_path = config["paths"]["intermediate"] / "image_manifest.csv"
    log = get_logger("extract", config["paths"]["outputs"] / "logs" / "extract.log")

    rows = []
    with zipfile.ZipFile(args.zip) as archive:
        entries = [i for i in archive.infolist() if not i.is_dir()]
        if args.limit:
            entries = entries[: args.limit]
        for info in progress(entries, desc="extract", unit="img", mininterval=5):
            original = decode_name(info)
            parts = original.split("/")
            name, folder = parts[-1], (parts[-2] if len(parts) >= 2 else "")
            match = NAME_RE.match(name)
            if not match:
                rows.append({"original_name": original, "status": "unparsed_name"})
                continue
            cam = match["cam"]
            stamp = f"{match['date']}_{match['time']}"
            rel = Path(cam) / f"{cam}_{stamp}.{match['ext'].lower()}"
            target = out_dir / rel
            status = "ok" if (not folder or folder == cam) else "folder_mismatch"
            if target.exists():
                status = "duplicate_name"          # same camera + same second twice
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(info))
            rows.append({
                "image_path": rel.as_posix(), "camera_id": cam, "timestamp_text": stamp,
                "location_label": match["label"], "original_name": original,
                "zip_size_bytes": info.file_size, "status": status,
            })

    manifest = pd.DataFrame(rows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    log.info("entries=%d  status counts: %s", len(manifest), manifest["status"].value_counts().to_dict())
    log.info("manifest -> %s", manifest_path)


if __name__ == "__main__":
    main()
