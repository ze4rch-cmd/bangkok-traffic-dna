"""Stage -1: download the course dataset (cctv_images.zip + cctv_info.csv) from Google Drive.

Source: the folder linked in the project PDF
https://drive.google.com/drive/folders/1k2-KxXe4wbDmFGcGXI-pK7TdSXjBHTni  (1.6 GB zip)

Usage:  python -m src.download_data
"""
from __future__ import annotations

import gdown

from src.common import PROJECT_ROOT, load_config

FILES = {  # file ids inside the course folder (listed with gdown on 4 Dec 2026)
    "cctv_info.csv": "1VSCzWeNOV7ds_d9BNJ9i20_9JzyncL2F",
    "cctv_images.zip": "1mHP-N0qtbBy5IxhjZVovP_8g1Hw2H7dO",
}


def main() -> None:
    config = load_config()
    targets = {"cctv_info.csv": config["paths"]["raw_metadata"] / "cctv_info.csv",
               "cctv_images.zip": PROJECT_ROOT / "data" / "raw" / "cctv_images.zip"}
    for name, file_id in FILES.items():
        target = targets[name]
        if target.exists():
            print(f"already have {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=file_id, output=str(target), quiet=False)


if __name__ == "__main__":
    main()
