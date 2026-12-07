# Shared folders and settings used by every script.
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# folders
RAW_IMAGES = ROOT / "data" / "raw" / "images"          # extracted CCTV images
CAMERA_INFO = ROOT / "data" / "raw" / "metadata" / "cctv_info.csv"
IMPORT_DIR = ROOT / "data_import"                       # weather / holiday / OSM files
INTERMEDIATE = ROOT / "data" / "intermediate"           # image index + YOLO counts
PROCESSED = ROOT / "data" / "processed"                 # final dataset
ANALYSIS = PROCESSED / "analysis"                       # analysis tables + findings.json
OUTPUTS = ROOT / "outputs"
VALIDATION = OUTPUTS / "validation"

TZ = "Asia/Bangkok"

# YOLO settings
YOLO_MODEL = "yolo11s.pt"
CONFIDENCE = 0.07                       # main threshold, chosen on 40 validation images
EXTRA_THRESHOLDS = [0.05, 0.10, 0.25]   # also saved for sensitivity checks
IMAGE_SIZE = 416                        # images are 352x288
BATCH_SIZE = 16
CLASS_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}   # COCO class ids

# weather classes (mm of rain per hour)
DRIZZLE_MM = 0.1    # 0.1-0.5 = drizzle, left out of rain-vs-dry tests
RAIN_MM = 0.5       # >= 0.5 counts as raining
HEAVY_RAIN_MM = 7.6

# OpenStreetMap
OSM_RADIUS_M = 500
CATEGORIES = ["school", "university", "mall", "office", "hospital", "station", "market", "nightlife"]
