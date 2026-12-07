"""Run the whole pipeline in order. Every stage caches its output, so re-running is cheap.

Usage:
  python -m src.run_all                 # everything (YOLO on 61k images: ~1.5 h CPU, minutes on GPU)
  python -m src.run_all --test          # quick test: first 500 images only
  python -m src.run_all --from build    # start at a later stage (download extract inspect weather
                                        #   holidays osm detect validate build analysis schema)
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from src.common import PROJECT_ROOT

STAGES = [
    ("download", ["src.download_data"]),
    ("extract", ["src.extract_images", "--zip", str(PROJECT_ROOT / "data" / "raw" / "cctv_images.zip")]),
    ("inspect", ["src.inspect_dataset"]),
    ("weather", ["src.collect_weather"]),
    ("holidays", ["src.scrape_holidays"]),
    ("osm", ["src.collect_osm"]),
    ("detect", ["src.detect_vehicles"]),
    ("validate", ["src.validate_yolo"]),
    ("build", ["src.build_dataset"]),
    ("analysis", ["src.analysis"]),
    ("schema", ["src.write_schema_doc"]),
]
TEST_LIMITS = {"extract": ["--limit", "500"], "inspect": ["--limit", "500"], "detect": ["--limit", "500"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Bangkok Traffic DNA pipeline")
    parser.add_argument("--test", action="store_true", help="small test run (500 images)")
    parser.add_argument("--from", dest="start", default="download", choices=[s for s, _ in STAGES])
    args = parser.parse_args()
    names = [s for s, _ in STAGES]
    for name, cmd in STAGES[names.index(args.start):]:
        extra = TEST_LIMITS.get(name, []) if args.test else []
        print(f"\n=== {name} ===", flush=True)
        result = subprocess.run([sys.executable, "-m", *cmd, *extra], cwd=PROJECT_ROOT)
        if result.returncode != 0:
            sys.exit(f"stage '{name}' failed (exit {result.returncode}); fix it and re-run with --from {name}")
    if not args.test:
        subprocess.run([sys.executable, "-m", "src.detect_vehicles", "--combine"], cwd=PROJECT_ROOT)
    print("\nDone. Start the dashboard with:  streamlit run app.py")


if __name__ == "__main__":
    main()
