# Bangkok Traffic DNA — what shapes traffic at 100 Bangkok CCTV cameras

2190513 Data Science (ICE), 2026/1 — final project (Bangkok CCTV Image Analysis).

We turn **61,319 raw CCTV snapshots** (100 BMA cameras, Tue 25 – Mon 31 Aug 2026, 06:00–21:00, every ~10 min)
into a structured vehicle dataset with YOLO. We merge it with **three external sources** and analyse five
factors in an interactive Streamlit dashboard: time & location, weather, day of week, holidays and nearby
infrastructure.

| Component | Where |
|---|---|
| 1 · Data engineering | `src/extract_images.py` → `inspect_dataset.py` → `detect_vehicles.py` → `build_dataset.py` (cleaning, quality flags, merges with row-count checks, features, camera normalisation) |
| 2 · Data science | `src/analysis.py` (matched rain-vs-dry comparisons, Wilcoxon / Mann-Whitney tests, bootstrap CIs, k-means camera profiles, threshold robustness), `src/validate_yolo.py` |
| 3 · Visualisation | `app.py` + `views/` — Streamlit dashboard, 8 pages, global filters |
| 4 · Insights | dashboard page 6 (generated from `findings.json`), presentation |
| Web scraping / APIs (3 sources) | `src/collect_weather.py` (Open-Meteo API), `src/scrape_holidays.py` (Requests + BeautifulSoup), `src/collect_osm.py` (OpenStreetMap Overpass API) |

## Quick start (Windows, VS Code)

```powershell
# 1. Python 3.11+ — create a virtual environment in the project folder
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-pipeline.txt   # full pipeline; requirements.txt = dashboard only

# 2a. Just open the dashboard (if data/processed/ is already included)
streamlit run app.py

# 2b. Or rebuild everything from the raw data
python -m src.run_all --test     # 500-image smoke test (~2 min)
python -m src.run_all            # full run (~1.5 h on CPU for YOLO; much faster with an NVIDIA GPU)
streamlit run app.py
```

On macOS/Linux use `source .venv/bin/activate`. For GPU: install the CUDA build of PyTorch from
https://pytorch.org before `pip install -r requirements-pipeline.txt`. `detect_vehicles.py` uses the GPU automatically.

## Pipeline

```
Google Drive zip ─► extract_images ─► inspect_dataset ─► detect_vehicles (YOLO11s) ─┐
cctv_info.csv ───────────────────────────────────────────────────────────────────────┤
Open-Meteo API ─► collect_weather ───────────────────────────────────────────────────┼─► build_dataset ─► analysis ─► Streamlit
officeholidays.com ─► scrape_holidays ───────────────────────────────────────────────┤
Overpass API ─► collect_osm ─────────────────────────────────────────────────────────┘
```

| Stage | Command | Output |
|---|---|---|
| download | `python -m src.download_data` | `data/raw/cctv_images.zip`, `data/raw/metadata/cctv_info.csv` |
| extract | `python -m src.extract_images --zip data/raw/cctv_images.zip` | `data/raw/images/<camera>/<camera>_<YYYYMMDD_HHMMSS>.jpg`, `data/intermediate/image_manifest.csv` |
| inspect | `python -m src.inspect_dataset` | `data/intermediate/image_index.parquet`, `outputs/inspection/report.md` |
| weather | `python -m src.collect_weather` | `data/external/weather/` (cached API response + hourly table) |
| holidays | `python -m src.scrape_holidays` | `data/external/holidays/holidays.csv`, `coverage.txt` |
| osm | `python -m src.collect_osm [--radius 500]` | `data/external/osm/pois.csv`, `camera_poi_counts.csv` |
| detect | `python -m src.detect_vehicles` (resumable; `--limit N` test mode) | `data/intermediate/detections.parquet` |
| validate | `python -m src.validate_yolo` | `outputs/validation/` |
| build | `python -m src.build_dataset` | `data/processed/traffic_dataset.parquet`, `cameras.csv`, `outputs/validation/merge_report.md` |
| analysis | `python -m src.analysis` | `data/processed/analysis/*.csv`, `findings.json` |
| schema | `python -m src.write_schema_doc` | `docs/schema.md` |

Every stage caches its output. If YOLO is interrupted, re-running continues from the last saved chunk
of 500 images. Settings (paths, model, thresholds, radius) live in `config.yaml`.

## Key decisions

- **File names, not OCR, give the timestamps.** Every file is named `<camera>_<label>_<YYYYMMDD_HHMMSS>`.
  Overlay clocks are not reliable: one camera's overlay shows *01 Feb 1970*.
- **Nothing is deleted.** Bad images are flagged: `blank` (504 white frames, network-wide 07:15–08:45),
  `frozen` (550, near-identical to the previous frame), `no_signal` (33 test-pattern frames). Their vehicle counts
  stay **NA, never 0**.
- **YOLO11s, 416 px, confidence 0.07.** It was chosen by timing and by checking against reference counts on
  40 stratified images. At the default 0.25 threshold YOLO found only 29% of vehicles; at 0.07 it finds ~71%,
  with rank correlation 0.81. Counts at 0.05 / 0.10 / 0.25 are also stored, and the headline results are
  re-computed with each (`robustness_thresholds.csv`).
- **Camera normalisation.** `relative_density` = image count ÷ the camera's median daytime count, so a
  narrow side-street camera and a wide junction camera can be compared.
- **Fair weather comparison.** Rainy vs dry images are compared inside the same camera × hour × weekday/weekend
  cell. Drizzle (0.1–0.5 mm/h) is left out of those tests.
- **Holidays.** The scraped calendar shows no holiday in 25–31 Aug 2026. The dashboard reports this instead
  of inventing a comparison.

## Data sources

| Source | Access | Notes |
|---|---|---|
| BMA CCTV images + `cctv_info.csv` | Course Google Drive (`src/download_data.py`) | 100 cameras, coordinates included |
| Open-Meteo Historical Weather API | REST/JSON, one multi-location request | free, non-commercial use, attribution: open-meteo.com |
| officeholidays.com Thailand 2026 | HTML scraping with BeautifulSoup | Bank of Thailand calendar endpoint was in maintenance on 4 Dec 2026 |
| OpenStreetMap (Overpass API) | Overpass QL, CSV output | © OpenStreetMap contributors, ODbL |

In our build environment, direct requests to Open-Meteo and Overpass were blocked or rate-limited. The cached
responses were fetched with the *identical* request through a browser and checked with SHA-256 before being
saved to the cache paths. The scripts make the same requests themselves when no cache exists.

## Repository layout

```
app.py                    dashboard entry (navigation)
views/                    dashboard pages 0–7
utils/                    data loading, chart styling, sidebar filters
src/                      pipeline stages (see table)
config.yaml               all settings
data/raw/metadata/        cctv_info.csv
data/external/            cached weather / holidays / OSM
data/processed/           final dataset + analysis tables
outputs/                  inspection report, validation, logs
docs/                     schema.md, presentation material
tests/                    pytest: pipeline unit tests + dashboard smoke test
```

## Tests

```powershell
python -m pytest -q
```

## Limitations

The data covers one week in the rainy season, so each weekday appears once. Snapshots measure visible vehicles,
not speed or flow. The detector misses many motorcycles and vehicles in dense queues. Weather comes from a
~9 km grid (9 cells for 100 cameras). OSM is incomplete. All results are correlations.

## Generative AI disclosure

We used Claude (Anthropic) to write and debug the pipeline and dashboard code, to design the statistical
comparisons and to draft documentation. All data are real downloads, and every number is computed by the code
in `src/`. The 40 YOLO reference counts were made by AI-assisted visual inspection, not by a human annotator.
The group reviewed the work and is responsible for the conclusions.
