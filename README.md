# Bangkok Traffic DNA — where should you open your business?

2190513 Data Science (ICE), 2026/1, final project (Bangkok CCTV Image Analysis).

We turned **61,319 CCTV snapshots** (100 BMA cameras, Tue 25 to Mon 31 Aug 2026, 06:00–21:00) into vehicle
counts with YOLO, added **weather** (Open-Meteo API), **Thai holidays** (web scraping) and **nearby places**
(OpenStreetMap API), and built a **business location model**. For a type of business (coffee shop, restaurant,
convenience store, pharmacy, street food, stationery, bar) it ranks the 100 camera spots by:

- **traffic**: predicted vehicles passing (busier = more possible customers)
- **opening hours**: the busiest block of hours at that spot
- **nearby places**: schools, offices, stations, hospitals, malls, markets... within 500 m

Live website: https://bangkok-traffic-dna.streamlit.app

## Folders

```
app.py              start the website:  streamlit run app.py
data_collection/    1. get + clean the data
    collect_images.py   download, extract, quality check, YOLO counting
    import_data.py      weather API, holiday scraping, OpenStreetMap API (+ the files it saves, next to it)
    clean_data.py       merge everything into one table
model_training/     2. analysis + the business model
    analysis.py         the 5 factors (time, weather, day of week, holidays, surroundings) + combined
    business_model.py   traffic prediction model + location scores per business
streamlit_app/      3. the website
    app.py              menu
    all_pages.py        the 9 pages
    tools.py            loading data, chart style, filters
    pictures/           one YOLO example picture per camera
data/               raw/ (images, cctv_info.csv), intermediate/, processed/ (final table, analysis, model), reports/
docs/               schema.md, architecture diagram
tests/              python -m pytest -q
```

## Run it (Windows, VS Code)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt            # website only
streamlit run app.py
```

To rebuild everything from the raw data use `pip install -r requirements-pipeline.txt`, then run in order:

| Step | Command | Makes |
|---|---|---|
| 1 | `python data_collection/collect_images.py download` | `data/raw/cctv_images.zip`, `cctv_info.csv` |
| 2 | `python data_collection/collect_images.py extract` | `data/raw/images/...` |
| 3 | `python data_collection/collect_images.py inspect` | `data/intermediate/image_index.parquet`, `data/reports/inspection/` |
| 4 | `python data_collection/import_data.py` | weather / holiday / OSM files in `data_collection/` |
| 5 | `python data_collection/collect_images.py detect` | `data/intermediate/detections.parquet` (~1.5 h on CPU, can resume) |
| 6 | `python data_collection/collect_images.py validate` | `data/reports/validation/` |
| 7 | `python data_collection/collect_images.py examples` | `streamlit_app/pictures/` |
| 8 | `python data_collection/clean_data.py` | `data/processed/traffic_dataset.parquet`, `cameras.csv` |
| 9 | `python model_training/analysis.py` | `data/processed/analysis/` |
| 10 | `python model_training/business_model.py` | `data/processed/model/` |

Add `--limit 500` to steps 2, 3 and 5 for a quick test.

## The business model

A gradient-boosting regressor (scikit-learn) predicts vehicles per snapshot from hour, day, rain, temperature
and what is near the camera. Tests: random 20% of images R² 0.62 (error 3.6 vehicles vs 6.2 for guessing the
average); a whole unseen day R² 0.56; unseen camera spots R² ≈ 0. So it is good at the hourly pattern of
the 100 known spots, but cannot predict a brand-new street, and it only ranks those 100 spots.
Score = traffic part + nearby-places part (you choose the balance on the website).
Vehicles passing are not the same as customers walking in: use it as a first filter.

## Key decisions

- Timestamps come from file names (one camera's on-screen clock says 1970).
- Nothing is deleted: 504 blank, 550 frozen and 33 test-pattern frames are flagged and their counts stay NA, not 0.
- YOLO11s at confidence 0.07 (the default 0.25 found only 29% of vehicles in our 40-image check; 0.07 finds ~71%).
- `relative_density` = count ÷ that camera's normal count, so different camera views can be compared.
- Rain vs dry is compared inside the same camera, hour and weekday/weekend.
- No holiday falls in the CCTV week, so the holiday effect is reported as not measurable.

## Limitations

One week in the rainy season; snapshots show visible vehicles, not speed or people; YOLO misses many motorcycles;
weather is on a ~9 km grid; OpenStreetMap is incomplete; everything is correlation, not cause.

## Generative AI disclosure

We used Claude (Anthropic) to write and debug the code, design the statistics and the business model, and draft
documentation. All data are real downloads and every number is computed by the code here. The 40 YOLO reference
counts came from AI-assisted inspection, not a human annotator. The group reviewed the work and owns the conclusions.
