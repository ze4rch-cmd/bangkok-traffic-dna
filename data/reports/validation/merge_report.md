# Merge and cleaning report

- **image index**: 61,319 rows
- **+ detections**: 61,319 rows (before 61,319)
- cameras with coordinates outside Bangkok: []
- **+ camera metadata**: 61,319 rows (before 61,319)
- **+ weather**: 61,319 rows (before 61,319)
  - images without weather match: 0
- **+ holidays**: 61,319 rows (before 61,319)
  - images on a holiday: 0
- **+ OSM counts**: 61,319 rows (before 61,319)

## Quality flags

| flag | images |
|---|---|
| ok | 60,232 |
| frozen | 550 |
| blank | 504 |
| no_signal | 33 |

- detection status: {'ok': 61319}
- usable images: 60,232 of 61,319
- output: `data/processed/traffic_dataset.parquet`  (102 columns)