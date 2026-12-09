# Final dataset schema

`data/processed/traffic_dataset.parquet` — 61,319 rows (one per CCTV image), 102 columns. Made by `python data_collection/clean_data.py`.

| column | type | non-null | example | meaning |
|---|---|---|---|---|
| `image_path` | str | 61,319 | 1028/1028_20260825_061012.jp | path under data/raw/images |
| `camera_id` | str | 61,319 | 1028 | BMA camera number (from cctv_info.csv) |
| `timestamp_text` | str | 61,319 | 20260825_061012 | YYYYMMDD_HHMMSS from the file name |
| `location_label` | str | 61,319 | แยกสะพานแดง_แยกสะพานแดง | Thai label from the original file name |
| `original_name` | str | 61,319 | cctv_images/1028/1028_แยกสะพ | file name inside the zip |
| `zip_size_bytes` | int64 | 61,319 | 20526 | size inside the zip |
| `status` | str | 61,319 | ok | extraction status |
| `file_md5` | str | 61,319 | f2f89a20e6f6c58bf147576bce7c | hash of the file bytes |
| `is_readable` | bool | 61,319 | True | image opened without error |
| `image_width` | int64 | 61,319 | 352 | pixels |
| `image_height` | int64 | 61,319 | 288 | pixels |
| `image_brightness` | float64 | 61,319 | 146.56654357910156 | mean grey level 0-255 |
| `image_blurriness` | float64 | 61,319 | 1288.99560546875 | variance of Laplacian (low = blurry/flat) |
| `file_size_bytes` | int64 | 61,319 | 20526 | bytes on disk |
| `timestamp` | datetime64[us, Asia/Bangkok] | 61,319 | 2026-08-25 06:10:12+07:00 | photo time, Asia/Bangkok |
| `timestamp_source` | str | 61,319 | filename | where the time came from |
| `image_id` | string | 61,319 | 1028_20260825_061012 | camera_id + timestamp, unique per image |
| `is_frozen` | bool | 61,319 | False | identical/near-identical to previous image of the camera |
| `diff_from_prev` | float64 | 61,219 | 14.276041666666666 | mean abs pixel difference to previous image (32x24 grey) |
| `minutes_since_prev` | float64 | 61,219 | 10.8 | gap to previous image of the camera |
| `detection_status` | str | 61,319 | ok | ok / not_processed / failed |
| `car_count` | Int64 | 60,232 | 4 | YOLO cars (NA if image unusable) |
| `motorcycle_count` | Int64 | 60,232 | 1 | YOLO motorcycles |
| `bus_count` | Int64 | 60,232 | 1 | YOLO buses |
| `truck_count` | Int64 | 60,232 | 1 | YOLO trucks |
| `total_vehicles` | Int64 | 60,232 | 7 | sum of the four classes at the primary threshold (0.07) |
| `mean_confidence` | float64 | 58,077 | 0.2715963785137449 | mean YOLO box confidence |
| `total_vehicles_c05` | Int64 | 60,232 | 7 | same count at confidence 0.05 (sensitivity check) |
| `motorcycle_count_c05` | Int64 | 60,232 | 1 | same count at confidence 0.05 (sensitivity check) |
| `total_vehicles_c10` | Int64 | 60,232 | 6 | same count at confidence 0.10 (sensitivity check) |
| `motorcycle_count_c10` | Int64 | 60,232 | 1 | same count at confidence 0.10 (sensitivity check) |
| `total_vehicles_c25` | Int64 | 60,232 | 4 | same count at confidence 0.25 (sensitivity check) |
| `motorcycle_count_c25` | Int64 | 60,232 | 0 | same count at confidence 0.25 (sensitivity check) |
| `model_name` | str | 61,319 | yolo11s.pt | YOLO weights |
| `image_size` | int64 | 61,319 | 416 | YOLO input size |
| `confidence_threshold` | float64 | 61,319 | 0.07 | primary threshold |
| `camera_name_th` | str | 61,319 | แยกสะพานแดง | Thai location |
| `camera_name` | str | 60,705 | Red Bridge Intersection | English location (cctv_info.location_en) |
| `location_detail_en` | str | 60,091 | Red Bridge Intersection | direction / detail |
| `latitude` | float64 | 61,319 | 13.79343 | camera latitude |
| `longitude` | float64 | 61,319 | 100.52996 | camera longitude |
| `image_quality_flag` | string | 61,319 | ok | ok / frozen / blank / no_signal / unreadable |
| `is_usable` | bool[pyarrow] | 61,319 | True | quality ok AND detection ok — only these are analysed |
| `date` | str | 61,319 | 2026-08-25 | YYYY-MM-DD |
| `hour` | Int64 | 61,319 | 6 | 0-23 |
| `minute_of_day` | Int64 | 61,319 | 370 | minutes after midnight |
| `day_of_week` | category | 61,319 | Tuesday | Monday..Sunday |
| `day_of_week_num` | Int64 | 61,319 | 1 | 0 = Monday |
| `is_weekend` | boolean | 61,319 | False | Saturday or Sunday |
| `time_period` | str | 61,319 | early_morning | early_morning / morning_rush / midday / evening_rush / night |
| `light_condition` | str | 61,319 | twilight | day / twilight / night (from clock time, late-August sun) |
| `traffic_index` | float64 | 60,232 | 42.5 | percentile 0-100 of total_vehicles within the camera |
| `camera_median_vehicles` | float64 | 61,319 | 9.0 | camera's median daytime total_vehicles |
| `relative_density` | float64 | 60,232 | 0.7777777777777778 | total_vehicles / camera_median_vehicles (1 = normal for that camera) |
| `traffic_level` | string | 60,232 | medium | low / medium / high (traffic_index terciles) |
| `motorcycle_ratio` | float64 | 57,612 | 0.14285714285714285 | motorcycles / total (NA if 0 vehicles) |
| `heavy_vehicle_ratio` | float64 | 57,612 | 0.2857142857142857 | (bus+truck) / total |
| `weather_hour` | datetime64[us, Asia/Bangkok] | 61,319 | 2026-08-25 07:00:00+07:00 | Open-Meteo hour matched (end of the hour containing the photo) |
| `temperature` | float64 | 61,319 | 26.5 | deg C |
| `relative_humidity` | int64 | 61,319 | 82 | % |
| `rainfall` | float64 | 61,319 | 0.0 | mm in the matched hour |
| `cloud_cover` | int64 | 61,319 | 100 | % |
| `wind_speed` | float64 | 61,319 | 5.1 | km/h |
| `weather_code` | int64 | 61,319 | 3 | WMO code |
| `grid_latitude` | float64 | 61,319 | 13.813708 | Open-Meteo grid cell |
| `grid_longitude` | float64 | 61,319 | 100.50551 | Open-Meteo grid cell |
| `weather_cell` | str | 61,319 | 13.814,100.506 | grid cell id |
| `weather_condition` | str | 61,319 | dry | dry <0.1 / drizzle 0.1-0.5 / light 0.5-2.5 / moderate 2.5-7.6 / heavy >=7.6 mm/h |
| `is_raining` | boolean | 41,222 | False | True >=0.5 mm, False <0.1 mm, NA for drizzle |
| `rainfall_prev_hour` | float64 | 61,319 | 0.0 | mm in the hour before |
| `holiday_name` | str | 0 |  | holiday on that date (none in this dataset) |
| `holiday_type` | str | 0 |  | public / government_only / ... |
| `is_holiday` | bool | 61,319 | False | date is in the holiday table |
| `days_since_public_holiday` | int64 | 61,319 | 13 | days after the last public holiday |
| `days_to_public_holiday` | int64 | 61,319 | 49 | days before the next public holiday |
| `is_month_end` | bool | 61,319 | False | last day of the month |
| `nearby_school_count` | int64 | 61,319 | 0 | OSM school POIs within 500 m |
| `nearby_university_count` | int64 | 61,319 | 0 | OSM university POIs within 500 m |
| `nearby_mall_count` | int64 | 61,319 | 0 | OSM mall POIs within 500 m |
| `nearby_office_count` | int64 | 61,319 | 0 | OSM office POIs within 500 m |
| `nearby_hospital_count` | int64 | 61,319 | 0 | OSM hospital POIs within 500 m |
| `nearby_station_count` | int64 | 61,319 | 0 | OSM station POIs within 500 m |
| `nearby_market_count` | int64 | 61,319 | 0 | OSM market POIs within 500 m |
| `nearby_nightlife_count` | int64 | 61,319 | 0 | OSM nightlife POIs within 500 m |
| `nearest_school_m` | float64 | 61,319 | 506.0 | distance (m) to nearest OSM school |
| `nearest_university_m` | float64 | 61,319 | 695.0 | distance (m) to nearest OSM university |
| `nearest_mall_m` | float64 | 61,319 | 1521.0 | distance (m) to nearest OSM mall |
| `nearest_office_m` | float64 | 61,319 | 599.0 | distance (m) to nearest OSM office |
| `nearest_hospital_m` | float64 | 61,319 | 932.0 | distance (m) to nearest OSM hospital |
| `nearest_station_m` | float64 | 61,319 | 1146.0 | distance (m) to nearest OSM station |
| `nearest_market_m` | float64 | 61,319 | 1444.0 | distance (m) to nearest OSM market |
| `nearest_nightlife_m` | float64 | 61,319 | 1481.0 | distance (m) to nearest OSM nightlife |
| `near_school` | bool | 61,319 | False | at least one OSM school within 500 m |
| `near_university` | bool | 61,319 | False | at least one OSM university within 500 m |
| `near_mall` | bool | 61,319 | False | at least one OSM mall within 500 m |
| `near_office` | bool | 61,319 | False | at least one OSM office within 500 m |
| `near_hospital` | bool | 61,319 | False | at least one OSM hospital within 500 m |
| `near_station` | bool | 61,319 | False | at least one OSM station within 500 m |
| `near_market` | bool | 61,319 | False | at least one OSM market within 500 m |
| `near_nightlife` | bool | 61,319 | False | at least one OSM nightlife within 500 m |
| `dominant_area_type` | str | 61,319 | mixed | OSM category most over-represented near the camera, else mixed |
| `area_tags` | str | 61,319 |  | all OSM categories within 500 m |