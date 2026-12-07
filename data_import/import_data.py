# Collects the 3 external data sources. Every download is cached in this folder,
# so re-running only re-downloads with --refresh.
#
#   python -m data_import.import_data              (all three)
#   python -m data_import.import_data weather      (or: holidays / osm)
import argparse
import json
from datetime import datetime
from io import StringIO

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.helpers import CAMERA_INFO, IMPORT_DIR, INTERMEDIATE, OSM_RADIUS_M, TZ


def load_cameras():
    cams = pd.read_csv(CAMERA_INFO)[["camera_id", "latitude", "longitude"]]
    return cams.sort_values("camera_id").reset_index(drop=True)


def image_dates():
    # first and last day of the CCTV images
    ts = pd.read_parquet(INTERMEDIATE / "image_index.parquet", columns=["timestamp"])["timestamp"]
    return ts.min().date(), ts.max().date()


# ---------------------------------------------------------------- 1. weather (Open-Meteo API)
WEATHER_API = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["temperature_2m", "relative_humidity_2m", "precipitation", "rain",
          "cloud_cover", "wind_speed_10m", "weather_code"]


def weather_url(cams, start, end):
    # one request for all cameras (the API takes comma-separated coordinates)
    lat = ",".join(f"{v:.5f}" for v in cams["latitude"])
    lon = ",".join(f"{v:.5f}" for v in cams["longitude"])
    return (f"{WEATHER_API}?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}"
            f"&hourly={','.join(HOURLY)}&timezone=Asia%2FBangkok")


def weather_table(response, cams):
    # API returns one result per location -> one long table (camera x hour)
    if isinstance(response, dict):
        response = [response]
    frames = []
    for cam, loc in zip(cams.itertuples(), response):
        frame = pd.DataFrame(loc["hourly"])
        frame.insert(0, "camera_id", cam.camera_id)
        frame["grid_latitude"], frame["grid_longitude"] = loc["latitude"], loc["longitude"]
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    table["weather_hour"] = pd.to_datetime(table.pop("time")).dt.tz_localize(TZ)
    return table


def get_weather(refresh=False):
    cams = load_cameras()
    start, end = image_dates()
    cache = IMPORT_DIR / "weather_raw.json"
    if cache.exists() and not refresh:
        response = json.loads(cache.read_text(encoding="utf-8"))
    else:
        reply = requests.get(weather_url(cams, start, end), timeout=60)
        reply.raise_for_status()
        response = reply.json()
        cache.write_text(json.dumps(response), encoding="utf-8")
    table = weather_table(response, cams)
    table.to_csv(IMPORT_DIR / "weather_hourly.csv", index=False)
    print(f"weather: {len(table)} rows ({start} to {end})")


# ---------------------------------------------------------------- 2. holidays (web scraping)
HOLIDAY_URL = "https://www.officeholidays.com/countries/thailand/{year}"
TYPE_MAP = {"National Holiday": "public", "Government Holiday": "government_only",
            "Regional Holiday": "regional", "Not A Public Holiday": "observance", "Bank Holiday": "bank_only"}


def parse_holidays(html, year):
    table = BeautifulSoup(html, "html.parser").find("table", class_="country-table")
    rows = []
    for tr in table.find_all("tr")[1:]:
        cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if len(cells) < 4:
            continue
        date = datetime.strptime(f"{cells[1]} {year}", "%b %d %Y").date()
        rows.append({"date": date.isoformat(), "holiday_name": cells[2], "source_type": cells[3],
                     "holiday_type": TYPE_MAP.get(cells[3], "other"),
                     "is_public_holiday": cells[3] == "National Holiday",
                     "comment": cells[4] if len(cells) > 4 else "", "source": HOLIDAY_URL.format(year=year)})
    return pd.DataFrame(rows)


def get_holidays(refresh=False, year=2026):
    cache = IMPORT_DIR / "holidays_raw.html"
    if cache.exists() and not refresh:
        html = cache.read_text(encoding="utf-8")
    else:
        reply = requests.get(HOLIDAY_URL.format(year=year), timeout=30,
                             headers={"User-Agent": "Mozilla/5.0 (university data science project)"})
        reply.raise_for_status()
        html = reply.text
        cache.write_text(html, encoding="utf-8")
    holidays = parse_holidays(html, year)
    holidays.to_csv(IMPORT_DIR / "holidays.csv", index=False, encoding="utf-8-sig")

    # which holidays fall inside the CCTV week?
    start, end = image_dates()
    dates = pd.to_datetime(holidays["date"]).dt.date
    inside = holidays[(dates >= start) & (dates <= end)]
    public = holidays[holidays["is_public_holiday"]].assign(d=dates)
    before, after = public[public["d"] < start].tail(1), public[public["d"] > end].head(1)
    lines = [f"CCTV window: {start} to {end}",
             f"Holidays of any type inside window: {len(inside)}",
             *[f"  {r.date} {r.holiday_name} ({r.holiday_type})" for r in inside.itertuples()],
             f"Nearest public holiday before: {before['date'].tolist()} {before['holiday_name'].tolist()}",
             f"Nearest public holiday after:  {after['date'].tolist()} {after['holiday_name'].tolist()}"]
    (IMPORT_DIR / "holidays_coverage.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"holidays: {len(holidays)} rows, {len(inside)} inside the CCTV week")


# ---------------------------------------------------------------- 3. places nearby (OpenStreetMap API)
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
CSV_FIELDS = ["::type", "::id", "::lat", "::lon", "name", "name:en", "amenity", "shop", "office",
              "building", "railway", "station", "public_transport", "network", "operator"]
SELECTORS = {  # category -> Overpass filters (nwr = nodes, ways, relations)
    "school": ['nwr["amenity"="school"]'],
    "university": ['nwr["amenity"~"^(university|college)$"]'],
    "mall": ['nwr["shop"~"^(mall|department_store)$"]'],
    "office": ['nwr["office"]', 'nwr["building"="office"]'],
    "hospital": ['nwr["amenity"="hospital"]'],
    "station": ['nwr["railway"~"^(station|halt)$"]', 'nwr["public_transport"="station"]'],
    "market": ['nwr["amenity"="marketplace"]'],
    "nightlife": ['nwr["amenity"~"^(bar|pub|nightclub)$"]'],
}


def osm_query(cams, margin_m=1000):
    # bounding box around all cameras + 1 km
    dlat = margin_m / 111_000
    dlon = margin_m / (111_000 * np.cos(np.radians(cams["latitude"].mean())))
    box = ",".join(str(v) for v in (round(cams["latitude"].min() - dlat, 5), round(cams["longitude"].min() - dlon, 5),
                                    round(cams["latitude"].max() + dlat, 5), round(cams["longitude"].max() + dlon, 5)))
    fields = ",".join(f'"{f}"' if ":" in f and not f.startswith("::") else f for f in CSV_FIELDS)
    parts = "\n".join(f"  {sel}({box});" for sels in SELECTORS.values() for sel in sels)
    return f'[out:csv({fields};true;"\\t")][timeout:120];\n(\n{parts}\n);\nout center;'


def classify(row):
    # one category per place, most specific first
    amenity, shop = row.get("amenity") or "", row.get("shop") or ""
    if amenity == "hospital":
        return "hospital"
    if amenity in ("university", "college"):
        return "university"
    if amenity == "school":
        return "school"
    if shop in ("mall", "department_store"):
        return "mall"
    if amenity == "marketplace":
        return "market"
    if amenity in ("bar", "pub", "nightclub"):
        return "nightlife"
    if row.get("railway") in ("station", "halt") or row.get("public_transport") == "station":
        return "station"
    if row.get("office") or row.get("building") == "office":
        return "office"
    return None


def station_line(row):
    text = " ".join(str(row.get(k) or "") for k in ("network", "operator", "station", "name:en", "name")).lower()
    if "bts" in text or "skytrain" in text:
        return "BTS"
    if "mrt" in text or "metro" in text or row.get("station") == "subway":
        return "MRT"
    if "airport" in text or "arl" in text:
        return "ARL"
    if "srt" in text or "railway" in text or "train" in text:
        return "SRT"
    return "other"


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def clean_pois(raw_csv):
    pois = pd.read_csv(StringIO(raw_csv), sep="\t", dtype=str, keep_default_na=False)
    pois.columns = [c.lstrip(":@") for c in pois.columns]
    pois = pois.rename(columns={"type": "osm_type", "id": "osm_id", "lat": "latitude", "lon": "longitude"})
    pois = pois.replace("", None)
    pois["latitude"] = pd.to_numeric(pois["latitude"], errors="coerce")
    pois["longitude"] = pd.to_numeric(pois["longitude"], errors="coerce")
    pois = pois.dropna(subset=["latitude", "longitude"]).drop_duplicates(["osm_type", "osm_id"])
    pois["category"] = pois.apply(classify, axis=1)
    pois = pois.dropna(subset=["category"]).copy()
    pois["station_line"] = np.where(pois["category"] == "station", pois.apply(station_line, axis=1), None)
    pois["display_name"] = pois["name:en"].fillna(pois["name"]).fillna("(unnamed)")
    return pois


def count_nearby(cams, pois, radius_m):
    # distance matrix: cameras x places
    dist = haversine_m(cams["latitude"].to_numpy()[:, None], cams["longitude"].to_numpy()[:, None],
                       pois["latitude"].to_numpy()[None, :], pois["longitude"].to_numpy()[None, :])
    cam_i, poi_i = np.nonzero(dist <= radius_m)
    pairs = pd.DataFrame({"camera_id": cams["camera_id"].to_numpy()[cam_i],
                          "osm_type": pois["osm_type"].to_numpy()[poi_i], "osm_id": pois["osm_id"].to_numpy()[poi_i],
                          "category": pois["category"].to_numpy()[poi_i],
                          "display_name": pois["display_name"].to_numpy()[poi_i],
                          "distance_m": dist[cam_i, poi_i].round(0)})
    counts = (pairs.pivot_table(index="camera_id", columns="category", values="osm_id", aggfunc="count", fill_value=0)
              .reindex(index=cams["camera_id"], columns=list(SELECTORS), fill_value=0))
    counts.columns = [f"nearby_{c}_count" for c in counts.columns]
    nearest = {}
    for cat in SELECTORS:
        mask = (pois["category"] == cat).to_numpy()
        nearest[f"nearest_{cat}_m"] = dist[:, mask].min(axis=1).round(0) if mask.any() else np.nan
    counts = counts.reset_index().join(pd.DataFrame(nearest))
    counts["radius_m"] = radius_m
    return counts, pairs


def get_osm(refresh=False, radius_m=OSM_RADIUS_M):
    cams = pd.read_csv(CAMERA_INFO)[["camera_id", "latitude", "longitude"]]
    cams["camera_id"] = cams["camera_id"].astype(str)
    cache = IMPORT_DIR / "osm_raw.csv"
    if cache.exists() and not refresh:
        raw = cache.read_text(encoding="utf-8")
    else:
        reply = requests.post(OVERPASS_URL, data={"data": osm_query(cams)}, timeout=180,
                              headers={"User-Agent": "bangkok-traffic-dna student project"})
        reply.raise_for_status()
        raw = reply.text
        cache.write_text(raw, encoding="utf-8")
    pois = clean_pois(raw)
    pois.to_csv(IMPORT_DIR / "osm_pois.csv", index=False, encoding="utf-8-sig")
    counts, pairs = count_nearby(cams, pois, radius_m)
    counts.to_csv(IMPORT_DIR / "camera_poi_counts.csv", index=False)
    pairs.to_csv(IMPORT_DIR / "camera_poi_pairs.csv", index=False, encoding="utf-8-sig")
    print(f"osm: {len(pois)} places, {pois['category'].value_counts().to_dict()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", default="all", choices=["all", "weather", "holidays", "osm"])
    parser.add_argument("--refresh", action="store_true", help="download again instead of using the cache")
    args = parser.parse_args()
    if args.source in ("all", "weather"):
        get_weather(args.refresh)
    if args.source in ("all", "holidays"):
        get_holidays(args.refresh)
    if args.source in ("all", "osm"):
        get_osm(args.refresh)
