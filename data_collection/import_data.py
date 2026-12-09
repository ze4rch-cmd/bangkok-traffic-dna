# gets the 3 outside data sources, saves everything in this folder
#   python data_collection/import_data.py            (all 3)
#   python data_collection/import_data.py weather    (or holidays / osm)
#   add --refresh to download again instead of using the saved copy
import argparse
import json
from datetime import datetime
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAMS_FILE = ROOT / "data" / "raw" / "metadata" / "cctv_info.csv"
INDEX_FILE = ROOT / "data" / "intermediate" / "image_index.parquet"
TZ = "Asia/Bangkok"
RADIUS = 500


def get_cams():
    thing = pd.read_csv(CAMS_FILE)[["camera_id", "latitude", "longitude"]]
    return thing.sort_values("camera_id").reset_index(drop=True)


def first_last_day():
    temp = pd.read_parquet(INDEX_FILE, columns=["timestamp"])["timestamp"]
    return temp.min().date(), temp.max().date()


# ===== 1. weather (Open-Meteo API) =====
WEATHER_API = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["temperature_2m", "relative_humidity_2m", "precipitation", "rain",
          "cloud_cover", "wind_speed_10m", "weather_code"]


def weather_url(cams, start, end):
    # 1 request for all cameras, coordinates separated by commas
    lats = ",".join(f"{v:.5f}" for v in cams["latitude"])
    lons = ",".join(f"{v:.5f}" for v in cams["longitude"])
    return (f"{WEATHER_API}?latitude={lats}&longitude={lons}&start_date={start}&end_date={end}"
            f"&hourly={','.join(HOURLY)}&timezone=Asia%2FBangkok")


def weather_table(pog, cams):
    if isinstance(pog, dict):
        pog = [pog]
    stuff = []
    for cam, spot in zip(cams.itertuples(), pog):
        temp = pd.DataFrame(spot["hourly"])
        temp.insert(0, "camera_id", cam.camera_id)
        temp["grid_latitude"], temp["grid_longitude"] = spot["latitude"], spot["longitude"]
        stuff.append(temp)
    thing = pd.concat(stuff, ignore_index=True)
    thing["weather_hour"] = pd.to_datetime(thing.pop("time")).dt.tz_localize(TZ)
    return thing


def get_weather(refresh=False):
    cams = get_cams()
    start, end = first_last_day()
    saved = HERE / "weather_raw.json"
    if saved.exists() and not refresh:
        pog = json.loads(saved.read_text(encoding="utf-8"))
    else:
        r = requests.get(weather_url(cams, start, end), timeout=60)
        r.raise_for_status()
        pog = r.json()
        saved.write_text(json.dumps(pog), encoding="utf-8")
    thing = weather_table(pog, cams)
    thing.to_csv(HERE / "weather_hourly.csv", index=False)
    print(f"weather: {len(thing)} rows ({start} to {end})")


# ===== 2. holidays (web scraping) =====
HOLIDAY_URL = "https://www.officeholidays.com/countries/thailand/{year}"
TYPES = {"National Holiday": "public", "Government Holiday": "government_only",
         "Regional Holiday": "regional", "Not A Public Holiday": "observance", "Bank Holiday": "bank_only"}


def parse_holidays(html, year):
    table = BeautifulSoup(html, "html.parser").find("table", class_="country-table")
    rows = []
    for tr in table.find_all("tr")[1:]:
        tempt = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if len(tempt) < 4:
            continue
        day = datetime.strptime(f"{tempt[1]} {year}", "%b %d %Y").date()
        rows.append({"date": day.isoformat(), "holiday_name": tempt[2], "source_type": tempt[3],
                     "holiday_type": TYPES.get(tempt[3], "other"),
                     "is_public_holiday": tempt[3] == "National Holiday",
                     "comment": tempt[4] if len(tempt) > 4 else "", "source": HOLIDAY_URL.format(year=year)})
    return pd.DataFrame(rows)


def get_holidays(refresh=False, year=2026):
    saved = HERE / "holidays_raw.html"
    if saved.exists() and not refresh:
        html = saved.read_text(encoding="utf-8")
    else:
        r = requests.get(HOLIDAY_URL.format(year=year), timeout=30,
                         headers={"User-Agent": "Mozilla/5.0 (university data science project)"})
        r.raise_for_status()
        html = r.text
        saved.write_text(html, encoding="utf-8")
    hols = parse_holidays(html, year)
    hols.to_csv(HERE / "holidays.csv", index=False, encoding="utf-8-sig")

    # which holidays are inside the CCTV week
    start, end = first_last_day()
    days = pd.to_datetime(hols["date"]).dt.date
    inside = hols[(days >= start) & (days <= end)]
    pub = hols[hols["is_public_holiday"]].assign(d=days)
    before, after = pub[pub["d"] < start].tail(1), pub[pub["d"] > end].head(1)
    lines = [f"CCTV window: {start} to {end}",
             f"Holidays of any type inside window: {len(inside)}",
             *[f"  {r.date} {r.holiday_name} ({r.holiday_type})" for r in inside.itertuples()],
             f"Nearest public holiday before: {before['date'].tolist()} {before['holiday_name'].tolist()}",
             f"Nearest public holiday after:  {after['date'].tolist()} {after['holiday_name'].tolist()}"]
    (HERE / "holidays_coverage.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"holidays: {len(hols)} rows, {len(inside)} inside the CCTV week")


# ===== 3. places nearby (OpenStreetMap Overpass API) =====
OVERPASS = "https://overpass-api.de/api/interpreter"
FIELDS = ["::type", "::id", "::lat", "::lon", "name", "name:en", "amenity", "shop", "office",
          "building", "railway", "station", "public_transport", "network", "operator"]
SELECTORS = {
    "school": ['nwr["amenity"="school"]'],
    "university": ['nwr["amenity"~"^(university|college)$"]'],
    "mall": ['nwr["shop"~"^(mall|department_store)$"]'],
    "office": ['nwr["office"]', 'nwr["building"="office"]'],
    "hospital": ['nwr["amenity"="hospital"]'],
    "station": ['nwr["railway"~"^(station|halt)$"]', 'nwr["public_transport"="station"]'],
    "market": ['nwr["amenity"="marketplace"]'],
    "nightlife": ['nwr["amenity"~"^(bar|pub|nightclub)$"]'],
}


def osm_query(cams, margin=1000):
    # box around all cameras + 1 km
    dlat = margin / 111_000
    dlon = margin / (111_000 * np.cos(np.radians(cams["latitude"].mean())))
    box = ",".join(str(v) for v in (round(cams["latitude"].min() - dlat, 5), round(cams["longitude"].min() - dlon, 5),
                                    round(cams["latitude"].max() + dlat, 5), round(cams["longitude"].max() + dlon, 5)))
    fields = ",".join(f'"{f}"' if ":" in f and not f.startswith("::") else f for f in FIELDS)
    parts = "\n".join(f"  {sel}({box});" for sels in SELECTORS.values() for sel in sels)
    return f'[out:csv({fields};true;"\\t")][timeout:120];\n(\n{parts}\n);\nout center;'


def classify(row):
    # 1 category per place, most specific first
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
    words = " ".join(str(row.get(k) or "") for k in ("network", "operator", "station", "name:en", "name")).lower()
    if "bts" in words or "skytrain" in words:
        return "BTS"
    if "mrt" in words or "metro" in words or row.get("station") == "subway":
        return "MRT"
    if "airport" in words or "arl" in words:
        return "ARL"
    if "srt" in words or "railway" in words or "train" in words:
        return "SRT"
    return "other"


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def clean_places(raw):
    yeet = pd.read_csv(StringIO(raw), sep="\t", dtype=str, keep_default_na=False)
    yeet.columns = [c.lstrip(":@") for c in yeet.columns]
    yeet = yeet.rename(columns={"type": "osm_type", "id": "osm_id", "lat": "latitude", "lon": "longitude"})
    yeet = yeet.replace("", None)
    yeet["latitude"] = pd.to_numeric(yeet["latitude"], errors="coerce")
    yeet["longitude"] = pd.to_numeric(yeet["longitude"], errors="coerce")
    yeet = yeet.dropna(subset=["latitude", "longitude"]).drop_duplicates(["osm_type", "osm_id"])
    yeet["category"] = yeet.apply(classify, axis=1)
    yeet = yeet.dropna(subset=["category"]).copy()
    yeet["station_line"] = np.where(yeet["category"] == "station", yeet.apply(station_line, axis=1), None)
    yeet["display_name"] = yeet["name:en"].fillna(yeet["name"]).fillna("(unnamed)")
    return yeet


def count_nearby(cams, places, radius):
    # distance from every camera to every place
    dist = haversine_m(cams["latitude"].to_numpy()[:, None], cams["longitude"].to_numpy()[:, None],
                       places["latitude"].to_numpy()[None, :], places["longitude"].to_numpy()[None, :])
    ci, pi = np.nonzero(dist <= radius)
    pairs = pd.DataFrame({"camera_id": cams["camera_id"].to_numpy()[ci],
                          "osm_type": places["osm_type"].to_numpy()[pi], "osm_id": places["osm_id"].to_numpy()[pi],
                          "category": places["category"].to_numpy()[pi],
                          "display_name": places["display_name"].to_numpy()[pi],
                          "distance_m": dist[ci, pi].round(0)})
    counts = (pairs.pivot_table(index="camera_id", columns="category", values="osm_id", aggfunc="count", fill_value=0)
              .reindex(index=cams["camera_id"], columns=list(SELECTORS), fill_value=0))
    counts.columns = [f"nearby_{c}_count" for c in counts.columns]
    closest = {}
    for cat in SELECTORS:
        hits = (places["category"] == cat).to_numpy()
        closest[f"nearest_{cat}_m"] = dist[:, hits].min(axis=1).round(0) if hits.any() else np.nan
    counts = counts.reset_index().join(pd.DataFrame(closest))
    counts["radius_m"] = radius
    return counts, pairs


def get_osm(refresh=False, radius=RADIUS):
    cams = pd.read_csv(CAMS_FILE)[["camera_id", "latitude", "longitude"]]
    cams["camera_id"] = cams["camera_id"].astype(str)
    saved = HERE / "osm_raw.csv"
    if saved.exists() and not refresh:
        raw = saved.read_text(encoding="utf-8")
    else:
        r = requests.post(OVERPASS, data={"data": osm_query(cams)}, timeout=180,
                          headers={"User-Agent": "bangkok-traffic-dna student project"})
        r.raise_for_status()
        raw = r.text
        saved.write_text(raw, encoding="utf-8")
    places = clean_places(raw)
    places.to_csv(HERE / "osm_pois.csv", index=False, encoding="utf-8-sig")
    counts, pairs = count_nearby(cams, places, radius)
    counts.to_csv(HERE / "camera_poi_counts.csv", index=False)
    pairs.to_csv(HERE / "camera_poi_pairs.csv", index=False, encoding="utf-8-sig")
    print(f"osm: {len(places)} places, {places['category'].value_counts().to_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", default="all", choices=["all", "weather", "holidays", "osm"])
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    if args.source in ("all", "weather"):
        get_weather(args.refresh)
    if args.source in ("all", "holidays"):
        get_holidays(args.refresh)
    if args.source in ("all", "osm"):
        get_osm(args.refresh)
