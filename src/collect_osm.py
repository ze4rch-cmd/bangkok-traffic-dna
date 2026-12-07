"""External source 3: points of interest around each camera from OpenStreetMap (Overpass API).

One Overpass query fetches every relevant POI inside the bounding box of all cameras
(+ the search radius). Output is Overpass CSV, which is compact and easy to cache.
Then, for every camera, we count POIs of each category within `osm.radius_m` (config.yaml).

Writes  data/external/osm/raw/overpass_pois.csv     cached Overpass response
        data/external/osm/pois.csv                  cleaned POIs with our category
        data/external/osm/camera_poi_counts.csv     one row per camera: nearby counts
        data/external/osm/camera_poi_pairs.csv      camera-POI pairs within the radius

Usage:  python -m src.collect_osm
        python -m src.collect_osm --print-query
        python -m src.collect_osm --radius 300      (recompute counts, no new download)
"""
from __future__ import annotations

import argparse
from io import StringIO

import numpy as np
import pandas as pd
import requests

from src.common import get_logger, load_config

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
CSV_FIELDS = ["::type", "::id", "::lat", "::lon", "name", "name:en", "amenity", "shop", "office",
              "building", "railway", "station", "public_transport", "network", "operator"]

# category -> Overpass selectors (nwr = nodes, ways and relations)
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
CATEGORIES = list(SELECTORS)


def bounding_box(cams: pd.DataFrame, margin_m: float) -> tuple:
    dlat = margin_m / 111_000
    dlon = margin_m / (111_000 * np.cos(np.radians(cams["latitude"].mean())))
    return (round(cams["latitude"].min() - dlat, 5), round(cams["longitude"].min() - dlon, 5),
            round(cams["latitude"].max() + dlat, 5), round(cams["longitude"].max() + dlon, 5))


def build_query(bbox: tuple) -> str:
    fields = ",".join(f'"{f}"' if ":" in f and not f.startswith("::") else f for f in CSV_FIELDS)
    box = ",".join(str(v) for v in bbox)
    parts = "\n".join(f"  {sel}({box});" for sels in SELECTORS.values() for sel in sels)
    return f'[out:csv({fields};true;"\\t")][timeout:120];\n(\n{parts}\n);\nout center;'


def classify(row) -> str | None:
    """Assign one category per POI (first match wins, most specific first)."""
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
    if (row.get("railway") in ("station", "halt")) or row.get("public_transport") == "station":
        return "station"
    if row.get("office") or row.get("building") == "office":
        return "office"
    return None


def station_line(row) -> str:
    text = " ".join(str(row.get(k) or "") for k in ("network", "operator", "station", "name:en", "name"))
    text = text.lower()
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


def load_pois(raw_csv: str) -> pd.DataFrame:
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


def nearby(cams: pd.DataFrame, pois: pd.DataFrame, radius_m: float):
    dist = haversine_m(cams["latitude"].to_numpy()[:, None], cams["longitude"].to_numpy()[:, None],
                       pois["latitude"].to_numpy()[None, :], pois["longitude"].to_numpy()[None, :])
    cam_idx, poi_idx = np.nonzero(dist <= radius_m)
    pairs = pd.DataFrame({
        "camera_id": cams["camera_id"].to_numpy()[cam_idx],
        "osm_type": pois["osm_type"].to_numpy()[poi_idx], "osm_id": pois["osm_id"].to_numpy()[poi_idx],
        "category": pois["category"].to_numpy()[poi_idx],
        "display_name": pois["display_name"].to_numpy()[poi_idx],
        "distance_m": dist[cam_idx, poi_idx].round(0),
    })
    counts = (pairs.pivot_table(index="camera_id", columns="category", values="osm_id",
                                aggfunc="count", fill_value=0)
              .reindex(index=cams["camera_id"], columns=CATEGORIES, fill_value=0))
    counts.columns = [f"nearby_{c}_count" for c in counts.columns]
    nearest = {}
    for cat in CATEGORIES:
        mask = (pois["category"] == cat).to_numpy()
        nearest[f"nearest_{cat}_m"] = dist[:, mask].min(axis=1).round(0) if mask.any() else np.nan
    counts = counts.reset_index().join(pd.DataFrame(nearest))
    counts["radius_m"] = radius_m
    return counts, pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect OSM points of interest")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--print-query", action="store_true")
    parser.add_argument("--radius", type=float, default=None)
    args = parser.parse_args()

    config = load_config()
    out_dir = config["paths"]["external_osm"]
    log = get_logger("osm", config["paths"]["outputs"] / "logs" / "osm.log")
    radius = args.radius or config["osm"]["radius_m"]
    cams = pd.read_csv(config["paths"]["raw_metadata"] / "cctv_info.csv")[["camera_id", "latitude", "longitude"]]
    cams["camera_id"] = cams["camera_id"].astype(str)
    query = build_query(bounding_box(cams, margin_m=1000))  # 1 km margin allows radius up to 1 km
    if args.print_query:
        print(query)
        return

    cache = out_dir / "raw" / "overpass_pois.csv"
    if cache.exists() and not args.refresh:
        log.info("using cached %s", cache.name)
        raw = cache.read_text(encoding="utf-8")
    else:
        reply = requests.post(OVERPASS_URL, data={"data": query}, timeout=180,
                              headers={"User-Agent": "bangkok-traffic-dna student project"})
        reply.raise_for_status()
        raw = reply.text
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(raw, encoding="utf-8")
        log.info("downloaded %d bytes from Overpass", len(raw))

    pois = load_pois(raw)
    pois.to_csv(out_dir / "pois.csv", index=False, encoding="utf-8-sig")
    counts, pairs = nearby(cams, pois, radius)
    counts.to_csv(out_dir / "camera_poi_counts.csv", index=False)
    pairs.to_csv(out_dir / "camera_poi_pairs.csv", index=False, encoding="utf-8-sig")
    log.info("POIs by category: %s", pois["category"].value_counts().to_dict())
    log.info("mean POIs within %dm per camera: %s", radius,
             counts.filter(like="nearby_").mean().round(1).to_dict())


if __name__ == "__main__":
    main()
