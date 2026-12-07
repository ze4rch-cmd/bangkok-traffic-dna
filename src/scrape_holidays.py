"""External source 2: Thai holiday calendar (web scraping with Requests + BeautifulSoup).

Source: https://www.officeholidays.com/countries/thailand/<year>
The page lists every holiday with a type (National / Government / Regional / Not a public
holiday), so we can separate nationwide public holidays from government-only days and
observances. (The Bank of Thailand calendar was tried first; its data endpoint returned a
maintenance page on 4 Dec 2026, and it only covers financial-institution holidays.)

Writes  data/external/holidays/raw/officeholidays_<year>.html   (cached page)
        data/external/holidays/holidays.csv
        data/external/holidays/coverage.txt   which holidays fall inside the CCTV window

Usage:  python -m src.scrape_holidays            (uses cache if present)
        python -m src.scrape_holidays --refresh  (download again)
"""
from __future__ import annotations

import argparse
from datetime import datetime

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.common import get_logger, load_config

URL = "https://www.officeholidays.com/countries/thailand/{year}"
HEADERS = {"User-Agent": "Mozilla/5.0 (university data science project; contact via course)"}

TYPE_MAP = {  # page label -> our holiday_type
    "National Holiday": "public",
    "Government Holiday": "government_only",
    "Regional Holiday": "regional",
    "Not A Public Holiday": "observance",
    "Bank Holiday": "bank_only",
}


def fetch_page(year: int, cache_dir, refresh: bool, log) -> str:
    cache = cache_dir / f"officeholidays_{year}.html"
    if cache.exists() and not refresh:
        log.info("using cached %s", cache.name)
        return cache.read_text(encoding="utf-8")
    response = requests.get(URL.format(year=year), headers=HEADERS, timeout=30)
    response.raise_for_status()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(response.text, encoding="utf-8")
    log.info("downloaded %s (%d bytes)", URL.format(year=year), len(response.text))
    return response.text


def parse_page(html: str, year: int) -> pd.DataFrame:
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", class_="country-table")
    if table is None:
        raise ValueError("holiday table not found - page layout may have changed")
    rows = []
    for tr in table.find_all("tr")[1:]:
        cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if len(cells) < 4:
            continue
        _day, date_text, name, type_text = cells[:4]
        comment = cells[4] if len(cells) > 4 else ""
        date = datetime.strptime(f"{date_text} {year}", "%b %d %Y").date()
        rows.append({
            "date": date.isoformat(), "holiday_name": name, "source_type": type_text,
            "holiday_type": TYPE_MAP.get(type_text, "other"),
            "is_public_holiday": type_text == "National Holiday",
            "comment": comment, "source": URL.format(year=year),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape Thai holidays")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    config = load_config()
    out_dir = config["paths"]["external_holidays"]
    log = get_logger("holidays", config["paths"]["outputs"] / "logs" / "holidays.log")

    holidays = parse_page(fetch_page(args.year, out_dir / "raw", args.refresh, log), args.year)
    holidays.to_csv(out_dir / "holidays.csv", index=False, encoding="utf-8-sig")
    log.info("%d holidays saved (%s)", len(holidays), holidays["holiday_type"].value_counts().to_dict())

    # Coverage check against the CCTV observation window
    index_path = config["paths"]["intermediate"] / "image_index.parquet"
    if index_path.exists():
        ts = pd.read_parquet(index_path, columns=["timestamp"])["timestamp"]
        start, end = ts.min().date(), ts.max().date()
        dates = pd.to_datetime(holidays["date"]).dt.date
        inside = holidays[(dates >= start) & (dates <= end)]
        public = holidays[holidays["is_public_holiday"]].assign(d=pd.to_datetime(holidays["date"]).dt.date)
        before = public[public["d"] < start].tail(1)
        after = public[public["d"] > end].head(1)
        lines = [
            f"CCTV window: {start} to {end}",
            f"Holidays of any type inside window: {len(inside)}",
            *[f"  {r.date} {r.holiday_name} ({r.holiday_type})" for r in inside.itertuples()],
            f"Nearest public holiday before: {before['date'].tolist()} {before['holiday_name'].tolist()}",
            f"Nearest public holiday after:  {after['date'].tolist()} {after['holiday_name'].tolist()}",
        ]
        (out_dir / "coverage.txt").write_text("\n".join(lines), encoding="utf-8")
        log.info("coverage:\n%s", "\n".join(lines))


if __name__ == "__main__":
    main()
