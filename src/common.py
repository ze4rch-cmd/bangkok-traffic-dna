"""Shared helpers: project paths, config loading, logging and timestamp parsing.

Every pipeline stage imports from here so paths and conventions stay consistent.
"""
from __future__ import annotations

import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Load config.yaml and turn every entry under `paths` into an absolute Path."""
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["paths"] = {name: (PROJECT_ROOT / rel).resolve() for name, rel in config["paths"].items()}
    return config


def get_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """Console logger, plus a file logger if log_file is given."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger


try:  # progress bars; fall back to a plain iterator if tqdm is missing
    from tqdm import tqdm as progress  # type: ignore
except ImportError:  # pragma: no cover
    def progress(iterable, **_kwargs):
        return iterable


# --------------------------------------------------------------------------------------
# Timestamp parsing from file / folder names
# --------------------------------------------------------------------------------------
# Each pattern has a name (reported in the inspection output so we know which one the
# real dataset uses) and a function that turns the regex match into a datetime.
# Patterns are tried in order; the first valid datetime wins.

def _dt(y, mo, d, h=0, mi=0, s=0) -> Optional[datetime]:
    try:
        return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s))
    except ValueError:
        return None


_SEP = r"[-_.:T ]?"
TIMESTAMP_PATTERNS = [
    # 2026-08-25_09-36-18, 20260825_093618, 2026-08-25T09:36:18
    ("YYYYMMDD_HHMMSS",
     re.compile(rf"(?<!\d)(20\d\d){_SEP}(\d\d){_SEP}(\d\d){_SEP}(\d\d){_SEP}(\d\d){_SEP}(\d\d)(?!\d)"),
     lambda m: _dt(*m.groups())),
    # 25-08-2026_09-36-18, 25082026_093618
    ("DDMMYYYY_HHMMSS",
     re.compile(rf"(?<!\d)(\d\d){_SEP}(\d\d){_SEP}(20\d\d){_SEP}(\d\d){_SEP}(\d\d){_SEP}(\d\d)(?!\d)"),
     lambda m: _dt(m.group(3), m.group(2), m.group(1), m.group(4), m.group(5), m.group(6))),
    # 2026-08-25_09-36 (no seconds)
    ("YYYYMMDD_HHMM",
     re.compile(rf"(?<!\d)(20\d\d){_SEP}(\d\d){_SEP}(\d\d){_SEP}(\d\d){_SEP}(\d\d)(?!\d)"),
     lambda m: _dt(*m.groups())),
    # Unix epoch in milliseconds (13 digits) or seconds (10 digits)
    ("EPOCH_MS",
     re.compile(r"(?<!\d)(1[6-9]\d{11})(?!\d)"),
     lambda m: datetime.fromtimestamp(int(m.group(1)) / 1000)),
    ("EPOCH_S",
     re.compile(r"(?<!\d)(1[6-9]\d{8})(?!\d)"),
     lambda m: datetime.fromtimestamp(int(m.group(1)))),
]
# Date-only pattern, used when a folder is named by date and the file only holds a time.
DATE_ONLY = re.compile(rf"(?<!\d)(20\d\d){_SEP}(\d\d){_SEP}(\d\d)(?!\d)")
TIME_ONLY = re.compile(rf"(?<!\d)(\d\d){_SEP}(\d\d){_SEP}(\d\d)(?!\d)")

# Plausible window for this dataset (project released Oct 2026; images shown are Aug 2026).
MIN_YEAR, MAX_YEAR = 2024, 2027


def _plausible(value: Optional[datetime]) -> bool:
    return value is not None and MIN_YEAR <= value.year <= MAX_YEAR


def parse_timestamp(text: str) -> tuple[Optional[datetime], Optional[str]]:
    """Find a timestamp in a string. Returns (naive local datetime, pattern name).

    EPOCH values are converted with the machine's local zone; the inspection report flags
    that pattern so we can re-check its time zone before relying on it.
    """
    for name, regex, build in TIMESTAMP_PATTERNS:
        for match in regex.finditer(text):
            try:
                value = build(match)
            except (ValueError, OverflowError, OSError):
                value = None
            if _plausible(value):
                return value, name
    return None, None


def parse_timestamp_from_path(relative_path: Path) -> tuple[Optional[datetime], Optional[str]]:
    """Try the filename, then filename + parent folders (e.g. 2026-08-25/093618.jpg)."""
    value, name = parse_timestamp(relative_path.stem)
    if value is not None:
        return value, f"filename:{name}"
    # Folder holds the date, file holds the time
    time_match = TIME_ONLY.search(relative_path.stem)
    for parent in relative_path.parents:
        date_match = DATE_ONLY.search(parent.name)
        if date_match and time_match:
            value = _dt(*date_match.groups(), *time_match.groups())
            if _plausible(value):
                return value, "folder_date+filename_time"
    value, name = parse_timestamp(relative_path.as_posix())
    if value is not None:
        return value, f"path:{name}"
    return None, None


def filename_signature(stem: str) -> str:
    """Generalise a filename so files with the same naming convention group together.

    'TFZ-JJ-UP49-01_20260825_093618' -> 'AAA-AA-AA##-##_########_######'
    """
    signature = re.sub(r"\d", "#", stem)
    signature = re.sub(r"[A-Za-z]", "A", signature)
    return signature


def strip_timestamp(stem: str) -> str:
    """Remove the first timestamp-looking chunk from a filename, leaving the camera part."""
    for _name, regex, _build in TIMESTAMP_PATTERNS:
        match = regex.search(stem)
        if match:
            stem = stem[: match.start()] + stem[match.end():]
            break
    return stem.strip("-_. ") or ""
