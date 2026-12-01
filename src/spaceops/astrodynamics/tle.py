"""TLE parsing, checksum validation, epoch-age gating, and CelesTrak cached client.

Combines GSPS checksum/epoch validation with PassBeacon's cached/offline TLE loader.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Optional
from uuid import uuid4

import requests

logger = logging.getLogger("spaceops.tle")
_CACHE_LOCK = Lock()

SAT_COLORS = [
    "#38bdf8", "#a78bfa", "#4ade80", "#fbbf24", "#f472b6",
    "#fb7185", "#2dd4bf", "#f97316", "#60a5fa", "#c084fc",
]


@dataclass(frozen=True)
class TleRecord:
    name: str
    norad_id: int
    intl_designator: str
    epoch_year: int
    epoch_day: float
    epoch_datetime: datetime
    inclination_deg: float
    raan_deg: float
    eccentricity: float
    arg_perigee_deg: float
    mean_anomaly_deg: float
    mean_motion_rev_day: float
    bstar: float
    line1: str
    line2: str
    color: str = "#38bdf8"
    source: str = "file"
    warning: Optional[str] = None

    @property
    def period_minutes(self) -> float:
        if self.mean_motion_rev_day <= 0:
            return 0.0
        return 1440.0 / self.mean_motion_rev_day

    @property
    def semi_major_axis_km(self) -> float:
        mu = 398600.4418
        n_rad_s = self.mean_motion_rev_day * (2.0 * 3.141592653589793) / 86400.0
        return (mu / (n_rad_s ** 2)) ** (1.0 / 3.0)


def compute_tle_checksum(line: str) -> int:
    """Computes standard NORAD TLE line modulo-10 checksum."""
    total = 0
    for char in line[:68]:
        if char.isdigit():
            total += int(char)
        elif char == "-":
            total += 1
    return total % 10


def validate_tle_checksum(line: str) -> bool:
    if len(line.rstrip()) < 69:
        return False
    expected = compute_tle_checksum(line)
    try:
        actual = int(line[68])
        return expected == actual
    except ValueError:
        return False


def parse_tle_epoch(line1: str) -> tuple[int, float, datetime]:
    epoch_yr_short = int(line1[18:20].strip())
    epoch_year = 2000 + epoch_yr_short if epoch_yr_short < 57 else 1900 + epoch_yr_short
    epoch_day = float(line1[20:32].strip())
    base = datetime(epoch_year, 1, 1, tzinfo=timezone.utc)
    epoch_dt = base + timedelta(days=epoch_day - 1.0)
    return epoch_year, epoch_day, epoch_dt


def parse_bstar(raw_bstar: str) -> float:
    raw = raw_bstar.strip()
    if not raw or raw == "00000-0" or raw == "0":
        return 0.0
    m = re.match(r"([+-]?\d+)([+-]\d+)", raw)
    if m:
        mantissa = float(m.group(1)) / (10 ** len(m.group(1).lstrip("+-")))
        exp = int(m.group(2))
        return mantissa * (10 ** exp)
    return float(raw)


def check_epoch_age(
    epoch: datetime,
    target_time: datetime,
    warn_hours: float = 168.0,
) -> Optional[str]:
    """Checks TLE epoch staleness (matches GSPS & PassBeacon epoch warning gates)."""
    age_h = abs((target_time - epoch).total_seconds()) / 3600.0
    if age_h > warn_hours:
        return f"TLE epoch is {age_h:.1f} hours from target window; SGP4 accuracy degrades."
    return None


def _build_record(
    name: str,
    l1: str,
    l2: str,
    idx: int = 0,
    source: str = "file",
    warning: Optional[str] = None,
    validate_checksums: bool = True,
) -> TleRecord:
    if validate_checksums and (not validate_tle_checksum(l1) or not validate_tle_checksum(l2)):
        raise ValueError(f"TLE checksum validation failed for {name}")

    norad_id = int(l1[2:7].strip())
    intl = l1[9:17].strip()
    epoch_year, epoch_day, epoch_dt = parse_tle_epoch(l1)
    bstar = parse_bstar(l1[53:61])

    inc = float(l2[8:16].strip())
    raan = float(l2[17:25].strip())
    ecc = float("0." + l2[26:33].strip())
    arg_p = float(l2[34:42].strip())
    mean_m = float(l2[43:51].strip())
    mean_motion = float(l2[52:63].strip())

    return TleRecord(
        name=name,
        norad_id=norad_id,
        intl_designator=intl,
        epoch_year=epoch_year,
        epoch_day=epoch_day,
        epoch_datetime=epoch_dt,
        inclination_deg=inc,
        raan_deg=raan,
        eccentricity=ecc,
        arg_perigee_deg=arg_p,
        mean_anomaly_deg=mean_m,
        mean_motion_rev_day=mean_motion,
        bstar=bstar,
        line1=l1,
        line2=l2,
        color=SAT_COLORS[idx % len(SAT_COLORS)],
        source=source,
        warning=warning,
    )


def parse_tle_file(file_path: str | Path, validate_checksums: bool = True) -> list[TleRecord]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"TLE file not found: {path}")

    lines = [l.rstrip("\r\n") for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    records: list[TleRecord] = []

    i = 0
    while i < len(lines):
        if lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            name = f"SAT_{lines[i][2:7].strip()}"
            l1, l2 = lines[i], lines[i + 1]
            i += 2
        elif i + 2 < len(lines) and lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            name = lines[i].strip()
            l1, l2 = lines[i + 1], lines[i + 2]
            i += 3
        else:
            i += 1
            continue

        records.append(
            _build_record(
                name, l1, l2, idx=len(records), source="file", validate_checksums=validate_checksums
            )
        )

    return records


class TLECacheClient:
    """PassBeacon-style CelesTrak GP TLE client with atomic local caching and offline fallback."""

    def __init__(self, cache_dir: str | Path = "data/tle_cache", max_age_hours: float = 12.0, offline: bool = False):
        self.cache_dir = Path(cache_dir)
        self.max_age_hours = max_age_hours
        self.offline = offline

    def load_norad(self, norad_id: int, now: Optional[datetime] = None) -> TleRecord:
        now = now or datetime.now(timezone.utc)
        nid = str(int(norad_id))
        path = self.cache_dir / f"{nid}.json"
        cached = None
        age = 1e9

        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            fetched = datetime.fromisoformat(cached["fetched_at"])
            if fetched.tzinfo is None:
                raise ValueError("Missing timezone")
            age = (now - fetched).total_seconds() / 3600.0
        except (OSError, ValueError, KeyError, TypeError):
            cached = None

        if cached and (self.offline or 0.0 <= age < self.max_age_hours):
            warn = "Offline mode: using cached TLE." if self.offline else None
            return _build_record(
                cached["name"], cached["line1"], cached["line2"],
                source="offline cache" if self.offline else "cache",
                warning=warn,
            )

        if self.offline:
            raise ValueError(f"No offline TLE cache found for NORAD {nid}")

        try:
            resp = requests.get(
                "https://celestrak.org/NORAD/elements/gp.php",
                params={"CATNR": nid, "FORMAT": "TLE"},
                timeout=10,
            )
            resp.raise_for_status()
            lines = resp.text.strip().splitlines()
            if len(lines) < 3 or not lines[1].startswith("1 ") or not lines[2].startswith("2 "):
                raise ValueError("Invalid CelesTrak TLE response")
            entry = {
                "name": lines[0].strip(),
                "line1": lines[1].strip(),
                "line2": lines[2].strip(),
                "fetched_at": now.isoformat(),
            }
            with _CACHE_LOCK:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".{uuid4().hex}.tmp")
                tmp.write_text(json.dumps(entry, indent=2), encoding="utf-8")
                tmp.replace(path)
            return _build_record(entry["name"], entry["line1"], entry["line2"], source="celestrak")
        except (requests.RequestException, ValueError) as exc:
            if cached:
                logger.warning("CelesTrak fetch failed for %s (%s); using fallback cache", nid, exc)
                return _build_record(
                    cached["name"], cached["line1"], cached["line2"],
                    source="fallback cache",
                    warning=f"Download failed; using older cache: {exc}",
                )
            raise ValueError(f"Unable to load TLE for NORAD {nid}: {exc}") from exc
