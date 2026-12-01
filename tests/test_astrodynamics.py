"""Unit tests for SpaceOps astrodynamics (Skyfield + SGP4 + Brentq)."""

from datetime import datetime, timezone
from spaceops.astrodynamics import (
    OrbitPropagator,
    PassPredictor,
    parse_tle_file,
    validate_tle_checksum,
)


def test_tle_parsing_and_checksum():
    tles = parse_tle_file("space-ops-unified/data/snapshot_2026-08-25.txt")
    assert len(tles) == 21
    sat = tles[0]
    assert sat.norad_id == 25544
    assert "ISS" in sat.name
    assert validate_tle_checksum(sat.line1)
    assert validate_tle_checksum(sat.line2)


def test_sgp4_ground_track_and_pass_prediction():
    tles = parse_tle_file("space-ops-unified/data/snapshot_2026-08-25.txt")
    sat = tles[0]
    start = datetime(2026, 8, 25, 0, 0, 0, tzinfo=timezone.utc)

    prop = OrbitPropagator(sat)
    track = prop.compute_ground_track(start, hours=2.0, step_seconds=60)
    assert len(track["lats"]) == 120
    assert len(track["lons"]) == 120

    pred = PassPredictor(sat, "hyderabad", 17.44, 78.47, 540.0, min_elevation_deg=10.0)
    passes = pred.predict_passes(start, duration_hours=24.0)

    assert len(passes) >= 1
    for p in passes:
        assert p.duration_s > 60.0
        assert p.max_elevation_deg >= 10.0
        assert p.aos < p.pca < p.los
        assert p.min_range_km > 300.0
        assert p.max_doppler_hz > 0.0
