"""Unit tests for ground station antenna scheduling (OR-Tools CP-SAT, DP, Greedy)."""

from collections import Counter
from datetime import datetime, timezone
from spaceops.astrodynamics import PassPredictor, parse_tle_file
from spaceops.ground_station import (
    AntennaConfig,
    FairnessConfig,
    compare_algorithms,
    is_slew_feasible,
    solve_schedule,
)


def test_cpsat_and_comparison_invariants():
    tles = parse_tle_file("space-ops-unified/data/snapshot_2026-08-25.txt")
    start = datetime(2026, 8, 25, 0, 0, 0, tzinfo=timezone.utc)
    all_passes = []
    for s in tles[:8]:
        pred = PassPredictor(s, "hyderabad", 17.44, 78.47, 540.0)
        all_passes.extend(pred.predict_passes(start, 24.0))

    antenna = AntennaConfig()
    results = compare_algorithms(all_passes, antenna=antenna)
    by_name = {r.algorithm: r for r in results}

    cpsat_res = by_name["exact_cpsat"]
    assert cpsat_res.proved_optimal is True
    assert cpsat_res.optimality_gap_pct == 0.0

    for res in results:
        assert res.total_value <= cpsat_res.total_value + 1e-6
        contacts = res.scheduled_contacts
        for i in range(len(contacts) - 1):
            assert is_slew_feasible(contacts[i], contacts[i + 1], antenna)


def test_fairness_cap_respected():
    tles = parse_tle_file("space-ops-unified/data/snapshot_2026-08-25.txt")
    start = datetime(2026, 8, 25, 0, 0, 0, tzinfo=timezone.utc)
    all_passes = []
    for s in tles[:6]:
        pred = PassPredictor(s, "svalbard", 78.22, 15.40, 450.0)
        all_passes.extend(pred.predict_passes(start, 24.0))

    res = solve_schedule(
        all_passes,
        antenna=AntennaConfig(),
        algorithm="exact_cpsat",
        fairness=FairnessConfig(max_contacts_per_satellite_per_day=2),
    )
    counts = Counter(c.norad_id for c in res.scheduled_contacts)
    assert all(v <= 2 for v in counts.values())
