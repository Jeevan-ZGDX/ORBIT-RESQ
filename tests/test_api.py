"""Integration tests for the unified FastAPI Mission Operations API and React static bundle."""

from fastapi.testclient import TestClient
from spaceops.api.server import create_app


def test_api_endpoints_and_static_ui():
    app = create_app()
    client = TestClient(app)

    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["loaded"] == 21

    r = client.get("/api/stations")
    assert r.status_code == 200
    assert any(s["id"] == "hyderabad" for s in r.json())

    r = client.get("/api/satellites/25544")
    assert r.status_code == 200
    body = r.json()
    assert body["norad_id"] == 25544
    assert len(body["track"]["lats"]) > 100

    r = client.get("/api/passes/25544?gs=hyderabad")
    assert r.status_code == 200
    assert "passes" in r.json()

    r = client.get("/api/schedule/compare?station_id=hyderabad")
    assert r.status_code == 200
    algos = {row["algorithm"] for row in r.json()["comparisons"]}
    assert {"exact_cpsat", "weighted_dp", "greedy_eft", "greedy_value_density"} == algos

    r = client.get("/api/simulate?sat_id=25544&station_id=hyderabad&policy=lookahead&num_targets=20")
    assert r.status_code == 200
    assert r.json()["targets_imaged"] > 0

    r = client.get("/api/telemetry/audit?sat_id=25544&station_id=hyderabad&policy=lookahead&use_lstm=false")
    assert r.status_code == 200
    assert r.json()["recall"] == 1.0

    # Built React UI served at root
    r = client.get("/")
    assert r.status_code == 200
    assert "SpaceOps Unified" in r.text
