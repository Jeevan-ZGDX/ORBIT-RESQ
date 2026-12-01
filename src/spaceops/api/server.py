"""Unified FastAPI Mission Operations REST & WebSocket Server.

Serves:
  - PassBeacon-compatible live tracking, ground tracks, pass predictions & /ws/satellites
  - GSPS OR-Tools CP-SAT / DP / Greedy contact scheduling & algorithm comparison
  - Argus-RL PPO / Baseline autonomous spacecraft simulation
  - Telemanom Stacked LSTM + Non-Parametric Dynamic Thresholding telemetry audits
  - Built React 3D Globe + Operations Dashboard static assets
"""

from __future__ import annotations

import asyncio
import math
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from spaceops.astrodynamics import (
    OrbitPropagator,
    PassPredictor,
    TleRecord,
    load_timescale,
    parse_tle_file,
)
from spaceops.ground_station import (
    AntennaConfig,
    FairnessConfig,
    compare_algorithms,
    solve_schedule,
)
from spaceops.spacecraft import (
    FCFSPolicy,
    GreedyValueDensityPolicy,
    LookaheadAutonomousPolicy,
    PPOAutonomyPolicy,
    RandomPolicy,
    SpacecraftSimulator,
    TargetCatalog,
)
from spaceops.telemetry import (
    DetectorConfig,
    TelemetryMonitoringEngine,
    extract_telemetry_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TLE_PATH = PROJECT_ROOT / "data" / "snapshot_2026-08-25.txt"
DEFAULT_PPO_PATH = PROJECT_ROOT / "models" / "ppo_eo.zip"
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"

STATIONS_DEF: dict[str, dict[str, Any]] = {
    "hyderabad": {"name": "Hyderabad Ground Station (ISRO/NRSC)", "lat": 17.44, "lon": 78.47, "alt": 540.0},
    "svalbard": {"name": "Svalbard Satellite Station (KSAT)", "lat": 78.22, "lon": 15.40, "alt": 450.0},
    "fairbanks": {"name": "Fairbanks Ground Station (NOAA/NASA)", "lat": 64.84, "lon": -147.72, "alt": 130.0},
    "singapore": {"name": "Singapore Equatorial Station", "lat": 1.35, "lon": 103.82, "alt": 15.0},
}


class MissionState:
    """Holds loaded TLE catalog, precomputed SGP4 propagators, ground tracks, and pass cache."""

    def __init__(self, tle_path: Path = DEFAULT_TLE_PATH, hours: float = 24.0, min_elevation: float = 10.0):
        self.tle_path = tle_path
        self.hours = hours
        self.min_elevation = min_elevation
        self.timescale = load_timescale()
        self.generation = uuid4().hex
        self.generated_at = datetime.now(timezone.utc)
        self.satellites: dict[str, dict[str, Any]] = {}
        self.passes_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._load_catalog()

    def _load_catalog(self) -> None:
        if not self.tle_path.exists():
            return
        tles = parse_tle_file(self.tle_path)
        now = datetime.now(timezone.utc)
        self.generated_at = now
        self.generation = uuid4().hex
        self.satellites.clear()
        self.passes_cache.clear()

        for tle in tles:
            sid = str(tle.norad_id)
            prop = OrbitPropagator(tle, timescale=self.timescale)
            track = prop.compute_ground_track(now, hours=self.hours, step_seconds=60)
            self.satellites[sid] = {
                "id": sid,
                "norad_id": tle.norad_id,
                "name": tle.name,
                "color": tle.color,
                "tle": tle,
                "propagator": prop,
                "track": track,
                "period_minutes": round(tle.period_minutes, 2),
                "inclination_deg": tle.inclination_deg,
                "altitude_km": round(tle.semi_major_axis_km - 6378.137, 1),
                "tle_line1": tle.line1,
                "tle_line2": tle.line2,
                "tle_epoch": tle.epoch_datetime.isoformat(),
                "tle_source": tle.source,
                "warnings": [tle.warning] if tle.warning else [],
                "generated_at": now.isoformat(),
            }

    def get_positions(self, now: Optional[datetime] = None) -> list[dict[str, Any]]:
        now = now or datetime.now(timezone.utc)
        out = []
        for sid, entry in self.satellites.items():
            ssp = entry["propagator"].get_sub_satellite_point(now)
            if all(math.isfinite(x) for x in (ssp.latitude_deg, ssp.longitude_deg, ssp.altitude_km, ssp.velocity_km_s)):
                out.append({
                    "id": sid,
                    "name": entry["name"],
                    "color": entry["color"],
                    "lat": round(ssp.latitude_deg, 4),
                    "lon": round(ssp.longitude_deg, 4),
                    "alt": round(ssp.altitude_km, 2),
                    "velocity": round(ssp.velocity_km_s, 3),
                })
        return out

    def get_status(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "generated_at": self.generated_at.isoformat(),
            "loaded": len(self.satellites),
            "errors": {},
            "pass_errors": {},
            "warnings": {k: v["warnings"] for k, v in self.satellites.items() if v["warnings"]},
            "refresh_error": None,
            "hours": self.hours,
            "refresh_seconds": 300,
            "min_elevation": self.min_elevation,
        }

    def get_passes_for_sat(self, sat_id: str, station_id: str) -> list[dict[str, Any]]:
        key = (sat_id, station_id)
        if key in self.passes_cache:
            return self.passes_cache[key]

        if sat_id not in self.satellites:
            raise HTTPException(status_code=404, detail=f"Satellite {sat_id} not found")
        if station_id not in STATIONS_DEF:
            raise HTTPException(status_code=404, detail=f"Unknown ground station {station_id}")

        sta = STATIONS_DEF[station_id]
        tle = self.satellites[sat_id]["tle"]
        now = datetime.now(timezone.utc)
        pred = PassPredictor(tle, station_id, sta["lat"], sta["lon"], sta["alt"], min_elevation_deg=self.min_elevation)
        events = pred.predict_passes(now, duration_hours=self.hours)

        formatted = [
            {
                "satellite_name": p.satellite_name,
                "norad_id": p.norad_id,
                "station_id": p.station_id,
                "aos": p.aos.strftime("%Y-%m-%d %H:%M:%S"),
                "tca": p.pca.strftime("%Y-%m-%d %H:%M:%S"),
                "los": p.los.strftime("%Y-%m-%d %H:%M:%S"),
                "aos_iso": p.aos.isoformat(),
                "los_iso": p.los.isoformat(),
                "aos_lat": round(p.aos_lat_deg, 4),
                "aos_lon": round(p.aos_lon_deg, 4),
                "tca_lat": round(p.pca_lat_deg, 4),
                "tca_lon": round(p.pca_lon_deg, 4),
                "los_lat": round(p.los_lat_deg, 4),
                "los_lon": round(p.los_lon_deg, 4),
                "rise_az": round(p.aos_azimuth_deg, 1),
                "set_az": round(p.los_azimuth_deg, 1),
                "duration": int(round(p.duration_s)),
                "duration_s": round(p.duration_s, 1),
                "max_elevation": round(p.max_elevation_deg, 2),
                "max_elevation_deg": round(p.max_elevation_deg, 2),
                "min_range_km": round(p.min_range_km, 1),
                "max_doppler_hz": round(p.max_doppler_hz, 1),
                "quality": p.quality,
            }
            for p in events
        ]
        self.passes_cache[key] = formatted
        return formatted


def _select_policy(policy_name: str):
    key = policy_name.lower()
    if key == "ppo":
        return PPOAutonomyPolicy(model_path=DEFAULT_PPO_PATH, auto_train_timesteps=20_480)
    if key == "greedy":
        return GreedyValueDensityPolicy()
    if key == "fcfs":
        return FCFSPolicy()
    if key == "random":
        return RandomPolicy()
    return LookaheadAutonomousPolicy()


def create_app(tle_path: Path = DEFAULT_TLE_PATH) -> FastAPI:
    state = MissionState(tle_path=tle_path)
    clients: set[WebSocket] = set()

    async def broadcast_positions() -> None:
        while True:
            if clients:
                payload = {
                    "type": "positions",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "data": state.get_positions(),
                    "status": state.get_status(),
                }
                for ws in tuple(clients):
                    try:
                        await asyncio.wait_for(ws.send_json(payload), timeout=3.0)
                    except Exception:
                        clients.discard(ws)
            await asyncio.sleep(1.0)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        task = asyncio.create_task(broadcast_positions())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(
        title="SpaceOps Unified Mission Operations API",
        description="Unified Aerospace Platform: PassBeacon + GSPS + Argus-RL + NASA Telemanom",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.mission = state

    @app.get("/api/health")
    def health():
        return {
            "status": "healthy",
            "service": "SpaceOps-Unified",
            "version": "2.0.0",
            "loaded": len(state.satellites),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/api/status")
    def status():
        return state.get_status()

    @app.get("/api/stations")
    def get_stations():
        return [{"id": k, "alt_m": v["alt"], **v} for k, v in STATIONS_DEF.items()]

    @app.get("/api/satellites")
    def get_satellites():
        return [
            {
                "id": entry["id"],
                "norad_id": entry["norad_id"],
                "name": entry["name"],
                "color": entry["color"],
                "inclination_deg": entry["inclination_deg"],
                "period_minutes": entry["period_minutes"],
                "altitude_km": entry["altitude_km"],
            }
            for entry in state.satellites.values()
        ]

    @app.get("/api/satellites/{sat_id}")
    def get_satellite_detail(sat_id: str):
        if sat_id not in state.satellites:
            raise HTTPException(status_code=404, detail=f"Satellite {sat_id} not found")
        entry = state.satellites[sat_id]
        ssp = entry["propagator"].get_sub_satellite_point(datetime.now(timezone.utc))
        return {
            "id": entry["id"],
            "norad_id": entry["norad_id"],
            "name": entry["name"],
            "color": entry["color"],
            "track": entry["track"],
            "period_minutes": entry["period_minutes"],
            "inclination_deg": entry["inclination_deg"],
            "altitude_km": entry["altitude_km"],
            "tle_line1": entry["tle_line1"],
            "tle_line2": entry["tle_line2"],
            "tle_epoch": entry["tle_epoch"],
            "tle_source": entry["tle_source"],
            "warnings": entry["warnings"],
            "generated_at": entry["generated_at"],
            "lat": round(ssp.latitude_deg, 4),
            "lon": round(ssp.longitude_deg, 4),
            "alt": round(ssp.altitude_km, 2),
            "velocity": round(ssp.velocity_km_s, 3),
        }

    @app.get("/api/passes/{sat_id}")
    def get_satellite_passes(sat_id: str, gs: str = "hyderabad"):
        passes = state.get_passes_for_sat(sat_id, gs)
        entry = state.satellites[sat_id]
        return {
            "satellite_id": sat_id,
            "ground_station": gs,
            "generated_at": entry["generated_at"],
            "passes": passes,
            "warnings": entry["warnings"],
        }

    @app.get("/api/passes")
    def get_all_passes(station_id: str = "hyderabad", norad_id: Optional[int] = None, duration_hours: float = 24.0):
        if station_id not in STATIONS_DEF:
            raise HTTPException(status_code=404, detail=f"Station '{station_id}' not found.")
        sta = STATIONS_DEF[station_id]
        start = datetime.now(timezone.utc)
        entries = list(state.satellites.values())
        if norad_id is not None:
            entries = [e for e in entries if e["norad_id"] == norad_id]
            if not entries:
                raise HTTPException(status_code=404, detail=f"NORAD ID {norad_id} not found.")

        all_passes = []
        for entry in entries:
            pred = PassPredictor(entry["tle"], station_id, sta["lat"], sta["lon"], sta["alt"])
            for p in pred.predict_passes(start, duration_hours=duration_hours):
                all_passes.append({
                    "satellite_name": p.satellite_name,
                    "norad_id": p.norad_id,
                    "station_id": p.station_id,
                    "aos": p.aos.isoformat(),
                    "pca": p.pca.isoformat(),
                    "los": p.los.isoformat(),
                    "duration_s": round(p.duration_s, 1),
                    "max_elevation_deg": round(p.max_elevation_deg, 1),
                    "min_range_km": round(p.min_range_km, 1),
                    "quality": p.quality,
                })
        all_passes.sort(key=lambda x: x["aos"])
        return {"total_passes": len(all_passes), "passes": all_passes}

    def _predict_raw_passes(station_id: str, duration_hours: float) -> list:
        if station_id not in STATIONS_DEF:
            raise HTTPException(status_code=404, detail=f"Station '{station_id}' not found.")
        sta = STATIONS_DEF[station_id]
        start = datetime.now(timezone.utc)
        raw = []
        for entry in state.satellites.values():
            pred = PassPredictor(entry["tle"], station_id, sta["lat"], sta["lon"], sta["alt"])
            raw.extend(pred.predict_passes(start, duration_hours=duration_hours))
        return raw

    @app.get("/api/schedule")
    def get_schedule(
        station_id: str = "hyderabad",
        algorithm: str = "exact_cpsat",
        duration_hours: float = 24.0,
        max_per_sat: Optional[int] = Query(default=None, ge=1),
    ):
        raw_passes = _predict_raw_passes(station_id, duration_hours)
        fairness = FairnessConfig(max_contacts_per_satellite_per_day=max_per_sat)
        res = solve_schedule(
            raw_passes,
            antenna=AntennaConfig(),
            algorithm=algorithm,
            fairness=fairness,
            horizon_seconds=duration_hours * 3600.0,
        )
        return {
            "station_id": station_id,
            "algorithm": res.algorithm,
            "proved_optimal": res.proved_optimal,
            "total_value": res.total_value,
            "total_contact_seconds": res.total_contact_seconds,
            "antenna_utilization_pct": res.antenna_utilization_pct,
            "distinct_satellites_served": res.distinct_satellites_served,
            "wall_clock_s": res.wall_clock_s,
            "scheduled_contacts": [
                {
                    "satellite": c.satellite_name,
                    "norad_id": c.norad_id,
                    "aos": c.pass_event.aos.isoformat(),
                    "los": c.pass_event.los.isoformat(),
                    "duration_s": round(c.duration_s, 1),
                    "max_elevation_deg": round(c.max_elevation_deg, 1),
                    "aos_azimuth_deg": round(c.pass_event.aos_azimuth_deg, 1),
                    "los_azimuth_deg": round(c.pass_event.los_azimuth_deg, 1),
                    "value": round(c.value, 1),
                }
                for c in res.scheduled_contacts
            ],
        }

    @app.get("/api/schedule/compare")
    def get_schedule_comparison(
        station_id: str = "hyderabad",
        duration_hours: float = 24.0,
        max_per_sat: Optional[int] = Query(default=None, ge=1),
    ):
        raw_passes = _predict_raw_passes(station_id, duration_hours)
        fairness = FairnessConfig(max_contacts_per_satellite_per_day=max_per_sat)
        results = compare_algorithms(
            raw_passes,
            antenna=AntennaConfig(),
            fairness=fairness,
            horizon_seconds=duration_hours * 3600.0,
        )
        return {
            "station_id": station_id,
            "candidate_passes": len(raw_passes),
            "comparisons": [
                {
                    "algorithm": r.algorithm,
                    "contacts_scheduled": len(r.scheduled_contacts),
                    "total_contact_seconds": r.total_contact_seconds,
                    "total_value": r.total_value,
                    "antenna_utilization_pct": r.antenna_utilization_pct,
                    "distinct_satellites_served": r.distinct_satellites_served,
                    "wall_clock_s": r.wall_clock_s,
                    "proved_optimal": r.proved_optimal,
                    "optimality_gap_pct": r.optimality_gap_pct,
                }
                for r in results
            ],
        }

    @app.get("/api/simulate")
    def run_spacecraft_sim(
        sat_id: str = "25544",
        station_id: str = "hyderabad",
        policy: str = "ppo",
        duration_hours: float = 24.0,
        num_targets: int = 40,
    ):
        if sat_id not in state.satellites:
            sat_id = next(iter(state.satellites.keys()))
        if station_id not in STATIONS_DEF:
            raise HTTPException(status_code=404, detail=f"Station '{station_id}' not found.")

        sta = STATIONS_DEF[station_id]
        tle = state.satellites[sat_id]["tle"]
        start = datetime.now(timezone.utc)
        pred = PassPredictor(tle, station_id, sta["lat"], sta["lon"], sta["alt"])
        passes = pred.predict_passes(start, duration_hours=duration_hours)
        sched = solve_schedule(passes, antenna=AntennaConfig(), algorithm="exact_cpsat")

        targets = TargetCatalog.generate_random_targets(count=num_targets, seed=42)
        agent_policy = _select_policy(policy)
        sim = SpacecraftSimulator(tle, policy=agent_policy)
        res = sim.run_simulation(start, duration_hours, 30.0, sched.scheduled_contacts, targets)

        # Downsample telemetry series for UI plotting (~200 points)
        stride = max(1, len(res.telemetry_history) // 200)
        sampled = res.telemetry_history[::stride]
        return {
            "satellite": res.satellite_name,
            "norad_id": tle.norad_id,
            "station_id": station_id,
            "policy": policy,
            "scheduled_downlinks": len(sched.scheduled_contacts),
            "targets_encountered": res.targets_encountered,
            "targets_imaged": res.targets_imaged,
            "total_value_captured": res.total_value_captured,
            "total_data_generated_gb": res.total_data_generated_gb,
            "total_data_downlinked_gb": res.total_data_downlinked_gb,
            "final_battery_soc_pct": res.final_battery_soc_pct,
            "final_ssmm_occupancy_pct": res.final_ssmm_occupancy_pct,
            "timeseries": [
                {
                    "t": s.timestamp_iso,
                    "battery_soc": s.battery_soc_pct,
                    "ssmm_pct": s.ssmm_occupancy_pct,
                    "bus_voltage": s.bus_voltage_v,
                    "payload_temp": s.payload_temp_c,
                    "is_imaging": s.is_imaging,
                    "is_downlinking": s.is_downlinking,
                }
                for s in sampled
            ],
        }

    @app.get("/api/telemetry/audit")
    def run_telemetry_audit(
        sat_id: str = "25544",
        station_id: str = "hyderabad",
        policy: str = "ppo",
        inject_faults: bool = True,
        use_lstm: bool = True,
    ):
        if sat_id not in state.satellites:
            sat_id = next(iter(state.satellites.keys()))
        sta = STATIONS_DEF.get(station_id, STATIONS_DEF["hyderabad"])
        tle = state.satellites[sat_id]["tle"]
        start = datetime.now(timezone.utc)
        pred = PassPredictor(tle, station_id, sta["lat"], sta["lon"], sta["alt"])
        passes = pred.predict_passes(start, duration_hours=24.0)
        sched = solve_schedule(passes, antenna=AntennaConfig(), algorithm="exact_cpsat")

        targets = TargetCatalog.generate_random_targets(count=40, seed=42)
        sim = SpacecraftSimulator(tle, policy=_select_policy(policy))
        res = sim.run_simulation(start, 24.0, 30.0, sched.scheduled_contacts, targets)

        dataset = extract_telemetry_dataset(res.telemetry_history, inject_faults=inject_faults)
        det_cfg = DetectorConfig(use_lstm=use_lstm, epochs=8)
        engine = TelemetryMonitoringEngine(config=det_cfg)
        audit = engine.analyze_dataset(dataset)

        stride = max(1, len(res.telemetry_history) // 240)
        return {
            "satellite": res.satellite_name,
            "detector_mode": "Stacked-LSTM + NDT" if use_lstm else "Rolling-Baseline + NDT",
            "system_status": audit.system_status,
            "total_anomalies_detected": audit.total_anomalies_detected,
            "true_positives": audit.true_positives,
            "false_positives": audit.false_positives,
            "false_negatives": audit.false_negatives,
            "precision": audit.precision,
            "recall": audit.recall,
            "f1_score": audit.f1_score,
            "injected_labels": [
                {
                    "channel_id": l.channel_id,
                    "start_index": l.start_index,
                    "end_index": l.end_index,
                    "type": l.anomaly_type,
                    "description": l.description,
                }
                for l in dataset.labels
            ],
            "channels": {
                ch: {
                    "status": rep.status,
                    "num_anomalies": rep.num_anomalies,
                    "peak_score": rep.peak_score,
                    "anomalies": [
                        {
                            "start_idx": a.start_idx,
                            "end_idx": a.end_idx,
                            "max_error": a.max_error,
                            "score": a.anomaly_score,
                            "type": a.sequence_type,
                        }
                        for a in rep.anomalies
                    ],
                    "series": [round(float(x), 3) for x in dataset.get_channel(ch)[::stride]],
                }
                for ch, rep in audit.channel_reports.items()
            },
        }

    async def _handle_ws(ws: WebSocket) -> None:
        await ws.accept()
        clients.add(ws)
        try:
            await ws.send_json({
                "type": "positions",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "data": state.get_positions(),
                "status": state.get_status(),
            })
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            clients.discard(ws)

    @app.websocket("/ws/satellites")
    async def ws_satellites(ws: WebSocket):
        await _handle_ws(ws)

    @app.websocket("/ws")
    async def ws_alias(ws: WebSocket):
        await _handle_ws(ws)

    if FRONTEND_DIST_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST_DIR, html=True), name="frontend")

    return app


app = create_app()
