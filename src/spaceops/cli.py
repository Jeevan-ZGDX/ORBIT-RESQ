"""SpaceOps Unified Command-Line Interface.

Provides CLI subcommands uniting:
  - PassBeacon + GSPS SGP4/Skyfield Pass Prediction (`predict`)
  - GSPS OR-Tools CP-SAT / DP / Greedy Contact Scheduling (`schedule`)
  - Argus-RL PPO Training & Spacecraft Simulation (`train-ppo`, `simulate`)
  - NASA JPL Telemanom Stacked LSTM + NDT Pipeline (`run-all`)
  - Unified FastAPI + React Operations Server (`serve`)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import click

from spaceops.astrodynamics import PassPredictor, parse_tle_file
from spaceops.ground_station import (
    AntennaConfig,
    FairnessConfig,
    compare_algorithms,
    solve_schedule,
)
from spaceops.spacecraft import (
    EOSchedulingEnv,
    FCFSPolicy,
    GreedyValueDensityPolicy,
    LookaheadAutonomousPolicy,
    PPOAutonomyPolicy,
    RandomPolicy,
    SpacecraftSimulator,
    TargetCatalog,
    train_ppo_agent,
)
from spaceops.telemetry import (
    DetectorConfig,
    TelemetryMonitoringEngine,
    extract_telemetry_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

STATIONS = {
    "hyderabad": {"name": "Hyderabad Ground Station", "lat": 17.44, "lon": 78.47, "alt": 540.0},
    "svalbard": {"name": "Svalbard KSAT Station", "lat": 78.22, "lon": 15.40, "alt": 450.0},
    "fairbanks": {"name": "Fairbanks Station", "lat": 64.84, "lon": -147.72, "alt": 130.0},
    "singapore": {"name": "Singapore Equatorial Station", "lat": 1.35, "lon": 103.82, "alt": 15.0},
}


def _resolve_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    if p.exists():
        return p
    alt = PROJECT_ROOT / rel_or_abs
    return alt if alt.exists() else p


def _build_policy(policy_name: str, model_path: Path):
    key = policy_name.lower()
    if key == "ppo":
        return PPOAutonomyPolicy(model_path=model_path)
    if key == "greedy":
        return GreedyValueDensityPolicy()
    if key == "fcfs":
        return FCFSPolicy()
    if key == "random":
        return RandomPolicy()
    return LookaheadAutonomousPolicy()


@click.group()
def cli():
    """SpaceOps Unified Mission Operations Platform."""
    pass


@cli.command("predict")
@click.option("--tle", "-t", default="data/snapshot_2026-08-25.txt", help="Path to TLE file.")
@click.option("--station", "-s", default="hyderabad", help="Ground station ID.")
@click.option("--hours", "-h", default=24.0, help="Prediction duration in hours.")
@click.option("--limit", "-n", default=10, help="Max passes to display.")
def cmd_predict(tle: str, station: str, hours: float, limit: int):
    """Predict satellite overflight passes using SGP4 + Skyfield + Brent root-finding."""
    path = _resolve_path(tle)
    if station not in STATIONS:
        click.echo(f"Error: Unknown station '{station}'. Valid: {list(STATIONS.keys())}", err=True)
        sys.exit(1)

    sta = STATIONS[station]
    tles = parse_tle_file(path)
    click.echo(f"Loaded {len(tles)} satellites from {path.name}. Computing SGP4 passes for {sta['name']} ({hours}h)...")

    start = datetime.now(timezone.utc)
    all_passes = []
    for s in tles:
        pred = PassPredictor(s, station, sta["lat"], sta["lon"], sta["alt"])
        all_passes.extend(pred.predict_passes(start, duration_hours=hours))

    all_passes.sort(key=lambda p: p.aos)
    click.echo(f"\nDiscovered {len(all_passes)} candidate passes. Showing first {min(limit, len(all_passes))}:\n")
    click.echo(f"{'SATELLITE':<20} {'AOS (UTC)':<26} {'LOS (UTC)':<26} {'MAX EL':<8} {'DUR (s)':<8} {'QUALITY'}")
    click.echo("-" * 105)
    for p in all_passes[:limit]:
        click.echo(
            f"{p.satellite_name[:19]:<20} {p.aos_iso[:25]:<26} {p.los_iso[:25]:<26} "
            f"{p.max_elevation_deg:5.1f}°  {p.duration_s:6.1f}s  {p.quality}"
        )


@cli.command("schedule")
@click.option("--tle", "-t", default="data/snapshot_2026-08-25.txt", help="Path to TLE file.")
@click.option("--station", "-s", default="hyderabad", help="Ground station ID.")
@click.option("--hours", "-h", default=24.0, help="Prediction duration in hours.")
@click.option("--algo", "-a", default="compare", help="Algorithm: exact_cpsat, greedy_eft, greedy_value_density, weighted_dp, or compare.")
@click.option("--max-per-sat", type=int, default=None, help="Optional daily per-satellite fairness cap.")
def cmd_schedule(tle: str, station: str, hours: float, algo: str, max_per_sat: Optional[int]):
    """Solve ground station contact scheduling under slew constraints (OR-Tools CP-SAT / DP / Greedy)."""
    path = _resolve_path(tle)
    if station not in STATIONS:
        click.echo(f"Error: Unknown station '{station}'.", err=True)
        sys.exit(1)

    sta = STATIONS[station]
    tles = parse_tle_file(path)
    start = datetime.now(timezone.utc)
    all_passes = []
    for s in tles:
        pred = PassPredictor(s, station, sta["lat"], sta["lon"], sta["alt"])
        all_passes.extend(pred.predict_passes(start, duration_hours=hours))

    antenna = AntennaConfig()
    fairness = FairnessConfig(max_contacts_per_satellite_per_day=max_per_sat)

    click.echo("\n================ Ground Station Antenna Pass Scheduler ================")
    click.echo(f"Station: {sta['name']} | Window: {hours}h | Overlapping Passes: {len(all_passes)}")
    click.echo(f"Antenna Slew: Az={antenna.slew_rate_az_deg_s}°/s, El={antenna.slew_rate_el_deg_s}°/s, Overhead={antenna.reconfiguration_overhead_s}s\n")

    results = (
        compare_algorithms(all_passes, antenna=antenna, fairness=fairness, horizon_seconds=hours * 3600.0)
        if algo == "compare"
        else [solve_schedule(all_passes, antenna=antenna, algorithm=algo, fairness=fairness, horizon_seconds=hours * 3600.0)]
    )

    click.echo(f"{'ALGORITHM':<22} {'SCHED':<7} {'VALUE':<10} {'GAP %':<8} {'UTIL %':<8} {'SATS':<6} {'OPT':<6} {'TIME'}")
    click.echo("-" * 82)
    for res in results:
        click.echo(
            f"{res.algorithm:<22} {len(res.scheduled_contacts):<7} {res.total_value:<10.2f} "
            f"{res.optimality_gap_pct:<8.2f} {res.antenna_utilization_pct:<8.2f} "
            f"{res.distinct_satellites_served:<6} {str(res.proved_optimal):<6} {res.wall_clock_s:.4f}s"
        )


@cli.command("train-ppo")
@click.option("--timesteps", default=120_000, help="Total PPO training timesteps.")
@click.option("--n-envs", default=4, help="Parallel Gymnasium environments.")
@click.option("--output", default="models/ppo_eo.zip", help="Output model zip path.")
def cmd_train_ppo(timesteps: int, n_envs: int, output: str):
    """Train Argus-RL PPO agent on Gymnasium EOSchedulingEnv."""
    out = PROJECT_ROOT / output if not Path(output).is_absolute() else Path(output)
    click.echo(f"Training Stable-Baselines3 PPO for {timesteps:,} timesteps across {n_envs} envs...")
    model = train_ppo_agent(timesteps=timesteps, n_envs=n_envs, save_path=out)
    env = EOSchedulingEnv(num_opportunities=200, seed=9000)
    obs, _ = env.reset(seed=9000)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(int(action))
        done = term or trunc
    click.echo(f"Saved PPO model to {out}")
    click.echo(f"Validation Episode -> Value: {info['total_value']:.2f} | Images: {info['images_taken']} | HP Missed: {info['high_priority_missed']}")


@cli.command("simulate")
@click.option("--tle", "-t", default="data/snapshot_2026-08-25.txt", help="Path to TLE file.")
@click.option("--sat-idx", default=0, help="Satellite index in TLE file.")
@click.option("--policy", default="ppo", help="Autonomy policy: ppo, lookahead, greedy, fcfs, random.")
@click.option("--hours", default=24.0, help="Simulation duration in hours.")
def cmd_simulate(tle: str, sat_idx: int, policy: str, hours: float):
    """Simulate on-board autonomous tasking, power, memory, and scheduled downlinks."""
    path = _resolve_path(tle)
    tles = parse_tle_file(path)
    sat = tles[sat_idx]
    start = datetime.now(timezone.utc)

    click.echo(f"\nSimulating Spacecraft Autonomy ({policy.upper()}) for {sat.name} (NORAD {sat.norad_id})...")
    sta = STATIONS["hyderabad"]
    pred = PassPredictor(sat, "hyderabad", sta["lat"], sta["lon"], sta["alt"])
    passes = pred.predict_passes(start, duration_hours=hours)
    schedule = solve_schedule(passes, algorithm="exact_cpsat")

    targets = TargetCatalog.generate_random_targets(count=35, seed=100)
    agent_policy = _build_policy(policy, PROJECT_ROOT / "models" / "ppo_eo.zip")
    sim = SpacecraftSimulator(sat, policy=agent_policy)
    res = sim.run_simulation(start, duration_hours=hours, step_seconds=30.0, scheduled_contacts=schedule.scheduled_contacts, targets=targets)

    click.echo("Simulation Complete:")
    click.echo(f"  • Earth Targets Encountered: {res.targets_encountered}")
    click.echo(f"  • Targets Imaged by Agent:   {res.targets_imaged} (Value Captured: {res.total_value_captured:.2f})")
    click.echo(f"  • SSMM Payload Data Gen:     {res.total_data_generated_gb:.1f} GB")
    click.echo(f"  • Data Downlinked to Ground: {res.total_data_downlinked_gb:.1f} GB")
    click.echo(f"  • Final Battery SOC:         {res.final_battery_soc_pct:.1f}%")
    click.echo(f"  • Final SSMM Occupancy:      {res.final_ssmm_occupancy_pct:.1f}%")
    click.echo(f"  • Telemetry Points Streamed: {len(res.telemetry_history)}")


@cli.command("run-all")
@click.option("--tle", "-t", default="data/snapshot_2026-08-25.txt", help="Path to TLE file.")
@click.option("--policy", default="ppo", help="On-board policy: ppo, lookahead, greedy.")
@click.option("--no-lstm", is_flag=True, help="Disable Telemanom LSTM and use rolling baseline.")
@click.option("--output", "-o", default="mission_report.json", help="Output artifact report path.")
def cmd_run_all(tle: str, policy: str, no_lstm: bool, output: str):
    """Execute the complete end-to-end mission pipeline (SGP4 -> CP-SAT -> PPO -> LSTM+NDT)."""
    path = _resolve_path(tle)
    tles = parse_tle_file(path)
    start = datetime(2026, 8, 25, 0, 0, 0, tzinfo=timezone.utc)
    sta = STATIONS["hyderabad"]

    click.echo("=== [Stage 1: Multi-Satellite Pass Prediction (Skyfield + SGP4 + Brentq)] ===")
    all_passes = []
    for s in tles:
        pred = PassPredictor(s, "hyderabad", sta["lat"], sta["lon"], sta["alt"])
        all_passes.extend(pred.predict_passes(start, duration_hours=24.0))
    click.echo(f"-> Calculated {len(all_passes)} candidate passes across {len(tles)} satellites.\n")

    click.echo("=== [Stage 2: Antenna Slew-Constrained Optimization (OR-Tools CP-SAT)] ===")
    antenna = AntennaConfig()
    sched_res = solve_schedule(all_passes, antenna=antenna, algorithm="exact_cpsat")
    click.echo(
        f"-> Scheduled {len(sched_res.scheduled_contacts)} contacts | Total Value: {sched_res.total_value} "
        f"| Util: {sched_res.antenna_utilization_pct}% | Proved Optimal: {sched_res.proved_optimal}\n"
    )

    click.echo(f"=== [Stage 3: On-Board Autonomy & Payload Operations (Argus-RL {policy.upper()})] ===")
    primary_sat = tles[0]
    targets = TargetCatalog.generate_random_targets(count=40, seed=42)
    agent_policy = _build_policy(policy, PROJECT_ROOT / "models" / "ppo_eo.zip")
    sim = SpacecraftSimulator(primary_sat, policy=agent_policy)
    sim_res = sim.run_simulation(start, 24.0, 30.0, sched_res.scheduled_contacts, targets)
    click.echo(f"-> Agent imaged {sim_res.targets_imaged}/{sim_res.targets_encountered} targets | Value Captured: {sim_res.total_value_captured}")
    click.echo(f"-> Downlinked {sim_res.total_data_downlinked_gb:.1f} GB data over scheduled passes.\n")

    click.echo(f"=== [Stage 4: Telemetry Anomaly Detection (NASA JPL Telemanom {'LSTM+NDT' if not no_lstm else 'NDT'})] ===")
    dataset = extract_telemetry_dataset(sim_res.telemetry_history, inject_faults=True)
    engine = TelemetryMonitoringEngine(DetectorConfig(use_lstm=not no_lstm, epochs=8))
    audit = engine.analyze_dataset(dataset)
    click.echo(
        f"-> System Status: {audit.system_status} | Anomalies: {audit.total_anomalies_detected} "
        f"(Precision={audit.precision*100:.1f}%, Recall={audit.recall*100:.1f}%)"
    )
    for ch, rep in audit.channel_reports.items():
        click.echo(f"   [{ch:<12}] Status={rep.status:<8} Count={rep.num_anomalies} PeakScore={rep.peak_score}")

    report_data = {
        "mission": "ARGUS-1 Unified Space Operations",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ground_station": sta,
        "total_satellites": len(tles),
        "total_candidate_passes": len(all_passes),
        "scheduler": {
            "algorithm": sched_res.algorithm,
            "proved_optimal": sched_res.proved_optimal,
            "scheduled_contacts": len(sched_res.scheduled_contacts),
            "total_value": sched_res.total_value,
            "antenna_utilization_pct": sched_res.antenna_utilization_pct,
        },
        "spacecraft_autonomy": {
            "satellite": primary_sat.name,
            "policy": policy,
            "targets_encountered": sim_res.targets_encountered,
            "targets_imaged": sim_res.targets_imaged,
            "value_captured": sim_res.total_value_captured,
            "data_downlinked_gb": sim_res.total_data_downlinked_gb,
            "final_battery_soc_pct": sim_res.final_battery_soc_pct,
        },
        "telemetry_audit": {
            "detector_mode": "Stacked-LSTM + NDT" if not no_lstm else "Rolling-Baseline + NDT",
            "system_status": audit.system_status,
            "total_anomalies_detected": audit.total_anomalies_detected,
            "precision": audit.precision,
            "recall": audit.recall,
            "f1_score": audit.f1_score,
            "channels": {
                k: {"status": v.status, "count": v.num_anomalies, "peak_score": v.peak_score}
                for k, v in audit.channel_reports.items()
            },
        },
    }

    out_path = Path(output)
    out_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    click.echo(f"\n[SUCCESS] Unified mission operations report written to {out_path.resolve()}")


@cli.command("serve")
@click.option("--host", default="0.0.0.0", help="Host interface.")
@click.option("--port", default=8000, help="Port to bind.")
def cmd_serve(host: str, port: int):
    """Start the FastAPI REST, WebSocket, and React UI Server."""
    import uvicorn
    from spaceops.api.server import app

    click.echo(f"Starting SpaceOps Unified Operations Server on http://{host}:{port} ...")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    cli()
