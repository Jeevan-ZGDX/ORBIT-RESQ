"""Unit tests for Argus-RL Gymnasium environment, PPO policy, and spacecraft bus."""

from pathlib import Path
from datetime import datetime, timezone
from spaceops.astrodynamics import PassPredictor, parse_tle_file
from spaceops.ground_station import solve_schedule
from spaceops.spacecraft import (
    EOSchedulingEnv,
    ImagingTarget,
    LookaheadAutonomousPolicy,
    PPOAutonomyPolicy,
    SpacecraftBus,
    SpacecraftConfig,
    SpacecraftSimulator,
    TargetCatalog,
)


def test_gymnasium_eo_env():
    env = EOSchedulingEnv(num_opportunities=50, seed=42)
    obs, info = env.reset(seed=42)
    assert obs.shape == (15,)
    assert info["num_targets"] == 50

    done = False
    while not done:
        obs, reward, term, trunc, info = env.step(1)
        assert obs.shape == (15,)
        done = term or trunc
    assert "total_value" in info


def test_bus_power_and_storage_dynamics():
    cfg = SpacecraftConfig(battery_capacity_wh=100.0, initial_battery_pct=50.0)
    bus = SpacecraftBus(cfg)

    state = bus.step(dt_s=60.0, is_sunlit=True, image_action=False, in_downlink_pass=False)
    assert state.battery_soc_pct > 50.0

    soc_before = state.battery_soc_pct
    state2 = bus.step(dt_s=60.0, is_sunlit=False, image_action=True, in_downlink_pass=False)
    assert state2.battery_soc_pct < soc_before
    assert state2.images_captured == 1


def test_lookahead_agent_decision_and_sim():
    cfg = SpacecraftConfig(battery_capacity_wh=100.0, initial_battery_pct=25.0)
    bus = SpacecraftBus(cfg)
    policy = LookaheadAutonomousPolicy()

    t_low = ImagingTarget("T1", 0.0, 0.0, priority=0.2, cloud_prob=0.8, data_size_gb=10.0, description="Low")
    assert not policy.decide(t_low, bus.state, [], cfg)

    t_high = ImagingTarget("T2", 0.0, 0.0, priority=0.9, cloud_prob=0.1, data_size_gb=5.0, description="High")
    assert policy.decide(t_high, bus.state, [], cfg)

    tles = parse_tle_file("space-ops-unified/data/snapshot_2026-08-25.txt")
    sat = tles[0]
    start = datetime(2026, 8, 25, 0, 0, 0, tzinfo=timezone.utc)
    passes = PassPredictor(sat, "hyderabad", 17.44, 78.47, 540.0).predict_passes(start, 24.0)
    sched = solve_schedule(passes, algorithm="exact_cpsat")
    targets = TargetCatalog.generate_random_targets(count=20, seed=7)
    res = SpacecraftSimulator(sat, policy=policy).run_simulation(start, 24.0, 60.0, sched.scheduled_contacts, targets)
    assert res.targets_imaged > 0
    assert len(res.telemetry_history) > 100


def test_trained_ppo_policy_in_simulator():
    ppo_path = Path("space-ops-unified/models/ppo_eo.zip")
    assert ppo_path.exists()
    policy = PPOAutonomyPolicy(model_path=ppo_path)

    tles = parse_tle_file("space-ops-unified/data/snapshot_2026-08-25.txt")
    sat = tles[0]
    start = datetime(2026, 8, 25, 0, 0, 0, tzinfo=timezone.utc)
    passes = PassPredictor(sat, "hyderabad", 17.44, 78.47, 540.0).predict_passes(start, 24.0)
    sched = solve_schedule(passes, algorithm="exact_cpsat")
    targets = TargetCatalog.generate_random_targets(count=30, seed=42)
    res = SpacecraftSimulator(sat, policy=policy).run_simulation(start, 24.0, 60.0, sched.scheduled_contacts, targets)
    assert res.targets_imaged > 0
    assert res.total_value_captured > 0.0
