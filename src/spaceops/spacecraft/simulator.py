"""Spacecraft orbit & payload mission execution simulator.

Connects vectorized SGP4 orbital propagation, target overflights, on-board agent
decisions (PPO or baselines), and scheduled ground station downlink passes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Sequence

import numpy as np
from skyfield.api import wgs84

from spaceops.astrodynamics.orbits import OrbitPropagator
from spaceops.astrodynamics.tle import TleRecord
from spaceops.ground_station.scheduler import Contact
from spaceops.spacecraft.agent import BaseAgentPolicy, LookaheadAutonomousPolicy
from spaceops.spacecraft.bus import SpacecraftBus, SpacecraftConfig
from spaceops.spacecraft.payload import ImagingTarget


@dataclass
class TelemetrySample:
    timestamp_iso: str
    epoch_s: float
    sat_lat_deg: float
    sat_lon_deg: float
    sat_alt_km: float
    battery_soc_pct: float
    bus_voltage_v: float
    solar_current_a: float
    total_current_a: float
    payload_temp_c: float
    ssmm_occupancy_pct: float
    is_sunlit: bool
    is_imaging: bool
    is_downlinking: bool
    active_station: str = ""
    target_id: str = ""


@dataclass
class MissionSimulationResult:
    satellite_name: str
    total_duration_hours: float
    targets_encountered: int
    targets_imaged: int
    total_value_captured: float
    total_data_generated_gb: float
    total_data_downlinked_gb: float
    final_battery_soc_pct: float
    final_ssmm_occupancy_pct: float
    telemetry_history: list[TelemetrySample]


class SpacecraftSimulator:
    def __init__(
        self,
        tle: TleRecord,
        bus_config: SpacecraftConfig = SpacecraftConfig(),
        policy: BaseAgentPolicy = LookaheadAutonomousPolicy(),
    ):
        self.tle = tle
        self.bus = SpacecraftBus(bus_config)
        self.policy = policy
        self.propagator = OrbitPropagator(tle)

    def _compute_sunlit_from_pos(self, sat_pos_km: np.ndarray) -> bool:
        """Cylindrical Earth shadow test in ECI."""
        sun_vec = np.array([1.0, 0.0, 0.0])
        r_sat = float(np.linalg.norm(sat_pos_km))
        proj = float(np.dot(sat_pos_km, sun_vec))
        if proj > 0.0:
            return True
        perp_dist = math.sqrt(max(0.0, r_sat ** 2 - proj ** 2))
        return perp_dist > 6378.137

    def is_sunlit(self, dt: datetime) -> bool:
        pos_eci, _ = self.propagator.propagate_eci(dt)
        return self._compute_sunlit_from_pos(pos_eci)

    def run_simulation(
        self,
        start_time: datetime,
        duration_hours: float,
        step_seconds: float,
        scheduled_contacts: Sequence[Contact],
        targets: Sequence[ImagingTarget],
    ) -> MissionSimulationResult:
        if start_time.tzinfo is None:
            start_time = start_time.replace(tzinfo=timezone.utc)

        n_steps = int((duration_hours * 3600.0) // step_seconds) + 1
        dts = [start_time + timedelta(seconds=i * step_seconds) for i in range(n_steps)]

        # Vectorized SGP4 propagation across all simulation steps
        sf_times = self.propagator.ts.from_datetimes(dts)
        geocentric = self.propagator.vector_fn.at(sf_times)
        pos_eci_all = np.array(geocentric.position.km, dtype=float)  # shape (3, N)
        subpoints = wgs84.subpoint(geocentric)
        lats = subpoints.latitude.degrees
        lons = subpoints.longitude.degrees
        alts = subpoints.elevation.km

        target_list = list(targets)
        history: list[TelemetrySample] = []
        imaged_count = 0
        total_val = 0.0
        data_gen_gb = 0.0

        downlink_intervals = [
            (c.aos_epoch_s, c.los_epoch_s, c.pass_event.station_id)
            for c in scheduled_contacts
        ]

        target_idx = 0
        target_interval_steps = max(1, (n_steps - 1) // max(1, len(target_list)))
        for step_i, t_curr in enumerate(dts):
            t_epoch = t_curr.timestamp()
            sunlit = self._compute_sunlit_from_pos(pos_eci_all[:, step_i])

            in_downlink = False
            active_station = ""
            for aos_s, los_s, sta_id in downlink_intervals:
                if aos_s <= t_epoch <= los_s:
                    in_downlink = True
                    active_station = sta_id
                    break

            image_action = False
            current_target_id = ""
            if target_idx < len(target_list) and (step_i % target_interval_steps == 0):
                target = target_list[target_idx]
                lookahead = target_list[target_idx + 1: target_idx + 5]
                should_image = self.policy.decide(target, self.bus.state, lookahead, self.bus.config)
                if should_image:
                    image_action = True
                    current_target_id = target.target_id
                    imaged_count += 1
                    total_val += target.effective_value
                    data_gen_gb += target.data_size_gb
                target_idx += 1

            state = self.bus.step(
                dt_s=step_seconds,
                is_sunlit=sunlit,
                image_action=image_action,
                in_downlink_pass=in_downlink,
            )

            history.append(
                TelemetrySample(
                    timestamp_iso=t_curr.isoformat(),
                    epoch_s=t_epoch,
                    sat_lat_deg=round(float(lats[step_i]), 3),
                    sat_lon_deg=round(float(lons[step_i]), 3),
                    sat_alt_km=round(float(alts[step_i]), 1),
                    battery_soc_pct=round(state.battery_soc_pct, 2),
                    bus_voltage_v=round(state.bus_voltage_v, 2),
                    solar_current_a=round(state.solar_current_a, 2),
                    total_current_a=round(state.total_current_a, 2),
                    payload_temp_c=round(state.payload_temp_c, 2),
                    ssmm_occupancy_pct=round(state.ssmm_occupancy_pct, 2),
                    is_sunlit=state.is_sunlit,
                    is_imaging=state.is_imaging,
                    is_downlinking=state.is_downlinking,
                    active_station=active_station,
                    target_id=current_target_id,
                )
            )

        return MissionSimulationResult(
            satellite_name=self.tle.name,
            total_duration_hours=duration_hours,
            targets_encountered=target_idx,
            targets_imaged=imaged_count,
            total_value_captured=round(total_val, 2),
            total_data_generated_gb=round(data_gen_gb, 1),
            total_data_downlinked_gb=round(self.bus.state.total_data_downlinked_gb, 1),
            final_battery_soc_pct=round(self.bus.state.battery_soc_pct, 2),
            final_ssmm_occupancy_pct=round(self.bus.state.ssmm_occupancy_pct, 2),
            telemetry_history=history,
        )
