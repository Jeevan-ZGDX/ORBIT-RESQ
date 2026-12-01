"""Spacecraft multi-channel telemetry streamer and fault injector.

Transforms raw spacecraft physical states into labeled telemetry channels
and supports controllable synthetic anomaly injection for detector evaluation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from spaceops.spacecraft.simulator import TelemetrySample


@dataclass
class AnomalyLabel:
    channel_id: str
    start_index: int
    end_index: int
    anomaly_type: str        # 'point', 'contextual', 'drift'
    description: str


class TelemetryChannelDataset:
    def __init__(
        self,
        channels: dict[str, np.ndarray],
        timestamps: list[str],
        labels: list[AnomalyLabel] = None
    ):
        self.channels = channels
        self.timestamps = timestamps
        self.labels = labels or []

    @property
    def channel_names(self) -> list[str]:
        return list(self.channels.keys())

    def get_channel(self, name: str) -> np.ndarray:
        return self.channels[name]


def extract_telemetry_dataset(
    samples: Sequence[TelemetrySample],
    inject_faults: bool = False,
    seed: int = 42
) -> TelemetryChannelDataset:
    """Extracts synchronized multivariate sensor channels from telemetry history."""
    n = len(samples)
    timestamps = [s.timestamp_iso for s in samples]

    soc = np.array([s.battery_soc_pct for s in samples], dtype=float)
    volt = np.array([s.bus_voltage_v for s in samples], dtype=float)
    sol_curr = np.array([s.solar_current_a for s in samples], dtype=float)
    tot_curr = np.array([s.total_current_a for s in samples], dtype=float)
    temp = np.array([s.payload_temp_c for s in samples], dtype=float)
    ssmm = np.array([s.ssmm_occupancy_pct for s in samples], dtype=float)

    labels: list[AnomalyLabel] = []

    if inject_faults and n > 500:
        rng = random.Random(seed)

        # Fault 1: Thermal excursion on optical payload (contextual anomaly)
        t_start1 = int(n * 0.35)
        t_end1 = t_start1 + 80
        temp[t_start1:t_end1] += np.linspace(15.0, 28.0, t_end1 - t_start1)
        labels.append(AnomalyLabel(
            channel_id="PAYLOAD_TEMP",
            start_index=t_start1,
            end_index=t_end1,
            anomaly_type="contextual",
            description="Payload thermal radiator blockage resulting in 28C temperature excursion"
        ))

        # Fault 2: Battery bus voltage collapse (point/contextual anomaly)
        t_start2 = int(n * 0.70)
        t_end2 = t_start2 + 50
        volt[t_start2:t_end2] -= 6.5
        labels.append(AnomalyLabel(
            channel_id="BUS_VOLT",
            start_index=t_start2,
            end_index=t_end2,
            anomaly_type="contextual",
            description="Bus regulator drop-out causing 6.5V bus voltage drop"
        ))

        # Fault 3: Single Event Upset (SEU) sensor spike
        idx_spike = int(n * 0.85)
        soc[idx_spike] = 5.0 # sudden drop to 5% for one step
        labels.append(AnomalyLabel(
            channel_id="BAT_SOC",
            start_index=idx_spike,
            end_index=idx_spike + 1,
            anomaly_type="point",
            description="SEU radiation bit-flip in battery fuel gauge telemetry"
        ))

    channels = {
        "BAT_SOC": soc,
        "BUS_VOLT": volt,
        "SOLAR_CURR": sol_curr,
        "TOTAL_CURR": tot_curr,
        "PAYLOAD_TEMP": temp,
        "SSMM_BUFFER": ssmm
    }

    return TelemetryChannelDataset(channels, timestamps, labels)
