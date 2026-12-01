"""Multi-objective pass and contact valuation model.

Combines contact duration, peak elevation link margin proxy, and satellite priority.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from spaceops.astrodynamics.passes import PassEvent


@dataclass(frozen=True)
class ValueModelConfig:
    w1_duration: float = 1.0       # Credit per second of duration
    w2_elevation: float = 1.0      # Credit for elevation quality (link margin)
    w3_priority: float = 50.0      # Multiplier for mission satellite priority


def compute_contact_value(
    duration_s: float,
    max_elevation_deg: float,
    priority: float = 1.0,
    config: ValueModelConfig = ValueModelConfig()
) -> float:
    """Evaluates the scientific/telemetry value of a contact opportunity.
    
    Value = w1 * duration + w2 * (300 * sin(max_el)) + w3 * priority
    """
    el_score = 300.0 * math.sin(math.radians(max_elevation_deg))
    return (
        config.w1_duration * duration_s
        + config.w2_elevation * el_score
        + config.w3_priority * priority
    )


def evaluate_pass_value(
    pass_event: PassEvent,
    config: ValueModelConfig = ValueModelConfig()
) -> float:
    return compute_contact_value(
        duration_s=pass_event.duration_s,
        max_elevation_deg=pass_event.max_elevation_deg,
        priority=pass_event.priority,
        config=config
    )
