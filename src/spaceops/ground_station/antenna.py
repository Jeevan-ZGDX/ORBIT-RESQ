"""Ground station steerable dish antenna kinematics and slew models.

Implements dual-axis shortest-path slew calculations and sequence-dependent setup times.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class AntennaConfig:
    slew_rate_az_deg_s: float = 3.0       # Azimuth slew speed (deg/s)
    slew_rate_el_deg_s: float = 1.5       # Elevation slew speed (deg/s)
    reconfiguration_overhead_s: float = 30.0 # Time to relock frequency/phase and calibrate
    min_contact_duration_s: float = 120.0 # Minimum viable contact window


def angular_distance_azimuth_deg(az1_deg: float, az2_deg: float) -> float:
    """Computes shortest angular distance along 360-degree circle."""
    diff = abs(az1_deg - az2_deg) % 360.0
    return min(diff, 360.0 - diff)


def compute_slew_time_s(
    los_az_deg: float,
    los_el_deg: float,
    next_aos_az_deg: float,
    next_aos_el_deg: float,
    config: AntennaConfig
) -> float:
    """Computes time needed to physically slew antenna between contacts.
    
    Delta_t_slew = max(Delta_Az / omega_az, Delta_El / omega_el) + t_overhead
    """
    d_az = angular_distance_azimuth_deg(los_az_deg, next_aos_az_deg)
    d_el = abs(los_el_deg - next_aos_el_deg)

    t_az = d_az / max(0.1, config.slew_rate_az_deg_s)
    t_el = d_el / max(0.1, config.slew_rate_el_deg_s)

    return max(t_az, t_el) + config.reconfiguration_overhead_s


def conservative_worst_case_slew_s(config: AntennaConfig) -> float:
    """Sequence-independent worst-case slew bound (180 deg Az, 90 deg El)."""
    t_az = 180.0 / max(0.1, config.slew_rate_az_deg_s)
    t_el = 90.0 / max(0.1, config.slew_rate_el_deg_s)
    return max(t_az, t_el) + config.reconfiguration_overhead_s
