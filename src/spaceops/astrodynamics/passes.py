"""Satellite pass prediction using SGP4 + Skyfield + Brent's root-finding.

Combines GSPS's vectorized coarse sampling, `brentq` AOS/LOS crossing refinement,
bounded scalar optimization for true peak elevation / minimum slant range, and
PassBeacon's pass quality badges and subpoint coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from skyfield.api import wgs84
from skyfield.constants import DAY_S

from spaceops.astrodynamics.orbits import (
    SPEED_OF_LIGHT_KM_S,
    OrbitPropagator,
    TopocentricCoord,
    load_timescale,
)
from spaceops.astrodynamics.tle import TleRecord, check_epoch_age


@dataclass
class PassEvent:
    satellite_name: str
    norad_id: int
    station_id: str
    aos: datetime                  # Acquisition of Signal
    pca: datetime                  # Time of Closest Approach / Peak Elevation
    los: datetime                  # Loss of Signal
    duration_s: float
    max_elevation_deg: float
    aos_azimuth_deg: float
    pca_azimuth_deg: float
    los_azimuth_deg: float
    aos_lat_deg: float
    aos_lon_deg: float
    pca_lat_deg: float
    pca_lon_deg: float
    los_lat_deg: float
    los_lon_deg: float
    min_range_km: float
    max_doppler_hz: float
    quality: str
    priority: float = 1.0

    @property
    def aos_iso(self) -> str:
        return self.aos.isoformat()

    @property
    def los_iso(self) -> str:
        return self.los.isoformat()

    def elevation_score(self) -> float:
        """Link margin proxy score = 300 * sin(max_elevation)."""
        return 300.0 * math.sin(math.radians(self.max_elevation_deg))


def _pass_quality(max_el_deg: float) -> str:
    if max_el_deg > 45.0:
        return "★★★ EXCELLENT"
    if max_el_deg > 20.0:
        return "★★  GOOD"
    return "★   LOW"


class PassPredictor:
    def __init__(
        self,
        tle: TleRecord,
        station_id: str,
        station_lat_deg: float,
        station_lon_deg: float,
        station_alt_m: float,
        min_elevation_deg: float = 10.0,
        downlink_freq_hz: float = 2200.0e6,
    ):
        self.tle = tle
        self.station_id = station_id
        self.lat_deg = station_lat_deg
        self.lon_deg = station_lon_deg
        self.alt_m = station_alt_m
        self.min_elevation_deg = min_elevation_deg
        self.downlink_freq_hz = downlink_freq_hz
        self.ts = load_timescale()
        self.propagator = OrbitPropagator(tle, timescale=self.ts)
        self.topos = wgs84.latlon(station_lat_deg, station_lon_deg, elevation_m=station_alt_m)
        self.diff = self.propagator.vector_fn - self.topos

    def _sample_at(self, t0_tt: float, dt_s: float) -> tuple[datetime, TopocentricCoord, float, float]:
        t = self.ts.tt_jd(t0_tt + dt_s / DAY_S)
        topo = self.diff.at(t)
        alt, az, distance = topo.altaz()
        r_km = topo.position.km
        v_km_s = topo.velocity.km_per_s
        range_rate = float(np.dot(r_km, v_km_s) / np.linalg.norm(r_km))
        doppler_hz = -self.downlink_freq_hz * (range_rate / SPEED_OF_LIGHT_KM_S)

        sub = wgs84.subpoint(self.propagator.vector_fn.at(t))
        coord = TopocentricCoord(
            azimuth_deg=float(az.degrees),
            elevation_deg=float(alt.degrees),
            range_km=float(distance.km),
            range_rate_km_s=range_rate,
            doppler_shift_hz=float(doppler_hz),
        )
        return t.utc_datetime(), coord, float(sub.latitude.degrees), float(sub.longitude.degrees)

    def predict_passes(
        self,
        start_time: datetime,
        duration_hours: float = 24.0,
        step_seconds: float = 30.0,
        min_pass_duration_s: float = 60.0,
    ) -> list[PassEvent]:
        """Vectorized SGP4 coarse scan + Brent's root-finding for AOS/LOS + bounded peak search."""
        if start_time.tzinfo is None:
            start_time = start_time.replace(tzinfo=timezone.utc)
        end_time = start_time + timedelta(hours=duration_hours)

        check_epoch_age(self.tle.epoch_datetime, end_time)

        t0 = self.ts.from_datetime(start_time)
        t1 = self.ts.from_datetime(end_time)
        total_s = (t1.tt - t0.tt) * DAY_S
        if total_s <= 0:
            return []

        n_steps = int(total_s // step_seconds) + 1
        offsets = np.linspace(0.0, n_steps * step_seconds, n_steps + 1)
        offsets = offsets[offsets <= total_s]
        if offsets[-1] < total_s:
            offsets = np.append(offsets, total_s)

        grid_times = self.ts.tt_jd(t0.tt + offsets / DAY_S)
        alt, _az, _dist = self.diff.at(grid_times).altaz()
        elevation = alt.degrees - self.min_elevation_deg

        def elevation_offset(dt_s: float) -> float:
            t = self.ts.tt_jd(t0.tt + dt_s / DAY_S)
            return float(self.diff.at(t).altaz()[0].degrees) - self.min_elevation_deg

        def range_at(dt_s: float) -> float:
            t = self.ts.tt_jd(t0.tt + dt_s / DAY_S)
            return float(self.diff.at(t).altaz()[2].km)

        passes: list[PassEvent] = []
        aos_offset: Optional[float] = None

        for i in range(len(offsets) - 1):
            lo, hi = float(elevation[i]), float(elevation[i + 1])
            if lo < 0.0 <= hi and aos_offset is None:
                aos_offset = float(brentq(elevation_offset, float(offsets[i]), float(offsets[i + 1]), xtol=1e-3))
            elif lo >= 0.0 > hi and aos_offset is not None:
                los_offset = float(brentq(elevation_offset, float(offsets[i]), float(offsets[i + 1]), xtol=1e-3))
                dur_s = los_offset - aos_offset
                if dur_s >= min_pass_duration_s:
                    max_res = minimize_scalar(
                        lambda dt_s: -elevation_offset(dt_s),
                        bounds=(aos_offset, los_offset),
                        method="bounded",
                        options={"xatol": 1e-3},
                    )
                    max_offset = float(max_res.x)

                    range_res = minimize_scalar(
                        range_at,
                        bounds=(aos_offset, los_offset),
                        method="bounded",
                        options={"xatol": 1e-3},
                    )

                    aos_dt, aos_c, aos_lat, aos_lon = self._sample_at(t0.tt, aos_offset)
                    pca_dt, pca_c, pca_lat, pca_lon = self._sample_at(t0.tt, max_offset)
                    los_dt, los_c, los_lat, los_lon = self._sample_at(t0.tt, los_offset)

                    max_doppler = max(
                        abs(aos_c.doppler_shift_hz),
                        abs(pca_c.doppler_shift_hz),
                        abs(los_c.doppler_shift_hz),
                    )
                    passes.append(
                        PassEvent(
                            satellite_name=self.tle.name,
                            norad_id=self.tle.norad_id,
                            station_id=self.station_id,
                            aos=aos_dt,
                            pca=pca_dt,
                            los=los_dt,
                            duration_s=dur_s,
                            max_elevation_deg=pca_c.elevation_deg,
                            aos_azimuth_deg=aos_c.azimuth_deg,
                            pca_azimuth_deg=pca_c.azimuth_deg,
                            los_azimuth_deg=los_c.azimuth_deg,
                            aos_lat_deg=aos_lat,
                            aos_lon_deg=aos_lon,
                            pca_lat_deg=pca_lat,
                            pca_lon_deg=pca_lon,
                            los_lat_deg=los_lat,
                            los_lon_deg=los_lon,
                            min_range_km=float(range_res.fun),
                            max_doppler_hz=max_doppler,
                            quality=_pass_quality(pca_c.elevation_deg),
                        )
                    )
                aos_offset = None

        return passes
