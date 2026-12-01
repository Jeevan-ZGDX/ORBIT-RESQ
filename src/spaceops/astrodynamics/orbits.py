"""Orbital mechanics, SGP4 propagation, and Skyfield topocentric frame geometry.

Directly uses `sgp4.api.Satrec` wrapped as a `skyfield.vectorlib.VectorFunction`
(matching GSPS `predict.py`) alongside Skyfield's `wgs84` subpoint and topocentric
alt/az/range/range-rate transformations (matching PassBeacon `tracking.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from sgp4.api import SGP4_ERRORS, Satrec
from skyfield.api import Loader, Time, Timescale, wgs84
from skyfield.constants import AU_KM, DAY_S
from skyfield.functions import _T, mxv
from skyfield.sgp4lib import TEME
from skyfield.vectorlib import VectorFunction

from spaceops.astrodynamics.tle import TleRecord

SPEED_OF_LIGHT_KM_S = 299_792.458


@lru_cache(maxsize=1)
def load_timescale() -> Timescale:
    """Loads Skyfield's built-in timescale (offline-safe, reproducible)."""
    return Loader(".", verbose=False).timescale(builtin=True)


class DirectSgp4VectorFunction(VectorFunction):
    """Wraps `sgp4.api.Satrec` as a Skyfield VectorFunction in GCRS via TEME rotation."""

    center = 399  # Earth geocenter

    def __init__(self, satrec: Satrec):
        self.satrec = satrec
        self.target = -1

    def _at(self, t: Time) -> tuple[NDArray[np.float64], NDArray[np.float64], None, object]:
        jd = t.whole
        fraction = t.tai_fraction - t._leap_seconds() / DAY_S
        messages: object
        if getattr(jd, "shape", None):
            errors, r, v = self.satrec.sgp4_array(jd, fraction)
            r = np.array(r).T
            v = np.array(v).T
            messages = [SGP4_ERRORS[e] if e else None for e in errors]
        else:
            error, r_list, v_list = self.satrec.sgp4(jd, fraction)
            r = np.array(r_list)
            v = np.array(v_list)
            messages = SGP4_ERRORS[error] if error else None

        r = r / AU_KM
        v = v / AU_KM * DAY_S
        rotation = _T(TEME.rotation_at(t))
        r = mxv(rotation, r)
        v = mxv(rotation, v)
        return r, v, None, messages


@dataclass(frozen=True)
class TopocentricCoord:
    azimuth_deg: float
    elevation_deg: float
    range_km: float
    range_rate_km_s: float
    doppler_shift_hz: float


@dataclass(frozen=True)
class SubSatellitePoint:
    latitude_deg: float
    longitude_deg: float
    altitude_km: float
    velocity_km_s: float


def datetime_to_jd(dt: datetime) -> float:
    """Computes Julian Date from UTC datetime via Skyfield timescale."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    ts = load_timescale()
    return float(ts.from_datetime(dt.astimezone(timezone.utc)).ut1)


def gmst_rad(jd: float) -> float:
    """Computes Greenwich Mean Sidereal Time (GMST) in radians."""
    t_ut1 = (jd - 2451545.0) / 36525.0
    theta_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * t_ut1
        + 0.093104 * (t_ut1 ** 2)
        - 6.2e-6 * (t_ut1 ** 3)
    ) % 86400.0
    return float((theta_sec / 240.0) * (np.pi / 180.0))


class OrbitPropagator:
    """High-precision SGP4 + Skyfield WGS-84 orbit propagator."""

    def __init__(self, tle: TleRecord, timescale: Timescale | None = None):
        self.tle = tle
        self.ts = timescale or load_timescale()
        self.satrec = Satrec.twoline2rv(tle.line1, tle.line2)
        self.vector_fn = DirectSgp4VectorFunction(self.satrec)

    def _to_skyfield_time(self, dt: datetime) -> Time:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return self.ts.from_datetime(dt.astimezone(timezone.utc))

    def propagate_eci(self, dt: datetime) -> tuple[np.ndarray, np.ndarray]:
        """Propagates satellite state vector in GCRS/ECI frame (km, km/s)."""
        t = self._to_skyfield_time(dt)
        pos = self.vector_fn.at(t)
        return np.array(pos.position.km, dtype=float), np.array(pos.velocity.km_per_s, dtype=float)

    def get_sub_satellite_point(self, dt: datetime) -> SubSatellitePoint:
        """Calculates WGS-84 sub-satellite point (lat, lon, alt) and orbital speed."""
        t = self._to_skyfield_time(dt)
        geocentric = self.vector_fn.at(t)
        sub = wgs84.subpoint(geocentric)
        vel_km_s = float(np.linalg.norm(geocentric.velocity.km_per_s))
        return SubSatellitePoint(
            latitude_deg=float(sub.latitude.degrees),
            longitude_deg=float(sub.longitude.degrees),
            altitude_km=float(sub.elevation.km),
            velocity_km_s=vel_km_s,
        )

    def compute_ground_track(
        self,
        start_time: datetime,
        hours: float = 24.0,
        step_seconds: int = 60,
    ) -> dict[str, list[float]]:
        """Vectorized SGP4 ground track generation (PassBeacon compatible)."""
        if start_time.tzinfo is None:
            start_time = start_time.replace(tzinfo=timezone.utc)
        total_s = max(60, int(hours * 3600))
        dts = [start_time + timedelta(seconds=s) for s in range(0, total_s, step_seconds)]
        times = self.ts.from_datetimes(dts)
        points = wgs84.subpoint(self.vector_fn.at(times))
        return {
            "lats": [round(float(x), 4) for x in points.latitude.degrees],
            "lons": [round(float(x), 4) for x in points.longitude.degrees],
        }

    def compute_topocentric(
        self,
        station_lat_deg: float,
        station_lon_deg: float,
        station_alt_m: float,
        dt: datetime,
        downlink_freq_hz: float = 2200.0e6,
    ) -> TopocentricCoord:
        """Computes topocentric Azimuth, Elevation, Range, Range-rate, and Doppler shift."""
        t = self._to_skyfield_time(dt)
        topos = wgs84.latlon(station_lat_deg, station_lon_deg, elevation_m=station_alt_m)
        diff = self.vector_fn - topos
        pos = diff.at(t)
        alt, az, distance = pos.altaz()
        r_km = pos.position.km
        v_km_s = pos.velocity.km_per_s
        range_rate = float(np.dot(r_km, v_km_s) / np.linalg.norm(r_km))
        doppler_hz = -downlink_freq_hz * (range_rate / SPEED_OF_LIGHT_KM_S)
        return TopocentricCoord(
            azimuth_deg=float(az.degrees),
            elevation_deg=float(alt.degrees),
            range_km=float(distance.km),
            range_rate_km_s=range_rate,
            doppler_shift_hz=float(doppler_hz),
        )


def compute_topocentric_coords(
    pos_eci: np.ndarray,
    vel_eci: np.ndarray,
    station_lat_deg: float,
    station_lon_deg: float,
    station_alt_m: float,
    dt: datetime,
    downlink_freq_hz: float = 2200.0e6,
) -> TopocentricCoord:
    """Fallback standalone GCRS->topocentric conversion from raw state vectors."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    jd = datetime_to_jd(dt)
    gst = gmst_rad(jd)
    cos_g, sin_g = np.cos(gst), np.sin(gst)
    r_eci_ecef = np.array([[cos_g, sin_g, 0.0], [-sin_g, cos_g, 0.0], [0.0, 0.0, 1.0]])
    sat_ecef = r_eci_ecef @ pos_eci
    omega_vec = np.array([0.0, 0.0, 7.292115e-5])
    sat_vel_ecef = (r_eci_ecef @ vel_eci) - np.cross(omega_vec, sat_ecef)

    a = 6378.137
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    lat_rad, lon_rad = np.radians(station_lat_deg), np.radians(station_lon_deg)
    n_val = a / np.sqrt(1.0 - e2 * np.sin(lat_rad) ** 2)
    alt_km = station_alt_m / 1000.0
    sta_ecef = np.array([
        (n_val + alt_km) * np.cos(lat_rad) * np.cos(lon_rad),
        (n_val + alt_km) * np.cos(lat_rad) * np.sin(lon_rad),
        (n_val * (1.0 - e2) + alt_km) * np.sin(lat_rad),
    ])
    rho_ecef = sat_ecef - sta_ecef
    range_km = float(np.linalg.norm(rho_ecef))
    s_lat, c_lat = np.sin(lat_rad), np.cos(lat_rad)
    s_lon, c_lon = np.sin(lon_rad), np.cos(lon_rad)
    r_enu = np.array([
        [-s_lon, c_lon, 0.0],
        [-s_lat * c_lon, -s_lat * s_lon, c_lat],
        [c_lat * c_lon, c_lat * s_lon, s_lat],
    ])
    rho_enu = r_enu @ rho_ecef
    east, north, up = rho_enu
    el_deg = float(np.degrees(np.arcsin(np.clip(up / range_km, -1.0, 1.0))))
    az_deg = float((np.degrees(np.arctan2(east, north)) + 360.0) % 360.0)
    rho_dot = r_enu @ sat_vel_ecef
    range_rate = float(np.dot(rho_enu, rho_dot) / range_km)
    doppler_hz = -downlink_freq_hz * (range_rate / SPEED_OF_LIGHT_KM_S)
    return TopocentricCoord(az_deg, el_deg, range_km, range_rate, doppler_hz)
