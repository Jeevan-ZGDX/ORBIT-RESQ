"""Spacecraft bus dynamics: EPS (Electrical Power Subsystem), SSMM storage, and thermal model.

Simulates battery state of charge, solar generation, hotel load, payload drain,
and mass memory buffer filling/dumping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class SpacecraftConfig:
    battery_capacity_wh: float = 1200.0
    initial_battery_pct: float = 85.0
    solar_power_sun_w: float = 450.0
    hotel_power_drain_w: float = 120.0
    payload_power_drain_w: float = 320.0
    downlink_power_drain_w: float = 240.0
    ssmm_storage_capacity_gb: float = 512.0
    initial_storage_gb: float = 40.0
    downlink_rate_mbps: float = 300.0
    image_size_gb: float = 8.5
    nominal_bus_voltage_v: float = 28.0
    battery_internal_resistance_ohm: float = 0.08
    min_safe_battery_pct: float = 20.0


@dataclass
class SpacecraftState:
    battery_charge_wh: float
    battery_soc_pct: float
    bus_voltage_v: float
    solar_current_a: float
    total_current_a: float
    ssmm_used_gb: float
    ssmm_occupancy_pct: float
    payload_temp_c: float
    is_sunlit: bool
    is_imaging: bool
    is_downlinking: bool
    images_captured: int = 0
    total_data_downlinked_gb: float = 0.0


class SpacecraftBus:
    def __init__(self, config: SpacecraftConfig = SpacecraftConfig()):
        self.config = config
        init_wh = (config.initial_battery_pct / 100.0) * config.battery_capacity_wh
        self.state = SpacecraftState(
            battery_charge_wh=init_wh,
            battery_soc_pct=config.initial_battery_pct,
            bus_voltage_v=config.nominal_bus_voltage_v,
            solar_current_a=config.solar_power_sun_w / config.nominal_bus_voltage_v,
            total_current_a=config.hotel_power_drain_w / config.nominal_bus_voltage_v,
            ssmm_used_gb=config.initial_storage_gb,
            ssmm_occupancy_pct=(config.initial_storage_gb / config.ssmm_storage_capacity_gb) * 100.0,
            payload_temp_c=18.5,
            is_sunlit=True,
            is_imaging=False,
            is_downlinking=False
        )

    def step(
        self,
        dt_s: float,
        is_sunlit: bool,
        image_action: bool,
        in_downlink_pass: bool
    ) -> SpacecraftState:
        """Simulates one physics timestep."""
        self.state.is_sunlit = is_sunlit
        self.state.is_imaging = image_action
        self.state.is_downlinking = in_downlink_pass

        # 1. Power Generation
        p_gen = self.config.solar_power_sun_w if is_sunlit else 0.0

        # 2. Power Consumption
        p_load = self.config.hotel_power_drain_w
        if image_action:
            p_load += self.config.payload_power_drain_w
        if in_downlink_pass and self.state.ssmm_used_gb > 0.1:
            p_load += self.config.downlink_power_drain_w

        net_power_w = p_gen - p_load
        delta_wh = (net_power_w * dt_s) / 3600.0

        # 3. Battery Update
        new_wh = max(0.0, min(self.config.battery_capacity_wh, self.state.battery_charge_wh + delta_wh))
        soc = (new_wh / self.config.battery_capacity_wh) * 100.0
        self.state.battery_charge_wh = new_wh
        self.state.battery_soc_pct = soc

        # 4. Electrical Bus Characteristics
        # Open circuit voltage depends on SOC (24V at 0%, 32V at 100%)
        v_oc = 24.0 + 8.0 * (soc / 100.0)
        i_load = p_load / max(10.0, v_oc)
        i_gen = p_gen / max(10.0, v_oc)
        i_net = i_gen - i_load
        
        bus_v = v_oc + i_net * self.config.battery_internal_resistance_ohm
        self.state.bus_voltage_v = round(bus_v, 2)
        self.state.solar_current_a = round(i_gen, 2)
        self.state.total_current_a = round(i_load, 2)

        # 5. Mass Memory (SSMM) Buffer Dynamics
        if image_action:
            # Storing captured image
            self.state.ssmm_used_gb = min(
                self.config.ssmm_storage_capacity_gb,
                self.state.ssmm_used_gb + self.config.image_size_gb
            )
            self.state.images_captured += 1

        if in_downlink_pass and self.state.ssmm_used_gb > 0:
            # Dumping data to ground station
            downlink_gb_per_sec = (self.config.downlink_rate_mbps / 8.0) / 1024.0
            dump_amount = min(self.state.ssmm_used_gb, downlink_gb_per_sec * dt_s)
            self.state.ssmm_used_gb = max(0.0, self.state.ssmm_used_gb - dump_amount)
            self.state.total_data_downlinked_gb += dump_amount

        self.state.ssmm_occupancy_pct = (self.state.ssmm_used_gb / self.config.ssmm_storage_capacity_gb) * 100.0

        # 6. Thermal Dynamics (Payload camera temperature)
        target_temp = 18.0
        if is_sunlit:
            target_temp += 4.0
        if image_action:
            target_temp += 12.0
        # First-order thermal inertia
        tau = 120.0 # thermal time constant in seconds
        self.state.payload_temp_c += (target_temp - self.state.payload_temp_c) * (dt_s / tau)
        self.state.payload_temp_c = round(self.state.payload_temp_c, 2)

        return self.state
