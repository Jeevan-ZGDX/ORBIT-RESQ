"""Earth Observation Satellite Scheduling Environment (Gymnasium).

Direct integration of Argus-RL's `EOSchedulingEnv` with 15-dim observation space,
Discrete(2) action space, non-stationary battery/storage constraints, and
procedural disaster/routine target generator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass
class EnvTarget:
    priority: float
    cloud_prob: float
    size: float
    idx: int

    @property
    def effective_value(self) -> float:
        return self.priority * (1.0 - self.cloud_prob)


@dataclass
class StepInfo:
    timestep: int
    target: EnvTarget
    action: int
    reward: float
    storage_before: float
    battery_before: float
    storage_after: float
    battery_after: float
    note: str = ""
    total_value_captured: float = 0.0


class EOSchedulingEnv(gym.Env):
    """Gymnasium environment for agile Earth-observation satellite task scheduling."""

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        num_opportunities: int = 200,
        max_storage: float = 100.0,
        max_battery: float = 100.0,
        value_weight: float = 10.0,
        storage_cost_per_unit: float = 1.0,
        battery_cost_per_image: float = 8.0,
        battery_regen_per_step: float = 0.4,
        storage_downlink_per_step: float = 0.3,
        invalid_action_penalty: float = -5.0,
        high_value_skip_penalty: float = -1.0,
        high_value_threshold: float = 0.7,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.num_opportunities = num_opportunities
        self.max_storage = max_storage
        self.max_battery = max_battery
        self.value_weight = value_weight
        self.storage_cost_per_unit = storage_cost_per_unit
        self.battery_cost_per_image = battery_cost_per_image
        self.battery_regen_per_step = battery_regen_per_step
        self.storage_downlink_per_step = storage_downlink_per_step
        self.invalid_action_penalty = invalid_action_penalty
        self.high_value_skip_penalty = high_value_skip_penalty
        self.high_value_threshold = high_value_threshold
        self.seed_val = seed

        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(15,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)

        self.targets: List[EnvTarget] = []
        self.current_step: int = 0
        self.storage_remaining: float = 0.0
        self.battery_remaining: float = 0.0
        self.total_value_captured: float = 0.0
        self.total_storage_used: float = 0.0
        self.total_battery_used: float = 0.0
        self.high_priority_missed: int = 0
        self.step_history: List[StepInfo] = []
        self._rng = np.random.RandomState(seed)

    def _generate_opportunities(self, seed: Optional[int] = None) -> List[EnvTarget]:
        rng = np.random.RandomState(seed) if seed is not None else self._rng
        targets = []
        n = self.num_opportunities
        n_disaster = max(3, int(n * 0.08))
        n_routine = n - n_disaster

        for _ in range(n_disaster):
            targets.append((rng.uniform(0.75, 1.0), rng.beta(2.0, 3.0), rng.uniform(4.0, 10.0)))
        for _ in range(n_routine):
            targets.append((rng.beta(1.8, 4.0), rng.beta(2.0, 2.0), rng.uniform(1.0, 7.0)))

        rng.shuffle(targets)
        return [EnvTarget(priority=p, cloud_prob=c, size=s, idx=i) for i, (p, c, s) in enumerate(targets)]

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        ep_seed = seed if seed is not None else (
            self._rng.randint(0, 1_000_000) if self.seed_val is None else self.seed_val + self.current_step
        )
        self.targets = self._generate_opportunities(ep_seed)
        self.current_step = 0
        self.storage_remaining = self.max_storage
        self.battery_remaining = self.max_battery
        self.total_value_captured = 0.0
        self.total_storage_used = 0.0
        self.total_battery_used = 0.0
        self.high_priority_missed = 0
        self.step_history = []
        return self._get_obs(), {"num_targets": len(self.targets)}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        assert self.action_space.contains(action), f"Invalid action {action}"
        target = self.targets[self.current_step]
        storage_before = self.storage_remaining
        battery_before = self.battery_remaining
        size_cost = target.size * self.storage_cost_per_unit
        batt_cost = self.battery_cost_per_image
        can_image = self.storage_remaining >= size_cost and self.battery_remaining >= batt_cost

        if action == 1:
            if can_image:
                value = target.effective_value * self.value_weight
                penalty = 0.05 * (size_cost / self.max_storage + batt_cost / self.max_battery)
                reward = value - penalty
                self.storage_remaining -= size_cost
                self.battery_remaining -= batt_cost
                self.total_value_captured += target.effective_value
                self.total_storage_used += size_cost
                self.total_battery_used += batt_cost
                note = "IMAGE success"
            else:
                reward = self.invalid_action_penalty
                note = "IMAGE fail (no resources)"
                if target.effective_value >= self.high_value_threshold:
                    self.high_priority_missed += 1
        else:
            if target.effective_value >= self.high_value_threshold:
                reward = self.high_value_skip_penalty * target.effective_value
                self.high_priority_missed += 1
                note = "SKIP (high value missed)"
            else:
                reward = 0.0
                note = "SKIP"

        self.battery_remaining = min(self.max_battery, self.battery_remaining + self.battery_regen_per_step)
        self.storage_remaining = min(self.max_storage, self.storage_remaining + self.storage_downlink_per_step)

        self.step_history.append(
            StepInfo(
                timestep=self.current_step,
                target=target,
                action=int(action),
                reward=float(reward),
                storage_before=storage_before,
                battery_before=battery_before,
                storage_after=self.storage_remaining,
                battery_after=self.battery_remaining,
                note=note,
                total_value_captured=self.total_value_captured,
            )
        )
        self.current_step += 1
        terminated = self.current_step >= len(self.targets)
        info = {
            "total_value": self.total_value_captured,
            "high_priority_missed": self.high_priority_missed,
            "images_taken": sum(1 for s in self.step_history if s.action == 1 and "success" in s.note),
        }
        if terminated:
            info["final_value"] = self.total_value_captured
        return self._get_obs(), float(reward), terminated, False, info

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(15, dtype=np.float32)
        if self.current_step >= len(self.targets):
            return obs
        t = self.targets[self.current_step]
        obs[0] = np.clip(t.priority, 0.0, 1.0)
        obs[1] = np.clip(t.cloud_prob, 0.0, 1.0)
        obs[2] = np.clip(t.size / 10.0, 0.0, 1.0)
        obs[3] = np.clip(self.storage_remaining / self.max_storage, 0.0, 1.0)
        obs[4] = np.clip(self.battery_remaining / self.max_battery, 0.0, 1.0)
        obs[5] = np.clip(max(0, len(self.targets) - self.current_step) / len(self.targets), 0.0, 1.0)

        idx = 6
        for k in range(3):
            fwd = self.current_step + 1 + k
            if fwd < len(self.targets):
                ft = self.targets[fwd]
                obs[idx] = np.clip(ft.priority, 0.0, 1.0)
                obs[idx + 1] = np.clip(ft.cloud_prob, 0.0, 1.0)
            idx += 2
        return obs
