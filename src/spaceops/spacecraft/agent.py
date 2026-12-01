"""Autonomous on-board satellite scheduling policies (PPO RL + baselines).

Integrates Stable-Baselines3 PPO policy trained on `EOSchedulingEnv`
alongside Lookahead heuristic, Greedy Value Density, FCFS, and Random baselines.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from spaceops.spacecraft.bus import SpacecraftConfig, SpacecraftState
from spaceops.spacecraft.env import EOSchedulingEnv
from spaceops.spacecraft.payload import ImagingTarget


def build_observation_vector(
    current_target: ImagingTarget,
    state: SpacecraftState,
    lookahead_targets: Sequence[ImagingTarget],
    config: SpacecraftConfig,
    time_remaining_norm: float = 0.5,
) -> np.ndarray:
    """Encodes spacecraft & target state into the 15-dim EOSchedulingEnv observation."""
    obs = np.zeros(15, dtype=np.float32)
    obs[0] = np.clip(current_target.priority, 0.0, 1.0)
    obs[1] = np.clip(current_target.cloud_prob, 0.0, 1.0)
    obs[2] = np.clip(current_target.data_size_gb / 12.0, 0.0, 1.0)

    storage_free_norm = max(0.0, (config.ssmm_storage_capacity_gb - state.ssmm_used_gb) / config.ssmm_storage_capacity_gb)
    obs[3] = np.clip(storage_free_norm, 0.0, 1.0)
    obs[4] = np.clip(state.battery_soc_pct / 100.0, 0.0, 1.0)
    obs[5] = np.clip(time_remaining_norm, 0.0, 1.0)

    idx = 6
    for k in range(3):
        if k < len(lookahead_targets):
            ft = lookahead_targets[k]
            obs[idx] = np.clip(ft.priority, 0.0, 1.0)
            obs[idx + 1] = np.clip(ft.cloud_prob, 0.0, 1.0)
        idx += 2
    return obs


def train_ppo_agent(
    timesteps: int = 20_000,
    n_envs: int = 4,
    seed: int = 42,
    save_path: str | Path = "models/ppo_eo.zip",
) -> PPO:
    """Trains a Stable-Baselines3 PPO agent on Argus-RL's EOSchedulingEnv."""
    vec_env = make_vec_env(lambda: EOSchedulingEnv(num_opportunities=200, seed=seed), n_envs=n_envs, seed=seed)
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=8,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
        verbose=0,
        seed=seed,
        device="cpu",
    )
    model.learn(total_timesteps=timesteps, progress_bar=False)
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    return model


class BaseAgentPolicy(ABC):
    @abstractmethod
    def decide(
        self,
        current_target: ImagingTarget,
        state: SpacecraftState,
        lookahead_targets: Sequence[ImagingTarget],
        config: SpacecraftConfig,
    ) -> bool:
        pass


class PPOAutonomyPolicy(BaseAgentPolicy):
    """Real Stable-Baselines3 PPO neural policy for on-board autonomous tasking."""

    def __init__(
        self,
        model_path: str | Path = "models/ppo_eo.zip",
        auto_train_timesteps: int = 16_384,
    ):
        self.model_path = Path(model_path)
        if self.model_path.exists():
            self.model = PPO.load(str(self.model_path), device="cpu")
        else:
            self.model = train_ppo_agent(timesteps=auto_train_timesteps, save_path=self.model_path)

    def decide(
        self,
        current_target: ImagingTarget,
        state: SpacecraftState,
        lookahead_targets: Sequence[ImagingTarget],
        config: SpacecraftConfig,
    ) -> bool:
        est_energy_cost_wh = (config.payload_power_drain_w * 40.0) / 3600.0
        new_soc = ((state.battery_charge_wh - est_energy_cost_wh) / config.battery_capacity_wh) * 100.0
        if new_soc < config.min_safe_battery_pct:
            return False
        if state.ssmm_used_gb + current_target.data_size_gb > config.ssmm_storage_capacity_gb:
            return False

        obs = build_observation_vector(current_target, state, lookahead_targets, config)
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action) == 1


class LookaheadAutonomousPolicy(BaseAgentPolicy):
    """Deterministic lookahead heuristic policy."""

    def __init__(self, value_threshold: float = 0.35, lookahead_horizon: int = 3):
        self.value_threshold = value_threshold
        self.lookahead_horizon = lookahead_horizon

    def decide(
        self,
        current_target: ImagingTarget,
        state: SpacecraftState,
        lookahead_targets: Sequence[ImagingTarget],
        config: SpacecraftConfig,
    ) -> bool:
        est_energy_cost_wh = (config.payload_power_drain_w * 40.0) / 3600.0
        new_soc = ((state.battery_charge_wh - est_energy_cost_wh) / config.battery_capacity_wh) * 100.0
        if new_soc < config.min_safe_battery_pct:
            return False
        if state.ssmm_used_gb + current_target.data_size_gb > config.ssmm_storage_capacity_gb:
            return False

        cur_val = current_target.effective_value
        if cur_val < self.value_threshold:
            return False

        lookahead = list(lookahead_targets)[: self.lookahead_horizon]
        if lookahead:
            upcoming_high_val = [t for t in lookahead if t.effective_value > 0.70]
            if len(upcoming_high_val) >= 2 and state.battery_soc_pct < 60.0 and cur_val < 0.65:
                return False
        return True


class GreedyValueDensityPolicy(BaseAgentPolicy):
    def __init__(self, min_density: float = 0.04):
        self.min_density = min_density

    def decide(
        self,
        current_target: ImagingTarget,
        state: SpacecraftState,
        lookahead_targets: Sequence[ImagingTarget],
        config: SpacecraftConfig,
    ) -> bool:
        if state.battery_soc_pct < config.min_safe_battery_pct + 5.0:
            return False
        if state.ssmm_used_gb + current_target.data_size_gb > config.ssmm_storage_capacity_gb:
            return False
        return (current_target.effective_value / max(0.1, current_target.data_size_gb)) >= self.min_density


class FCFSPolicy(BaseAgentPolicy):
    def decide(
        self,
        current_target: ImagingTarget,
        state: SpacecraftState,
        lookahead_targets: Sequence[ImagingTarget],
        config: SpacecraftConfig,
    ) -> bool:
        if state.battery_soc_pct <= config.min_safe_battery_pct:
            return False
        if state.ssmm_used_gb + current_target.data_size_gb > config.ssmm_storage_capacity_gb:
            return False
        return True


class RandomPolicy(BaseAgentPolicy):
    def __init__(self, p_image: float = 0.5, seed: int = 42):
        self.p_image = p_image
        self.rng = random.Random(seed)

    def decide(
        self,
        current_target: ImagingTarget,
        state: SpacecraftState,
        lookahead_targets: Sequence[ImagingTarget],
        config: SpacecraftConfig,
    ) -> bool:
        if state.battery_soc_pct <= config.min_safe_battery_pct:
            return False
        if state.ssmm_used_gb + current_target.data_size_gb > config.ssmm_storage_capacity_gb:
            return False
        return self.rng.random() < self.p_image
