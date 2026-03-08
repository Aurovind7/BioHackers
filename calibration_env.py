from __future__ import annotations

from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import numpy as np
import yaml

from environment import EnvironmentConfig
from optimized_simulate import OptimizedTier3EColiSoASimulator, SoASimulatorConfig

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:  # pragma: no cover - fallback for environments with old gym
    import gym  # type: ignore
    from gym import spaces  # type: ignore


def _load_yaml(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _build_soa_cfg(cfg: Dict) -> SoASimulatorConfig:
    return SoASimulatorConfig(
        grid_width=int(cfg.get("grid_width", 100)),
        grid_height=int(cfg.get("grid_height", 100)),
        carrying_capacity=int(cfg.get("carrying_capacity", 20000)),
        time_steps=int(cfg.get("time_steps", 1200)),
        random_seed=int(cfg.get("random_seed", 7)),
        step_minutes=float(cfg.get("step_minutes", 3.0)),
        reference_generation_minutes=float(
            cfg.get("reference_generation_minutes", 25.0)
        ),
        min_division_minutes=float(cfg.get("min_division_minutes", 22.0)),
        initial_population=int(cfg.get("initial_population", 1000)),
        initial_genotype_mix=cfg.get(
            "initial_genotype_mix", {"WT": 0.62, "RES": 0.23, "COOP": 0.15}
        ),
        monod_half_sat=float(cfg.get("monod_half_sat", 0.28)),
        base_uptake=float(cfg.get("base_uptake", 0.065)),
        mutation_rate=float(cfg.get("mutation_rate", 0.015)),
        mutation_std=float(cfg.get("mutation_std", 0.05)),
        max_effective_mutation_rate=float(cfg.get("max_effective_mutation_rate", 0.10)),
        base_death_rate=float(cfg.get("base_death_rate", 0.006)),
        hgt_base_rate=float(cfg.get("hgt_base_rate", 0.08)),
        hgt_blend=float(cfg.get("hgt_blend", 0.35)),
        quorum_weight_density=float(cfg.get("quorum_weight_density", 0.70)),
        quorum_weight_public_good=float(cfg.get("quorum_weight_public_good", 0.30)),
        dormancy_health_threshold=float(cfg.get("dormancy_health_threshold", 0.45)),
        starvation_threshold=float(cfg.get("starvation_threshold", 0.06)),
        min_division_resource=float(cfg.get("min_division_resource", 0.10)),
        cooperation_field_bonus=float(cfg.get("cooperation_field_bonus", 0.20)),
        antibiotic_stress_coeff=float(cfg.get("antibiotic_stress_coeff", 0.30)),
        toxin_stress_coeff=float(cfg.get("toxin_stress_coeff", 0.16)),
        crowding_penalty_coeff=float(cfg.get("crowding_penalty_coeff", 0.14)),
        snapshot_interval=int(cfg.get("snapshot_interval", 30)),
    )


def _build_env_cfg(cfg: Dict) -> EnvironmentConfig:
    return EnvironmentConfig(
        grid_width=int(cfg.get("grid_width", 100)),
        grid_height=int(cfg.get("grid_height", 100)),
        environment_type=str(cfg.get("environment_type", "resource-rich")),
        resource_regen_rich=float(cfg.get("resource_regen_rich", 0.045)),
        resource_regen_depleted=float(cfg.get("resource_regen_depleted", 0.022)),
        resource_noise=float(cfg.get("resource_noise", 0.006)),
        resource_diffusion=float(cfg.get("resource_diffusion", 0.10)),
        resource_cap=float(cfg.get("resource_cap", 2.8)),
        resource_feedback_strength=float(cfg.get("resource_feedback_strength", 0.58)),
        resource_regen_floor_fraction=float(
            cfg.get("resource_regen_floor_fraction", 0.32)
        ),
        antibiotic_mode=str(cfg.get("antibiotic_mode", "gradual")),
        antibiotic_start_step=int(cfg.get("antibiotic_start_step", 200)),
        antibiotic_ramp_steps=int(cfg.get("antibiotic_ramp_steps", 250)),
        antibiotic_peak=float(cfg.get("antibiotic_peak", 0.72)),
        antibiotic_spike_step=int(cfg.get("antibiotic_spike_step", 300)),
        antibiotic_spike_height=float(cfg.get("antibiotic_spike_height", 0.90)),
        antibiotic_spike_decay=float(cfg.get("antibiotic_spike_decay", 0.03)),
        public_good_decay=float(cfg.get("public_good_decay", 0.08)),
        public_good_diffusion=float(cfg.get("public_good_diffusion", 0.22)),
        toxin_decay=float(cfg.get("toxin_decay", 0.18)),
        toxin_diffusion=float(cfg.get("toxin_diffusion", 0.16)),
    )


class BacterialCalibrationEnv(gym.Env):
    """
    Offline RL calibration environment for discovering robust ABM-PDE parameters.

    Action multipliers:
    [resource_diffusion, resource_regen_rich, toxin_decay, public_good_diffusion]

    Observation (sliding window, normalized):
    [total_population, mean_health, resource_concentration,
     competition_index, cooperation_index]
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        config_path: str = "config.yaml",
        episode_steps: int = 600,
        control_interval: int = 5,
        window_size: int = 12,
        seed: int = 7,
    ) -> None:
        super().__init__()
        self.config_path = Path(config_path)
        self.seed = seed

        cfg_all = _load_yaml(self.config_path)
        model_cfg = cfg_all.get("tier3_optimized", cfg_all.get("tier3", {}))
        self.base_soa_cfg = _build_soa_cfg(model_cfg)
        self.base_env_cfg = _build_env_cfg(model_cfg)

        self.episode_steps = int(episode_steps)
        self.control_interval = int(control_interval)
        self.window_size = int(window_size)

        self.base_soa_cfg.time_steps = max(
            self.base_soa_cfg.time_steps, self.episode_steps
        )

        self.action_space = spaces.Box(
            low=np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
            high=np.array([1.5, 1.5, 1.5, 1.5], dtype=np.float32),
            shape=(4,),
            dtype=np.float32,
        )

        self.feature_dim = 5
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.window_size * self.feature_dim,),
            dtype=np.float32,
        )

        self.obs_buffer: Deque[np.ndarray] = deque(maxlen=self.window_size)
        self.prev_population: float | None = None
        self.current_episode_reward = 0.0
        self.episode_actions: List[np.ndarray] = []

        self.best_episode_reward = -np.inf
        self.best_action_multipliers = np.ones(4, dtype=np.float32)
        self.best_parameters: Dict[str, float] = {}

        self.sim: OptimizedTier3EColiSoASimulator | None = None
        self.target_sigmoid = self._build_target_sigmoid()

    def _build_target_sigmoid(self) -> np.ndarray:
        k = 0.92 * float(self.base_soa_cfg.carrying_capacity)
        n0 = max(20.0, float(self.base_soa_cfg.initial_population))
        t = np.arange(self.episode_steps + 2, dtype=np.float32)

        # Logistic profile in step-space; RL learns parameters to match this shape.
        r = 0.035
        target = k / (1.0 + ((k - n0) / max(1.0, n0)) * np.exp(-r * t))
        return target.astype(np.float32)

    def _make_simulator(self) -> OptimizedTier3EColiSoASimulator:
        soa_cfg = SoASimulatorConfig(**asdict(self.base_soa_cfg))
        env_cfg = EnvironmentConfig(**asdict(self.base_env_cfg))
        sim = OptimizedTier3EColiSoASimulator(soa_cfg, env_cfg)
        return sim

    def _obs_from_metrics(
        self, metrics_row: Dict[str, float | int | str]
    ) -> np.ndarray:
        pop = float(metrics_row["total_population"])
        mean_health = float(metrics_row["mean_health"])
        resource = float(metrics_row["resource_concentration"])
        comp = float(metrics_row["competition_index"])
        coop = float(metrics_row["cooperation_index"])

        cap = float(max(1, self.base_soa_cfg.carrying_capacity))
        resource_cap = float(max(1e-6, self.base_env_cfg.resource_cap))

        # Normalize to 0..1 bands for stable RL training.
        vec = np.array(
            [
                np.clip(pop / cap, 0.0, 1.5),
                np.clip(mean_health / 1.5, 0.0, 1.0),
                np.clip(resource / resource_cap, 0.0, 1.5),
                np.clip(comp / 0.10, 0.0, 1.5),
                np.clip(coop / 0.25, 0.0, 1.5),
            ],
            dtype=np.float32,
        )
        return np.clip(vec, 0.0, 1.0)

    def _get_stacked_obs(self) -> np.ndarray:
        if len(self.obs_buffer) == 0:
            z = np.zeros(self.feature_dim, dtype=np.float32)
            for _ in range(self.window_size):
                self.obs_buffer.append(z.copy())

        while len(self.obs_buffer) < self.window_size:
            self.obs_buffer.append(self.obs_buffer[-1].copy())

        return np.concatenate(list(self.obs_buffer), axis=0).astype(np.float32)

    def _catastrophe(self, pop: float) -> bool:
        k = float(self.base_soa_cfg.carrying_capacity)
        return (pop <= 0.0) or (pop > 1.2 * k)

    def _stationary_bonus(self, pop_series: List[float]) -> float:
        if not pop_series:
            return 0.0
        k = float(self.base_soa_cfg.carrying_capacity)
        bonus = 0.0
        for i, p in enumerate(pop_series):
            in_band = (0.9 * k) <= p <= (1.1 * k)
            if self.prev_population is None and i == 0:
                dp = 0.0
            elif i == 0:
                dp = p - float(self.prev_population)
            else:
                dp = p - pop_series[i - 1]
            stationary = abs(dp) <= 0.01 * k
            if in_band and stationary:
                bonus += 1.0
        return bonus

    def _base_reward(self, sim_pops: List[float], start_step: int) -> float:
        if not sim_pops:
            return 0.0
        s = start_step
        e = min(start_step + len(sim_pops), len(self.target_sigmoid))
        target = self.target_sigmoid[s:e]
        actual = np.asarray(sim_pops[: len(target)], dtype=np.float32)

        k = float(max(1.0, self.base_soa_cfg.carrying_capacity))
        mse = float(np.mean(((actual - target) / k) ** 2))
        return -mse

    def _update_best(self) -> None:
        if self.current_episode_reward <= self.best_episode_reward:
            return

        self.best_episode_reward = self.current_episode_reward
        if self.episode_actions:
            avg_action = np.mean(np.vstack(self.episode_actions), axis=0)
        else:
            avg_action = np.ones(4, dtype=np.float32)

        self.best_action_multipliers = avg_action.astype(np.float32)
        self.best_parameters = self.suggest_parameters_from_action(
            self.best_action_multipliers
        )

    def suggest_parameters_from_action(self, action: np.ndarray) -> Dict[str, float]:
        a = np.asarray(action, dtype=np.float32)
        return {
            "resource_diffusion": float(
                np.clip(self.base_env_cfg.resource_diffusion * a[0], 0.005, 0.35)
            ),
            "resource_regen_rich": float(
                np.clip(self.base_env_cfg.resource_regen_rich * a[1], 0.005, 0.20)
            ),
            "toxin_decay": float(
                np.clip(self.base_env_cfg.toxin_decay * a[2], 0.02, 0.95)
            ),
            "public_good_diffusion": float(
                np.clip(self.base_env_cfg.public_good_diffusion * a[3], 0.01, 0.80)
            ),
        }

    def write_best_parameter_report(
        self, output_path: str = "best_calibrated_parameters.yaml"
    ) -> Dict[str, float]:
        report = {
            "best_episode_reward": float(self.best_episode_reward),
            "best_action_multipliers": [
                float(x) for x in self.best_action_multipliers.tolist()
            ],
            "best_found_parameters": self.best_parameters,
            "reward_definition": {
                "base": "-MSE(sim_pop, target_sigmoid)",
                "stability_bonus": "+1 per stationary step within 10% of K",
                "catastrophe_penalty": "-10000 if extinction or population > 1.2K",
            },
        }
        with Path(output_path).open("w", encoding="utf-8") as f:
            yaml.safe_dump(report, f, sort_keys=False)
        return report

    def reset(self, *, seed: int | None = None, options: Dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.seed = int(seed)

        self.sim = self._make_simulator()
        self.obs_buffer.clear()
        self.prev_population = None
        self.current_episode_reward = 0.0
        self.episode_actions = []

        # Bootstrap first metric row without action.
        first_row = self.sim.step()
        obs_vec = self._obs_from_metrics(first_row)
        for _ in range(self.window_size):
            self.obs_buffer.append(obs_vec.copy())

        obs = self._get_stacked_obs()
        info = {
            "time_step": int(first_row["time_step"]),
            "total_population": float(first_row["total_population"]),
        }
        self.prev_population = float(first_row["total_population"])
        return obs, info

    def step(self, action: np.ndarray):
        if self.sim is None:
            raise RuntimeError("Environment not reset. Call reset() before step().")

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        self.sim.apply_environment_multipliers(action)
        self.episode_actions.append(action.copy())

        start_step = self.sim.current_step
        pop_series: List[float] = []
        terminated = False

        last_row: Dict[str, float | int | str] | None = None
        for _ in range(self.control_interval):
            last_row = self.sim.step()
            pop = float(last_row["total_population"])
            pop_series.append(pop)
            self.obs_buffer.append(self._obs_from_metrics(last_row))

            if self._catastrophe(pop):
                terminated = True
                break
            if self.sim.current_step >= self.episode_steps:
                terminated = True
                break

        if last_row is None:
            last_row = self.sim.metrics_rows[-1]

        r_base = self._base_reward(pop_series, start_step)
        r_stability = self._stationary_bonus(pop_series)
        reward = r_base + r_stability

        catastrophe = any(self._catastrophe(p) for p in pop_series)
        if catastrophe:
            reward -= 10000.0

        self.current_episode_reward += reward

        truncated = False
        done = bool(terminated)

        if done:
            self._update_best()

        obs = self._get_stacked_obs()

        if pop_series:
            self.prev_population = pop_series[-1]

        info = {
            "reward_base": float(r_base),
            "reward_stability": float(r_stability),
            "catastrophe": catastrophe,
            "current_step": int(self.sim.current_step),
            "population": float(last_row["total_population"]),
            "episode_reward": float(self.current_episode_reward),
        }

        return obs, float(reward), done, truncated, info


# -------------------------
# Training snippet (SB3)
# -------------------------


def train_calibration_agent(
    config_path: str = "config.yaml",
    total_timesteps: int = 50000,
    algorithm: str = "PPO",
    model_path: str = "bacterial_calibrator_model",
    best_param_report: str = "best_calibrated_parameters.yaml",
):
    """
    Minimal offline-training snippet.
    Supports PPO or SAC from Stable-Baselines3.
    """
    try:
        from stable_baselines3 import PPO, SAC
    except Exception as e:  # pragma: no cover
        raise ImportError(
            "stable-baselines3 is required for training. Install via requirements extras."
        ) from e

    env = BacterialCalibrationEnv(config_path=config_path)

    algo = algorithm.upper().strip()
    if algo == "PPO":
        model = PPO(
            "MlpPolicy", env, verbose=1, n_steps=256, batch_size=256, gamma=0.995
        )
    elif algo == "SAC":
        model = SAC("MlpPolicy", env, verbose=1, batch_size=256, gamma=0.995)
    else:
        raise ValueError("algorithm must be 'PPO' or 'SAC'.")

    model.learn(total_timesteps=int(total_timesteps))
    model.save(model_path)

    report = env.write_best_parameter_report(best_param_report)
    return model, report


if __name__ == "__main__":
    # Example quick-start (small timesteps for smoke run).
    # Increase for real calibration.
    # model, report = train_calibration_agent(total_timesteps=10000, algorithm="PPO")
    from calibration_env import train_calibration_agent

    train_calibration_agent(total_timesteps=50000, algorithm="PPO")
    pass
