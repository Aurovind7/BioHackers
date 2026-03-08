from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

from calibration_env import BacterialCalibrationEnv


def _run_fixed_policy_episode(env: BacterialCalibrationEnv, action: np.ndarray) -> Dict[str, float]:
    obs, info = env.reset()
    done = False
    ep_reward = 0.0
    populations: List[float] = []
    catastrophes = 0

    while not done:
        obs, reward, done, truncated, step_info = env.step(action)
        ep_reward += float(reward)
        populations.append(float(step_info["population"]))
        if bool(step_info["catastrophe"]):
            catastrophes = 1

    target = env.target_sigmoid[: len(populations)]
    actual = np.asarray(populations, dtype=np.float32)
    k = float(max(1.0, env.base_soa_cfg.carrying_capacity))
    mse_norm = float(np.mean(((actual - target) / k) ** 2)) if len(actual) > 0 else np.nan

    return {
        "episode_reward": ep_reward,
        "final_population": float(populations[-1]) if populations else 0.0,
        "peak_population": float(np.max(populations)) if populations else 0.0,
        "mean_population": float(np.mean(populations)) if populations else 0.0,
        "catastrophe": catastrophes,
        "mse_to_target": mse_norm,
    }


def evaluate_calibration(
    config_path: str = "config.yaml",
    best_yaml: str = "best_calibrated_parameters.yaml",
    episodes: int = 8,
    output_csv: str = "calibration_policy_comparison.csv",
    output_md: str = "calibration_policy_comparison.md",
) -> pd.DataFrame:
    env = BacterialCalibrationEnv(config_path=config_path)

    best_action = np.ones(4, dtype=np.float32)
    p = Path(best_yaml)
    if p.exists():
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        best = data.get("best_action_multipliers")
        if isinstance(best, list) and len(best) == 4:
            best_action = np.asarray(best, dtype=np.float32)

    policies = {
        "baseline_action_ones": np.ones(4, dtype=np.float32),
        "best_found_action": best_action,
    }

    rows = []

    for name, action in policies.items():
        for ep in range(episodes):
            r = _run_fixed_policy_episode(env, action)
            r["policy"] = name
            r["episode"] = ep
            rows.append(r)

    # Random policy baseline: one random constant action per episode.
    rng = np.random.default_rng(123)
    for ep in range(episodes):
        action = rng.uniform(0.5, 1.5, size=4).astype(np.float32)
        r = _run_fixed_policy_episode(env, action)
        r["policy"] = "random_constant_action"
        r["episode"] = ep
        rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)

    agg = (
        df.groupby("policy", as_index=False)
        .agg(
            mean_episode_reward=("episode_reward", "mean"),
            std_episode_reward=("episode_reward", "std"),
            mean_final_population=("final_population", "mean"),
            mean_peak_population=("peak_population", "mean"),
            catastrophe_rate=("catastrophe", "mean"),
            mean_mse_to_target=("mse_to_target", "mean"),
        )
        .sort_values("mean_episode_reward", ascending=False)
    )

    lines = [
        "# Calibration Policy Comparison",
        "",
        f"Episodes per policy: {episodes}",
        "",
        agg.to_markdown(index=False),
        "",
        "Interpretation:",
        "- Higher `mean_episode_reward` is better.",
        "- Lower `mean_mse_to_target` is better.",
        "- `catastrophe_rate` should be near 0.",
    ]
    Path(output_md).write_text("\n".join(lines), encoding="utf-8")

    return agg


if __name__ == "__main__":
    summary = evaluate_calibration()
    print(summary)
