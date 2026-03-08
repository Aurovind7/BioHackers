from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class EnvironmentConfig:
    grid_width: int = 45
    grid_height: int = 45
    environment_type: str = "resource-depleted"  # resource-rich or resource-depleted
    resource_regen_rich: float = 0.050
    resource_regen_depleted: float = 0.018
    resource_noise: float = 0.007
    resource_diffusion: float = 0.08
    resource_cap: float = 3.2
    resource_feedback_strength: float = 0.55
    resource_regen_floor_fraction: float = 0.35

    antibiotic_mode: str = "gradual"  # none, gradual, spike
    antibiotic_start_step: int = 120
    antibiotic_ramp_steps: int = 130
    antibiotic_peak: float = 0.85
    antibiotic_spike_step: int = 180
    antibiotic_spike_height: float = 1.00
    antibiotic_spike_decay: float = 0.04

    public_good_decay: float = 0.10
    public_good_diffusion: float = 0.20
    toxin_decay: float = 0.22
    toxin_diffusion: float = 0.14


class BacterialEnvironment:
    def __init__(self, cfg: EnvironmentConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng

        self.height = cfg.grid_height
        self.width = cfg.grid_width

        self.resource = self._init_resource_grid()
        self.public_goods = np.zeros((self.height, self.width), dtype=np.float32)
        self.toxins = np.zeros((self.height, self.width), dtype=np.float32)
        self.antibiotic_level = 0.0

    def _init_resource_grid(self) -> np.ndarray:
        if self.cfg.environment_type == "resource-depleted":
            base, jitter = 0.42, 0.10
        else:
            base, jitter = 1.10, 0.18
        grid = base + self.rng.normal(0.0, jitter, size=(self.height, self.width))
        return np.clip(grid, 0.01, self.cfg.resource_cap).astype(np.float32)

    @staticmethod
    def diffuse(field: np.ndarray, diffusion: float) -> np.ndarray:
        if diffusion <= 0.0:
            return field
        up = np.roll(field, -1, axis=0)
        down = np.roll(field, 1, axis=0)
        left = np.roll(field, -1, axis=1)
        right = np.roll(field, 1, axis=1)
        laplace = up + down + left + right - 4.0 * field
        return field + diffusion * laplace

    def update_antibiotic(self, step: int) -> float:
        mode = self.cfg.antibiotic_mode
        if mode == "none":
            self.antibiotic_level = 0.0
        elif mode == "gradual":
            if step < self.cfg.antibiotic_start_step:
                self.antibiotic_level = 0.0
            else:
                progress = (step - self.cfg.antibiotic_start_step) / max(1, self.cfg.antibiotic_ramp_steps)
                self.antibiotic_level = float(np.clip(progress * self.cfg.antibiotic_peak, 0.0, self.cfg.antibiotic_peak))
        elif mode == "spike":
            if step < self.cfg.antibiotic_spike_step:
                self.antibiotic_level = 0.0
            else:
                dt = step - self.cfg.antibiotic_spike_step
                self.antibiotic_level = float(self.cfg.antibiotic_spike_height * math.exp(-self.cfg.antibiotic_spike_decay * dt))
        else:
            self.antibiotic_level = 0.0
        return self.antibiotic_level

    def regenerate_resources(self, population: int | None = None, carrying_capacity: int | None = None) -> None:
        regen = self.cfg.resource_regen_depleted if self.cfg.environment_type == "resource-depleted" else self.cfg.resource_regen_rich

        effective_regen = regen
        if population is not None and carrying_capacity is not None and carrying_capacity > 0:
            pop_frac = float(np.clip(population / carrying_capacity, 0.0, 1.5))
            pressure_factor = 1.0 - self.cfg.resource_feedback_strength * pop_frac
            pressure_factor = max(self.cfg.resource_regen_floor_fraction, pressure_factor)
            effective_regen = regen * pressure_factor

        self.resource += effective_regen
        self.resource += self.rng.normal(0.0, self.cfg.resource_noise, size=self.resource.shape).astype(np.float32)
        self.resource = self.diffuse(self.resource, self.cfg.resource_diffusion)
        self.resource = np.clip(self.resource, 0.0, self.cfg.resource_cap)

    @staticmethod
    def diffuse_and_decay(field: np.ndarray, diffusion: float, decay: float) -> np.ndarray:
        up = np.roll(field, -1, axis=0)
        down = np.roll(field, 1, axis=0)
        left = np.roll(field, -1, axis=1)
        right = np.roll(field, 1, axis=1)
        laplace = up + down + left + right - 4.0 * field
        updated = field + diffusion * laplace
        updated *= (1.0 - decay)
        return np.clip(updated, 0.0, None)

    def update_secreted_fields(self) -> None:
        self.public_goods = self.diffuse_and_decay(
            self.public_goods, self.cfg.public_good_diffusion, self.cfg.public_good_decay
        )
        self.toxins = self.diffuse_and_decay(self.toxins, self.cfg.toxin_diffusion, self.cfg.toxin_decay)

    def consume_resource(self, y: int, x: int, amount: float) -> float:
        local = float(self.resource[y, x])
        consumed = min(local, amount)
        self.resource[y, x] = max(0.0, local - consumed)
        return consumed

    def add_public_good(self, y: int, x: int, amount: float) -> None:
        self.public_goods[y, x] += amount

    def add_toxin(self, y: int, x: int, amount: float) -> None:
        self.toxins[y, x] += amount
