from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml

from agent import default_strain_traits
from environment import BacterialEnvironment, EnvironmentConfig
from visualize import save_all_charts


@dataclass
class SoASimulatorConfig:
    grid_width: int = 100
    grid_height: int = 100
    carrying_capacity: int = 20000
    time_steps: int = 1200
    random_seed: int = 7

    # Time calibration
    step_minutes: float = 3.0
    reference_generation_minutes: float = 25.0
    min_division_minutes: float = 22.0

    # Initial conditions
    initial_population: int = 1000
    initial_genotype_mix: Dict[str, float] = None  # type: ignore[assignment]

    # Biology
    monod_half_sat: float = 0.28
    base_uptake: float = 0.065
    mutation_rate: float = 0.015
    mutation_std: float = 0.05
    max_effective_mutation_rate: float = 0.10
    base_death_rate: float = 0.006
    hgt_base_rate: float = 0.08
    hgt_blend: float = 0.35

    quorum_weight_density: float = 0.70
    quorum_weight_public_good: float = 0.30

    dormancy_health_threshold: float = 0.45
    starvation_threshold: float = 0.06
    min_division_resource: float = 0.10

    # Fitness coefficients
    cooperation_field_bonus: float = 0.20
    antibiotic_stress_coeff: float = 0.30
    toxin_stress_coeff: float = 0.16
    crowding_penalty_coeff: float = 0.14

    # Output
    snapshot_interval: int = 30

    def __post_init__(self) -> None:
        if self.initial_genotype_mix is None:
            self.initial_genotype_mix = {"WT": 0.62, "RES": 0.23, "COOP": 0.15}


class OptimizedTier3EColiSoASimulator:
    """
    High-performance E. coli simulator using Structure-of-Arrays (SoA).

    Core SoA state:
    - presence_mask (bool HxW)
    - genotype_id_grid (int32 HxW)
    - health_array, age_array
    - trait arrays: growth_rate, resistance, toxin_production, cooperation,
      quorum_threshold, hgt_propensity, uptake_efficiency
    """

    TRAIT_KEYS = (
        "growth_rate",
        "resistance",
        "toxin_production",
        "cooperation",
        "quorum_threshold",
        "hgt_propensity",
        "uptake_efficiency",
    )

    def __init__(self, cfg: SoASimulatorConfig, env_cfg: EnvironmentConfig | None = None) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.random_seed)

        if env_cfg is None:
            env_cfg = EnvironmentConfig(
                grid_width=cfg.grid_width,
                grid_height=cfg.grid_height,
                environment_type="resource-rich",
                resource_regen_rich=0.045,
                resource_regen_depleted=0.022,
                resource_noise=0.006,
                resource_diffusion=0.10,
                resource_cap=2.8,
                resource_feedback_strength=0.58,
                resource_regen_floor_fraction=0.32,
                antibiotic_mode="gradual",
                antibiotic_start_step=200,
                antibiotic_ramp_steps=250,
                antibiotic_peak=0.72,
                antibiotic_spike_step=300,
                antibiotic_spike_height=0.90,
                antibiotic_spike_decay=0.03,
                public_good_decay=0.08,
                public_good_diffusion=0.22,
                toxin_decay=0.18,
                toxin_diffusion=0.16,
            )

        self.env = BacterialEnvironment(env_cfg, self.rng)

        self.h = cfg.grid_height
        self.w = cfg.grid_width
        self.max_sites = self.h * self.w
        self.carrying_capacity = min(cfg.carrying_capacity, self.max_sites)

        self.presence_mask = np.zeros((self.h, self.w), dtype=bool)
        self.genotype_id_grid = np.zeros((self.h, self.w), dtype=np.int32)
        self.health_array = np.zeros((self.h, self.w), dtype=np.float32)
        self.age_array = np.zeros((self.h, self.w), dtype=np.int32)

        self.traits = {k: np.zeros((self.h, self.w), dtype=np.float32) for k in self.TRAIT_KEYS}

        self.base_strains = default_strain_traits()

        self.label_to_id: Dict[str, int] = {}
        self.id_to_label: Dict[int, str] = {}
        self.known_genotypes = set()
        self.tracked_genotype_X_label: str | None = None

        self.current_step = 0
        self.metrics_rows: List[Dict[str, float | int | str]] = []
        self.genotype_density_rows: List[Dict[str, float | int]] = []
        self.snapshots: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []

        self.base_env_params = {
            "resource_diffusion": float(self.env.cfg.resource_diffusion),
            "resource_regen_rich": float(self.env.cfg.resource_regen_rich),
            "toxin_decay": float(self.env.cfg.toxin_decay),
            "public_good_diffusion": float(self.env.cfg.public_good_diffusion),
        }

        self.max_division_prob = self._max_division_prob_from_time()

        self._register_initial_labels()
        self._seed_initial_population()

    # -------------------------
    # Initialization and utils
    # -------------------------

    def _max_division_prob_from_time(self) -> float:
        """
        Cap division probability so that doubling cannot be faster than min_division_minutes.
        For dt minutes per step: p_max = 1 - exp(-ln(2) * dt / min_division_minutes)
        """
        dt = max(1e-6, float(self.cfg.step_minutes))
        tau = max(1e-6, float(self.cfg.min_division_minutes))
        p = 1.0 - np.exp(-np.log(2.0) * dt / tau)
        return float(np.clip(p, 1e-4, 0.35))

    def _register_label(self, label: str) -> int:
        if label in self.label_to_id:
            return self.label_to_id[label]
        new_id = len(self.label_to_id) + 1
        self.label_to_id[label] = new_id
        self.id_to_label[new_id] = label
        self.known_genotypes.add(label)
        return new_id

    def _register_initial_labels(self) -> None:
        for label in self.base_strains.keys():
            self._register_label(label)

    def _seed_initial_population(self) -> None:
        n_seed = min(self.cfg.initial_population, self.carrying_capacity, self.max_sites)
        all_lin = np.arange(self.max_sites)
        chosen_lin = self.rng.choice(all_lin, size=n_seed, replace=False)
        ys = chosen_lin // self.w
        xs = chosen_lin % self.w

        labels = list(self.cfg.initial_genotype_mix.keys())
        probs = np.array(list(self.cfg.initial_genotype_mix.values()), dtype=np.float64)
        probs = probs / probs.sum()
        picked = self.rng.choice(labels, size=n_seed, p=probs)

        self.presence_mask[ys, xs] = True
        self.health_array[ys, xs] = np.clip(self.rng.normal(1.0, 0.05, size=n_seed), 0.75, 1.25)

        for label in labels:
            mask = picked == label
            if not np.any(mask):
                continue
            y = ys[mask]
            x = xs[mask]
            gid = self._register_label(label)
            self.genotype_id_grid[y, x] = gid

            tr = self.base_strains[label]
            self.traits["growth_rate"][y, x] = tr.growth_rate
            self.traits["resistance"][y, x] = tr.resistance
            self.traits["toxin_production"][y, x] = tr.toxin_production
            self.traits["cooperation"][y, x] = tr.cooperation
            self.traits["quorum_threshold"][y, x] = tr.quorum_threshold
            self.traits["hgt_propensity"][y, x] = tr.hgt_propensity
            self.traits["uptake_efficiency"][y, x] = tr.uptake_efficiency

    @staticmethod
    def _neighbor_sum(arr: np.ndarray) -> np.ndarray:
        total = np.zeros_like(arr, dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                total += np.roll(np.roll(arr, dy, axis=0), dx, axis=1)
        return total

    def _mutant_label_from_traits(
        self,
        growth: float,
        resistance: float,
        cooperation: float,
        toxin: float,
        uptake: float,
    ) -> str:
        g_bin = int(np.clip(np.floor(growth * 12), 0, 30))
        r_bin = int(np.clip(np.floor(resistance * 12), 0, 12))
        c_bin = int(np.clip(np.floor(cooperation * 12), 0, 12))
        t_bin = int(np.clip(np.floor(toxin * 12), 0, 12))
        u_bin = int(np.clip(np.floor(uptake * 8), 0, 20))
        return f"MUT_G{g_bin:02d}_R{r_bin:02d}_C{c_bin:02d}_T{t_bin:02d}_U{u_bin:02d}"

    def _clear_cells(self, clear_mask: np.ndarray) -> None:
        if not np.any(clear_mask):
            return
        self.presence_mask[clear_mask] = False
        self.genotype_id_grid[clear_mask] = 0
        self.health_array[clear_mask] = 0.0
        self.age_array[clear_mask] = 0
        for key in self.TRAIT_KEYS:
            self.traits[key][clear_mask] = 0.0

    # -------------------------
    # Scientific model dynamics
    # -------------------------

    def _compute_fitness(self, presence: np.ndarray, density: np.ndarray) -> np.ndarray:
        r = self.env.resource
        pg = self.env.public_goods
        tox = self.env.toxins

        monod = r / (self.cfg.monod_half_sat + r + 1e-12)
        g = self.traits["growth_rate"]

        s_ant = self.cfg.antibiotic_stress_coeff * self.env.antibiotic_level * (1.0 - self.traits["resistance"])
        s_tox = self.cfg.toxin_stress_coeff * tox

        b = self.cfg.cooperation_field_bonus * self.traits["cooperation"]
        raw = g * monod + (b * pg) - (s_ant + s_tox) - self.cfg.crowding_penalty_coeff * density

        fit = np.clip(raw, 0.0, 2.5).astype(np.float32)
        fit[~presence] = 0.0
        return fit

    def _apply_hgt_blur(self, presence: np.ndarray, density: np.ndarray, neighbor_count: np.ndarray) -> None:
        if not np.any(presence):
            return

        hgt_prob = (
            self.cfg.hgt_base_rate
            * self.traits["hgt_propensity"]
            * (1.0 + 0.8 * self.env.antibiotic_level + 0.2 * density)
        )
        hgt_prob = np.clip(hgt_prob, 0.0, 0.9)

        rand = self.rng.random(size=hgt_prob.shape)
        hgt_mask = presence & (neighbor_count > 0) & (rand < hgt_prob)
        if not np.any(hgt_mask):
            return

        occ = presence.astype(np.float32)
        denom = np.maximum(neighbor_count, 1.0)

        for key in ("resistance", "cooperation", "toxin_production"):
            arr = self.traits[key]
            neigh_mean = self._neighbor_sum(arr * occ) / denom
            arr[hgt_mask] = (1.0 - self.cfg.hgt_blend) * arr[hgt_mask] + self.cfg.hgt_blend * neigh_mean[hgt_mask]

        self.traits["resistance"][:] = np.clip(self.traits["resistance"], 0.01, 0.99)
        self.traits["cooperation"][:] = np.clip(self.traits["cooperation"], 0.0, 0.99)
        self.traits["toxin_production"][:] = np.clip(self.traits["toxin_production"], 0.0, 0.99)

    def _perform_births(
        self,
        division_candidates: np.ndarray,
        starvation_field: np.ndarray,
    ) -> int:
        cy, cx = np.where(division_candidates)
        n = cy.size
        if n == 0:
            return 0

        dy = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
        dx = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)

        picks = self.rng.integers(0, 8, size=n)
        ty = cy + dy[picks]
        tx = cx + dx[picks]

        in_bounds = (ty >= 0) & (ty < self.h) & (tx >= 0) & (tx < self.w)
        if not np.any(in_bounds):
            return 0

        cy = cy[in_bounds]
        cx = cx[in_bounds]
        ty = ty[in_bounds]
        tx = tx[in_bounds]

        target_empty = ~self.presence_mask[ty, tx]
        if not np.any(target_empty):
            return 0

        cy = cy[target_empty]
        cx = cx[target_empty]
        ty = ty[target_empty]
        tx = tx[target_empty]

        # Resolve collisions: shuffle then keep first claimant for each target.
        n_valid = cy.size
        perm = self.rng.permutation(n_valid)
        target_lin = ty * self.w + tx
        target_lin_perm = target_lin[perm]
        _, first = np.unique(target_lin_perm, return_index=True)
        chosen = perm[first]

        py = cy[chosen]
        px = cx[chosen]
        by = ty[chosen]
        bx = tx[chosen]

        births = py.size
        if births == 0:
            return 0

        self.presence_mask[by, bx] = True
        self.age_array[by, bx] = 0
        self.health_array[by, bx] = np.clip(self.health_array[py, px] * self.rng.uniform(0.92, 1.06, size=births), 0.2, 1.4)

        for key in self.TRAIT_KEYS:
            self.traits[key][by, bx] = self.traits[key][py, px]

        self.genotype_id_grid[by, bx] = self.genotype_id_grid[py, px]

        eff_mut = np.clip(
            self.cfg.mutation_rate * (1.0 + 0.5 * self.env.antibiotic_level + 0.4 * starvation_field[py, px]),
            0.0,
            self.cfg.max_effective_mutation_rate,
        )
        mut_mask = self.rng.random(size=births) < eff_mut
        if not np.any(mut_mask):
            return 0

        my = by[mut_mask]
        mx = bx[mut_mask]
        m = my.size

        # Mutate selected newborns.
        std = self.cfg.mutation_std
        self.traits["growth_rate"][my, mx] = np.clip(
            self.traits["growth_rate"][my, mx] + self.rng.normal(0.0, std, size=m), 0.20, 1.40
        )
        self.traits["resistance"][my, mx] = np.clip(
            self.traits["resistance"][my, mx] + self.rng.normal(0.0, std, size=m), 0.01, 0.99
        )
        self.traits["toxin_production"][my, mx] = np.clip(
            self.traits["toxin_production"][my, mx] + self.rng.normal(0.0, std, size=m), 0.00, 0.99
        )
        self.traits["cooperation"][my, mx] = np.clip(
            self.traits["cooperation"][my, mx] + self.rng.normal(0.0, std, size=m), 0.00, 0.99
        )
        self.traits["quorum_threshold"][my, mx] = np.clip(
            self.traits["quorum_threshold"][my, mx] + self.rng.normal(0.0, std * 0.5, size=m), 0.10, 0.95
        )
        self.traits["hgt_propensity"][my, mx] = np.clip(
            self.traits["hgt_propensity"][my, mx] + self.rng.normal(0.0, std, size=m), 0.01, 0.99
        )
        self.traits["uptake_efficiency"][my, mx] = np.clip(
            self.traits["uptake_efficiency"][my, mx] + self.rng.normal(0.0, std, size=m), 0.20, 1.60
        )

        novel_mutations = 0
        for yy, xx in zip(my, mx):
            label = self._mutant_label_from_traits(
                float(self.traits["growth_rate"][yy, xx]),
                float(self.traits["resistance"][yy, xx]),
                float(self.traits["cooperation"][yy, xx]),
                float(self.traits["toxin_production"][yy, xx]),
                float(self.traits["uptake_efficiency"][yy, xx]),
            )

            is_novel = label not in self.known_genotypes
            gid = self._register_label(label)
            self.genotype_id_grid[yy, xx] = gid

            if is_novel:
                novel_mutations += 1
                if self.tracked_genotype_X_label is None:
                    self.tracked_genotype_X_label = label

        return novel_mutations

    def apply_environment_multipliers(self, action_multipliers: np.ndarray) -> None:
        """
        Action order:
        [resource_diffusion, resource_regen_rich, toxin_decay, public_good_diffusion]
        """
        multipliers = np.asarray(action_multipliers, dtype=np.float32)
        if multipliers.shape[0] != 4:
            raise ValueError("Expected 4 action multipliers.")

        self.env.cfg.resource_diffusion = float(np.clip(self.base_env_params["resource_diffusion"] * multipliers[0], 0.005, 0.35))
        self.env.cfg.resource_regen_rich = float(np.clip(self.base_env_params["resource_regen_rich"] * multipliers[1], 0.005, 0.20))
        self.env.cfg.toxin_decay = float(np.clip(self.base_env_params["toxin_decay"] * multipliers[2], 0.02, 0.95))
        self.env.cfg.public_good_diffusion = float(np.clip(self.base_env_params["public_good_diffusion"] * multipliers[3], 0.01, 0.80))

    # -------------------------
    # Metrics and reporting
    # -------------------------

    def _build_genotype_map(self) -> np.ndarray:
        return self.genotype_id_grid.copy()

    def _collect_state_metrics(self, novel_mutation_count: int, prev_population: int) -> Dict[str, float | int | str]:
        pop = int(self.presence_mask.sum())

        if pop > 0:
            density = self._neighbor_sum(self.presence_mask.astype(np.float32)) / 8.0
            fit = self._compute_fitness(self.presence_mask, density)
            mean_fit = float(fit[self.presence_mask].mean())
            mean_health = float(self.health_array[self.presence_mask].mean())
        else:
            mean_fit = 0.0
            mean_health = 0.0

        geno_counts = Counter()
        if pop > 0:
            ids = self.genotype_id_grid[self.presence_mask]
            unique_ids, counts = np.unique(ids, return_counts=True)
            for gid, cnt in zip(unique_ids.tolist(), counts.tolist()):
                label = self.id_to_label.get(int(gid), f"G{int(gid)}")
                geno_counts[label] = int(cnt)

        genotype_x_density = 0.0
        if self.tracked_genotype_X_label and pop > 0:
            genotype_x_density = geno_counts.get(self.tracked_genotype_X_label, 0) / pop

        total_mutant_density = 0.0
        if pop > 0:
            total_mutant_density = sum(v for k, v in geno_counts.items() if str(k).startswith("MUT_")) / pop

        coop_index = float(self.env.public_goods.sum() / max(1, pop))
        comp_index = float(self.env.toxins.sum() / max(1, pop))

        time_minutes = self.current_step * float(self.cfg.step_minutes)
        generation = time_minutes / max(1e-6, float(self.cfg.reference_generation_minutes))

        row = {
            "time_step": self.current_step,
            "time_minutes": time_minutes,
            "total_population": pop,
            "resource_concentration": float(self.env.resource.mean()),
            "genotype_X_density": float(genotype_x_density),
            "mutation_frequency": float(novel_mutation_count / max(1, prev_population)),
            "cooperation_index": coop_index,
            "competition_index": comp_index,
            "antibiotic_level": float(self.env.antibiotic_level),
            "mean_fitness": mean_fit,
            "mean_health": mean_health,
            "total_mutant_density": float(total_mutant_density),
            "tracked_genotype_X": self.tracked_genotype_X_label or "",
            "generation": generation,
        }

        geno_row: Dict[str, float | int] = {"time_step": self.current_step}
        if pop > 0:
            for label, count in geno_counts.items():
                geno_row[str(label)] = count / pop

        self.metrics_rows.append(row)
        self.genotype_density_rows.append(geno_row)
        return row

    def get_observation_vector(self) -> np.ndarray:
        pop = float(self.presence_mask.sum())
        cap = float(max(1, self.carrying_capacity))
        mean_health = float(self.health_array[self.presence_mask].mean()) if pop > 0 else 0.0
        return np.array(
            [
                pop / cap,
                mean_health / 1.5,
                float(self.env.resource.mean()) / max(1e-6, float(self.env.cfg.resource_cap)),
                float(self.env.toxins.sum() / max(1.0, pop)),
                float(self.env.public_goods.sum() / max(1.0, pop)),
            ],
            dtype=np.float32,
        )

    # -------------------------
    # Main step/run
    # -------------------------

    def step(self) -> Dict[str, float | int | str]:
        prev_population = int(self.presence_mask.sum())
        novel_mutation_count = 0

        self.env.update_antibiotic(self.current_step)
        self.env.regenerate_resources(population=prev_population, carrying_capacity=self.carrying_capacity)

        if prev_population > 0:
            presence = self.presence_mask
            presence_f = presence.astype(np.float32)

            neighbor_count = self._neighbor_sum(presence_f)
            density = neighbor_count / 8.0

            quorum_signal = (
                self.cfg.quorum_weight_density * density
                + self.cfg.quorum_weight_public_good * self.env.public_goods
            )
            quorum_on = presence & (quorum_signal >= self.traits["quorum_threshold"])

            secreted_pg = 0.065 * self.traits["cooperation"] * quorum_on.astype(np.float32)
            self.env.public_goods += secreted_pg
            self.health_array -= 0.02 * secreted_pg

            tox_out = 0.040 * self.traits["toxin_production"] * quorum_on.astype(np.float32)
            self.env.toxins += tox_out
            self.health_array -= 0.025 * tox_out

            self._apply_hgt_blur(presence, density, neighbor_count)

            local_r = self.env.resource
            monod = local_r / (self.cfg.monod_half_sat + local_r + 1e-12)
            antibiotic_stress = self.env.antibiotic_level * (1.0 - self.traits["resistance"])
            toxin_stress = self.env.toxins
            starvation = np.maximum(0.0, self.cfg.starvation_threshold - local_r)

            dormant = presence & (self.health_array < self.cfg.dormancy_health_threshold) & (local_r < self.cfg.min_division_resource)
            metabolic = np.where(dormant, 0.55, 1.0).astype(np.float32)

            self.health_array += metabolic * (0.055 * monod + 0.018 * self.env.public_goods)
            self.health_array -= metabolic * (
                0.045 * antibiotic_stress + 0.030 * toxin_stress + 0.060 * starvation + 0.012
            )
            self.health_array = np.clip(self.health_array, 0.01, 1.5)

            uptake = self.cfg.base_uptake * self.traits["uptake_efficiency"] * (0.8 + 0.4 * monod)
            uptake = np.where(dormant, uptake * 0.45, uptake)
            uptake = np.where(presence, uptake, 0.0)

            consumed = np.minimum(self.env.resource, uptake)
            self.env.resource -= consumed

            fragility = np.maximum(0.0, 0.52 - self.health_array)
            death_prob = (
                self.cfg.base_death_rate
                + 0.16 * fragility
                + 0.10 * antibiotic_stress
                + 0.08 * toxin_stress
                + 0.10 * starvation
            )
            death_prob = np.where(dormant, death_prob * 0.75, death_prob)
            death_prob = np.clip(death_prob, 0.0, 0.65)

            death_mask = presence & (self.rng.random(size=death_prob.shape) < death_prob)
            self._clear_cells(death_mask)

            # Recompute for survivors.
            presence = self.presence_mask
            pop_after_death = int(presence.sum())

            if pop_after_death > 0:
                presence_f = presence.astype(np.float32)
                density = self._neighbor_sum(presence_f) / 8.0
                fitness = self._compute_fitness(presence, density)

                capacity_factor = max(0.0, 1.0 - (pop_after_death / max(1.0, self.carrying_capacity)))
                fitness_norm = np.clip(fitness / 1.8, 0.0, 1.0)
                division_prob = self.max_division_prob * fitness_norm * capacity_factor
                division_prob = np.where(self.env.resource >= self.cfg.min_division_resource, division_prob, 0.0)
                division_prob = np.where(presence, division_prob, 0.0)

                divide_mask = presence & (self.rng.random(size=division_prob.shape) < division_prob)
                novel_mutation_count = self._perform_births(divide_mask, starvation)

                self.age_array[presence] += 1

        self.env.update_secreted_fields()

        metrics_row = self._collect_state_metrics(novel_mutation_count, prev_population)

        if (self.current_step % max(1, self.cfg.snapshot_interval)) == 0:
            self.snapshots.append(
                (
                    self.current_step,
                    self._build_genotype_map(),
                    self.env.public_goods.copy(),
                    self.env.toxins.copy(),
                )
            )

        self.current_step += 1
        return metrics_row

    def run(self, time_steps: int | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, List[Tuple[int, np.ndarray]]]:
        n_steps = int(self.cfg.time_steps if time_steps is None else time_steps)
        for _ in range(n_steps + 1):
            self.step()

        metrics_df = pd.DataFrame(self.metrics_rows)
        genotype_df = pd.DataFrame(self.genotype_density_rows).fillna(0.0)
        final_snapshot = (
            self.current_step,
            self._build_genotype_map(),
            self.env.public_goods.copy(),
            self.env.toxins.copy(),
        )
        self.snapshots.append(final_snapshot)
        return metrics_df, genotype_df, self.snapshots


# -------------------------
# Output helpers
# -------------------------


def compress_genotype_density(genotype_df: pd.DataFrame, keep_mutants: int = 50) -> pd.DataFrame:
    if genotype_df.empty:
        return genotype_df

    base_cols = [c for c in ["WT", "RES", "COOP"] if c in genotype_df.columns]
    mutant_cols = [c for c in genotype_df.columns if c.startswith("MUT_")]

    if not mutant_cols:
        return genotype_df[["time_step"] + base_cols]

    ranked = genotype_df[mutant_cols].mean().sort_values(ascending=False)
    top_mutants = ranked.head(max(1, keep_mutants)).index.tolist()
    other_mutants = [c for c in mutant_cols if c not in top_mutants]

    out = genotype_df[["time_step"] + base_cols + top_mutants].copy()
    if other_mutants:
        out["MUT_OTHER"] = genotype_df[other_mutants].sum(axis=1)
    return out


def load_config(config_path: Path) -> Dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _soa_cfg_from_dict(d: Dict) -> SoASimulatorConfig:
    return SoASimulatorConfig(
        grid_width=int(d.get("grid_width", 100)),
        grid_height=int(d.get("grid_height", 100)),
        carrying_capacity=int(d.get("carrying_capacity", 20000)),
        time_steps=int(d.get("time_steps", 1200)),
        random_seed=int(d.get("random_seed", 7)),
        step_minutes=float(d.get("step_minutes", 3.0)),
        reference_generation_minutes=float(d.get("reference_generation_minutes", 25.0)),
        min_division_minutes=float(d.get("min_division_minutes", 22.0)),
        initial_population=int(d.get("initial_population", 1000)),
        initial_genotype_mix=d.get("initial_genotype_mix", {"WT": 0.62, "RES": 0.23, "COOP": 0.15}),
        monod_half_sat=float(d.get("monod_half_sat", 0.28)),
        base_uptake=float(d.get("base_uptake", 0.065)),
        mutation_rate=float(d.get("mutation_rate", 0.015)),
        mutation_std=float(d.get("mutation_std", 0.05)),
        max_effective_mutation_rate=float(d.get("max_effective_mutation_rate", 0.10)),
        base_death_rate=float(d.get("base_death_rate", 0.006)),
        hgt_base_rate=float(d.get("hgt_base_rate", 0.08)),
        hgt_blend=float(d.get("hgt_blend", 0.35)),
        quorum_weight_density=float(d.get("quorum_weight_density", 0.70)),
        quorum_weight_public_good=float(d.get("quorum_weight_public_good", 0.30)),
        dormancy_health_threshold=float(d.get("dormancy_health_threshold", 0.45)),
        starvation_threshold=float(d.get("starvation_threshold", 0.06)),
        min_division_resource=float(d.get("min_division_resource", 0.10)),
        cooperation_field_bonus=float(d.get("cooperation_field_bonus", 0.20)),
        antibiotic_stress_coeff=float(d.get("antibiotic_stress_coeff", 0.30)),
        toxin_stress_coeff=float(d.get("toxin_stress_coeff", 0.16)),
        crowding_penalty_coeff=float(d.get("crowding_penalty_coeff", 0.14)),
        snapshot_interval=int(d.get("snapshot_interval", 30)),
    )


def _env_cfg_from_dict(d: Dict) -> EnvironmentConfig:
    return EnvironmentConfig(
        grid_width=int(d.get("grid_width", 100)),
        grid_height=int(d.get("grid_height", 100)),
        environment_type=str(d.get("environment_type", "resource-rich")),
        resource_regen_rich=float(d.get("resource_regen_rich", 0.045)),
        resource_regen_depleted=float(d.get("resource_regen_depleted", 0.022)),
        resource_noise=float(d.get("resource_noise", 0.006)),
        resource_diffusion=float(d.get("resource_diffusion", 0.10)),
        resource_cap=float(d.get("resource_cap", 2.8)),
        resource_feedback_strength=float(d.get("resource_feedback_strength", 0.58)),
        resource_regen_floor_fraction=float(d.get("resource_regen_floor_fraction", 0.32)),
        antibiotic_mode=str(d.get("antibiotic_mode", "gradual")),
        antibiotic_start_step=int(d.get("antibiotic_start_step", 200)),
        antibiotic_ramp_steps=int(d.get("antibiotic_ramp_steps", 250)),
        antibiotic_peak=float(d.get("antibiotic_peak", 0.72)),
        antibiotic_spike_step=int(d.get("antibiotic_spike_step", 300)),
        antibiotic_spike_height=float(d.get("antibiotic_spike_height", 0.90)),
        antibiotic_spike_decay=float(d.get("antibiotic_spike_decay", 0.03)),
        public_good_decay=float(d.get("public_good_decay", 0.08)),
        public_good_diffusion=float(d.get("public_good_diffusion", 0.22)),
        toxin_decay=float(d.get("toxin_decay", 0.18)),
        toxin_diffusion=float(d.get("toxin_diffusion", 0.16)),
    )


def run_optimized_pipeline(config_path: str = "config.yaml") -> None:
    root = Path(__file__).resolve().parent
    cfg_all = load_config(root / config_path)

    out_cfg = cfg_all.get("output", {})
    charts_dir = root / str(out_cfg.get("charts_dir", "charts"))
    keep_mutants = int(out_cfg.get("keep_mutant_columns", 50))

    optimized_cfg = cfg_all.get("tier3_optimized", cfg_all.get("tier3", {}))

    soa_cfg = _soa_cfg_from_dict(optimized_cfg)
    env_cfg = _env_cfg_from_dict(optimized_cfg)

    sim = OptimizedTier3EColiSoASimulator(soa_cfg, env_cfg)
    metrics_df, genotype_df_raw, snapshots = sim.run(time_steps=soa_cfg.time_steps)
    genotype_df = compress_genotype_density(genotype_df_raw, keep_mutants=keep_mutants)

    metrics_df.to_csv(root / "optimized_simulation_metrics.csv", index=False)
    genotype_df.to_csv(root / "optimized_genotype_density_timeseries.csv", index=False)
    genotype_df_raw.to_csv(root / "optimized_genotype_density_timeseries_raw.csv", index=False)

    if snapshots:
        last = snapshots[-1]
        save_all_charts(metrics_df, genotype_df, last, charts_dir)

    summary = {
        "initial_population": int(metrics_df["total_population"].iloc[0]),
        "max_population": int(metrics_df["total_population"].max()),
        "final_population": int(metrics_df["total_population"].iloc[-1]),
        "tracked_genotype_X": str(metrics_df["tracked_genotype_X"].iloc[-1]),
        "max_mutation_frequency": float(metrics_df["mutation_frequency"].max()),
        "step_minutes": soa_cfg.step_minutes,
        "min_division_minutes": soa_cfg.min_division_minutes,
    }
    pd.DataFrame([summary]).to_csv(root / "optimized_run_summary.csv", index=False)

    print("Saved optimized outputs:")
    print("- optimized_simulation_metrics.csv")
    print("- optimized_genotype_density_timeseries.csv")
    print("- optimized_genotype_density_timeseries_raw.csv")
    print("- optimized_run_summary.csv")


if __name__ == "__main__":
    run_optimized_pipeline()
