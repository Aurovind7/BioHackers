from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml

from agent import EColiCell, clone_traits, default_strain_traits, mutate_traits, apply_hgt
from environment import EnvironmentConfig, BacterialEnvironment
from visualize import save_all_charts


def run_tier1_basic(config: Dict) -> pd.DataFrame:
    rng = np.random.default_rng(int(config.get("random_seed", 42)))
    population = int(config.get("initial_population", 200))
    birth_rate = float(config.get("birth_rate", 0.22))
    death_rate = float(config.get("death_rate", 0.14))
    generations = int(config.get("generations", 120))

    rows: List[Dict] = []
    for gen in range(generations + 1):
        rows.append(
            {
                "generation": gen,
                "population_size": population,
                "birth_rate": birth_rate,
                "death_rate": death_rate,
            }
        )
        births = int(rng.poisson(birth_rate * population))
        deaths = int(rng.poisson(death_rate * population))
        population = max(0, population + births - deaths)

    return pd.DataFrame(rows)


def run_tier2_intermediate(config: Dict) -> pd.DataFrame:
    rng = np.random.default_rng(int(config.get("random_seed", 42)))

    population = int(config.get("initial_population", 220))
    base_birth = float(config.get("base_birth_rate", 0.24))
    base_death = float(config.get("base_death_rate", 0.10))
    generations = int(config.get("generations", 160))
    carrying_capacity = int(config.get("carrying_capacity", 2500))

    resources = float(config.get("initial_resource", 1200.0))
    resource_regen = float(config.get("resource_regeneration", 55.0))
    resource_use_per_cell = float(config.get("resource_use_per_cell", 0.46))
    health = float(config.get("initial_health", 0.86))

    rows: List[Dict] = []
    for gen in range(generations + 1):
        resource_per_cell = resources / max(1, population)
        resource_signal = min(1.2, resource_per_cell / 2.5)
        shortage = max(0.0, 0.25 - resource_signal)

        health = np.clip(health + 0.08 * resource_signal - 0.10 * shortage, 0.05, 1.4)
        crowding = max(0.0, 1.0 - population / max(1.0, carrying_capacity))

        eff_birth = np.clip(base_birth * health * resource_signal * crowding, 0.0, 0.95)
        eff_death = np.clip(base_death + 0.20 * (1.0 - health) + 0.40 * shortage, 0.0, 0.98)

        births = int(rng.binomial(population, eff_birth)) if population > 0 else 0
        deaths = int(rng.binomial(population, eff_death)) if population > 0 else 0
        population = max(0, population + births - deaths)

        resources = max(0.0, resources + resource_regen - (population * resource_use_per_cell))

        rows.append(
            {
                "generation": gen,
                "population_size": population,
                "resources": resources,
                "resource_per_cell": resource_per_cell,
                "health": float(health),
                "effective_birth_rate": float(eff_birth),
                "effective_death_rate": float(eff_death),
            }
        )

    return pd.DataFrame(rows)


class Tier3AdvancedEColiSimulator:
    """
    Tier 3 advanced E. coli ABM with:
    - Mutation and genotype tracking
    - Quorum sensing and biofilm/public-good cooperation
    - Bacteriocin/toxin competition
    - HGT under stress
    - Resource constraints and antibiotic pressure
    - Chemotactic motility to avoid local depletion traps
    """

    def __init__(self, cfg: Dict) -> None:
        self.cfg = cfg
        seed = int(cfg.get("random_seed", 7))
        self.np_rng = np.random.default_rng(seed)
        self.py_rng = random.Random(seed)

        env_cfg = EnvironmentConfig(
            grid_width=int(cfg.get("grid_width", 45)),
            grid_height=int(cfg.get("grid_height", 45)),
            environment_type=str(cfg.get("environment_type", "resource-rich")),
            resource_regen_rich=float(cfg.get("resource_regen_rich", 0.045)),
            resource_regen_depleted=float(cfg.get("resource_regen_depleted", 0.022)),
            resource_noise=float(cfg.get("resource_noise", 0.006)),
            resource_diffusion=float(cfg.get("resource_diffusion", 0.10)),
            resource_cap=float(cfg.get("resource_cap", 2.8)),
            resource_feedback_strength=float(cfg.get("resource_feedback_strength", 0.58)),
            resource_regen_floor_fraction=float(cfg.get("resource_regen_floor_fraction", 0.32)),
            antibiotic_mode=str(cfg.get("antibiotic_mode", "gradual")),
            antibiotic_start_step=int(cfg.get("antibiotic_start_step", 150)),
            antibiotic_ramp_steps=int(cfg.get("antibiotic_ramp_steps", 170)),
            antibiotic_peak=float(cfg.get("antibiotic_peak", 0.70)),
            antibiotic_spike_step=int(cfg.get("antibiotic_spike_step", 220)),
            antibiotic_spike_height=float(cfg.get("antibiotic_spike_height", 0.90)),
            antibiotic_spike_decay=float(cfg.get("antibiotic_spike_decay", 0.03)),
            public_good_decay=float(cfg.get("public_good_decay", 0.08)),
            public_good_diffusion=float(cfg.get("public_good_diffusion", 0.22)),
            toxin_decay=float(cfg.get("toxin_decay", 0.18)),
            toxin_diffusion=float(cfg.get("toxin_diffusion", 0.16)),
        )
        self.env = BacterialEnvironment(env_cfg, self.np_rng)

        self.width = env_cfg.grid_width
        self.height = env_cfg.grid_height
        self.time_steps = int(cfg.get("time_steps", 450))
        self.generation_time_steps = int(cfg.get("generation_time_steps", 18))
        self.carrying_capacity = min(int(cfg.get("carrying_capacity", 1800)), self.width * self.height)

        self.initial_population = int(cfg.get("initial_population", 280))
        self.initial_genotype_mix = cfg.get("initial_genotype_mix", {"WT": 0.62, "RES": 0.22, "COOP": 0.16})

        self.monod_half_sat = float(cfg.get("monod_half_sat", 0.28))
        self.base_uptake = float(cfg.get("base_uptake", 0.075))
        self.mutation_rate = float(cfg.get("mutation_rate", 0.02))
        self.mutation_std = float(cfg.get("mutation_std", 0.055))
        self.base_death_rate = float(cfg.get("base_death_rate", 0.008))
        self.hgt_base_rate = float(cfg.get("hgt_base_rate", 0.08))

        self.quorum_weight_density = float(cfg.get("quorum_weight_density", 0.70))
        self.quorum_weight_public_good = float(cfg.get("quorum_weight_public_good", 0.30))

        self.motility_prob = float(cfg.get("motility_prob", 0.18))
        self.motility_gain_threshold = float(cfg.get("motility_gain_threshold", 0.04))
        self.dormancy_health_threshold = float(cfg.get("dormancy_health_threshold", 0.45))
        self.starvation_threshold = float(cfg.get("starvation_threshold", 0.06))
        self.min_division_resource = float(cfg.get("min_division_resource", 0.10))

        self.snapshot_interval = int(cfg.get("snapshot_interval", 25))

        self.cells: Dict[Tuple[int, int], EColiCell] = {}
        self.next_cell_id = 1
        self.strain_traits = default_strain_traits()

        self.metrics_rows: List[Dict] = []
        self.genotype_rows: List[Dict] = []
        self.snapshots: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []

        self.known_genotypes = set(self.strain_traits.keys())
        self.tracked_mutant_name: str | None = None

        self._seed_population()

    def _seed_population(self) -> None:
        all_sites = [(y, x) for y in range(self.height) for x in range(self.width)]
        self.py_rng.shuffle(all_sites)
        seed_n = min(self.initial_population, self.carrying_capacity, len(all_sites))

        labels = list(self.initial_genotype_mix.keys())
        probs = np.array(list(self.initial_genotype_mix.values()), dtype=np.float64)
        probs = probs / probs.sum()

        for y, x in all_sites[:seed_n]:
            genotype = str(self.np_rng.choice(labels, p=probs))
            tr = clone_traits(self.strain_traits[genotype])
            self.cells[(y, x)] = EColiCell(
                cell_id=self.next_cell_id,
                genotype=genotype,
                x=x,
                y=y,
                traits=tr,
                health=float(np.clip(self.np_rng.normal(1.0, 0.05), 0.75, 1.25)),
            )
            self.next_cell_id += 1

    def _neighbors(self, y: int, x: int) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < self.height and 0 <= nx < self.width:
                    out.append((ny, nx))
        return out

    def _fitness(self, cell: EColiCell) -> float:
        y, x = cell.y, cell.x
        local_r = float(self.env.resource[y, x])
        monod = local_r / (self.monod_half_sat + local_r)

        neighbors = self._neighbors(y, x)
        occupancy = sum((ny, nx) in self.cells for ny, nx in neighbors)
        density = occupancy / max(1.0, len(neighbors))

        pg = float(self.env.public_goods[y, x])
        toxin = float(self.env.toxins[y, x])
        antibiotic_stress = self.env.antibiotic_level * (1.0 - cell.traits.resistance)

        health_factor = np.clip(cell.health, 0.2, 1.4)
        growth_component = cell.traits.growth_rate * monod * (0.75 + 0.45 * health_factor)
        cooperation_bonus = 0.18 * pg
        crowding_penalty = 0.15 * density
        stress_penalty = 0.28 * antibiotic_stress + 0.14 * toxin
        trait_cost = 0.04 * cell.traits.toxin_production + 0.03 * cell.traits.cooperation

        raw = growth_component + cooperation_bonus - crowding_penalty - stress_penalty - trait_cost
        return float(np.clip(raw, 0.0, 2.2))

    def _attempt_hgt(self, cell: EColiCell, local_density: float) -> None:
        p_hgt = self.hgt_base_rate * cell.traits.hgt_propensity * (1.0 + 0.8 * self.env.antibiotic_level + 0.2 * local_density)
        if self.np_rng.random() > p_hgt:
            return

        neigh = [pos for pos in self._neighbors(cell.y, cell.x) if pos in self.cells]
        if not neigh:
            return

        donor = self.cells[self.py_rng.choice(neigh)]
        if donor.genotype == cell.genotype:
            return

        apply_hgt(cell, donor)

    def _build_genotype_map(self) -> np.ndarray:
        mapping: Dict[str, int] = {}
        out = np.zeros((self.height, self.width), dtype=np.int16)
        nxt = 1
        for (y, x), cell in self.cells.items():
            if cell.genotype not in mapping:
                mapping[cell.genotype] = nxt
                nxt += 1
            out[y, x] = mapping[cell.genotype]
        return out

    @staticmethod
    def _mutant_label(traits) -> str:
        # Bin continuous trait values to keep genotype space interpretable.
        g_bin = int(np.clip(np.floor(traits.growth_rate * 12), 0, 30))
        r_bin = int(np.clip(np.floor(traits.resistance * 12), 0, 12))
        c_bin = int(np.clip(np.floor(traits.cooperation * 12), 0, 12))
        t_bin = int(np.clip(np.floor(traits.toxin_production * 12), 0, 12))
        u_bin = int(np.clip(np.floor(traits.uptake_efficiency * 8), 0, 20))
        return f"MUT_G{g_bin:02d}_R{r_bin:02d}_C{c_bin:02d}_T{t_bin:02d}_U{u_bin:02d}"

    def _record_metrics(self, step: int, novel_mutation_count: int, prev_population: int) -> None:
        pop = len(self.cells)
        geno_counts = Counter(c.genotype for c in self.cells.values())

        # Fixed strain tracking for genotype_X_density: first novel mutant lineage only.
        if self.tracked_mutant_name is None:
            for key in geno_counts.keys():
                if key.startswith("MUT_"):
                    self.tracked_mutant_name = key
                    break

        mutant_density = 0.0
        if self.tracked_mutant_name and pop > 0:
            mutant_density = geno_counts.get(self.tracked_mutant_name, 0) / pop

        total_mutant_density = 0.0
        if pop > 0:
            total_mutant_density = sum(v for k, v in geno_counts.items() if k.startswith("MUT_")) / pop

        # Spec-compliant: rate of novel trait appearance.
        mutation_frequency = novel_mutation_count / max(1, prev_population)

        cooperation_index = float(self.env.public_goods.sum() / max(1, pop))
        competition_index = float(self.env.toxins.sum() / max(1, pop))

        mean_fitness = float(np.mean([self._fitness(c) for c in self.cells.values()])) if pop > 0 else 0.0
        mean_health = float(np.mean([c.health for c in self.cells.values()])) if pop > 0 else 0.0

        self.metrics_rows.append(
            {
                "time_step": step,
                "total_population": pop,
                "resource_concentration": float(self.env.resource.mean()),
                "genotype_X_density": mutant_density,
                "mutation_frequency": mutation_frequency,
                "cooperation_index": cooperation_index,
                "competition_index": competition_index,
                "antibiotic_level": float(self.env.antibiotic_level),
                "mean_fitness": mean_fitness,
                "mean_health": mean_health,
                "total_mutant_density": total_mutant_density,
                "tracked_genotype_X": self.tracked_mutant_name or "",
                "generation": step / self.generation_time_steps,
            }
        )

        row = {"time_step": step}
        if pop > 0:
            for g, count in geno_counts.items():
                row[g] = count / pop
        self.genotype_rows.append(row)

    def _try_move(self, cell: EColiCell) -> Tuple[int, int, float]:
        y, x = cell.y, cell.x
        local_r = float(self.env.resource[y, x])

        if self.np_rng.random() > self.motility_prob:
            return y, x, local_r

        neigh = self._neighbors(y, x)
        empty_neigh = [pos for pos in neigh if pos not in self.cells]
        if not empty_neigh:
            return y, x, local_r

        best_pos = max(empty_neigh, key=lambda pos: float(self.env.resource[pos]))
        best_r = float(self.env.resource[best_pos])
        if best_r <= local_r + self.motility_gain_threshold:
            return y, x, local_r

        del self.cells[(y, x)]
        ny, nx = best_pos
        cell.y, cell.x = ny, nx
        self.cells[(ny, nx)] = cell
        return ny, nx, best_r

    def run(self) -> Tuple[pd.DataFrame, pd.DataFrame, Tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
        final_snapshot: Tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None

        for step in range(self.time_steps + 1):
            prev_population = len(self.cells)
            novel_mutation_count = 0

            self.env.update_antibiotic(step)
            self.env.regenerate_resources(population=prev_population, carrying_capacity=self.carrying_capacity)

            occupied = list(self.cells.keys())
            self.py_rng.shuffle(occupied)

            for y, x in occupied:
                if (y, x) not in self.cells:
                    continue

                cell = self.cells[(y, x)]
                cell.age_steps += 1

                y, x, local_r = self._try_move(cell)
                neighbors = self._neighbors(y, x)
                occupied_neighbors = [pos for pos in neighbors if pos in self.cells]
                density = len(occupied_neighbors) / max(1, len(neighbors))

                quorum_signal = (
                    self.quorum_weight_density * density
                    + self.quorum_weight_public_good * float(self.env.public_goods[y, x])
                )
                quorum_on = quorum_signal >= cell.traits.quorum_threshold

                if quorum_on and cell.traits.cooperation > 0.05:
                    secreted = 0.065 * cell.traits.cooperation
                    self.env.add_public_good(y, x, secreted)
                    cell.health = float(np.clip(cell.health - 0.02 * secreted, 0.01, 1.5))

                if quorum_on and cell.traits.toxin_production > 0.01:
                    tox_out = 0.040 * cell.traits.toxin_production
                    self.env.add_toxin(y, x, tox_out)
                    cell.health = float(np.clip(cell.health - 0.025 * tox_out, 0.01, 1.5))

                local_r = float(self.env.resource[y, x])
                monod = local_r / (self.monod_half_sat + local_r)
                antibiotic_stress = self.env.antibiotic_level * (1.0 - cell.traits.resistance)
                toxin_stress = float(self.env.toxins[y, x])
                starvation = max(0.0, self.starvation_threshold - local_r)

                dormant = cell.health < self.dormancy_health_threshold and local_r < self.min_division_resource
                metabolic_factor = 0.55 if dormant else 1.0

                cell.health += metabolic_factor * (0.055 * monod + 0.018 * float(self.env.public_goods[y, x]))
                cell.health -= metabolic_factor * (
                    0.045 * antibiotic_stress + 0.030 * toxin_stress + 0.060 * starvation + 0.012
                )
                cell.health = float(np.clip(cell.health, 0.01, 1.5))

                uptake = self.base_uptake * cell.traits.uptake_efficiency * (0.8 + 0.4 * monod)
                if dormant:
                    uptake *= 0.45
                self.env.consume_resource(y, x, uptake)

                fragility = max(0.0, 0.52 - cell.health)
                death_prob = (
                    self.base_death_rate
                    + 0.16 * fragility
                    + 0.10 * antibiotic_stress
                    + 0.08 * toxin_stress
                    + 0.10 * starvation
                )
                if dormant:
                    death_prob *= 0.75

                if self.np_rng.random() < float(np.clip(death_prob, 0.0, 0.65)):
                    del self.cells[(y, x)]
                    continue

                self._attempt_hgt(cell, density)

                fit = self._fitness(cell)
                capacity_factor = max(0.02, 1.0 - len(self.cells) / self.carrying_capacity)
                division_prob = 0.0
                if local_r >= self.min_division_resource:
                    division_prob = float(np.clip((0.03 + 0.30 * fit) * capacity_factor, 0.0, 0.72))

                if self.np_rng.random() < division_prob:
                    empty_neighbors = [pos for pos in neighbors if pos not in self.cells]
                    if empty_neighbors and len(self.cells) < self.carrying_capacity:
                        ny, nx = self.py_rng.choice(empty_neighbors)
                        child_traits = clone_traits(cell.traits)
                        child_genotype = cell.genotype

                        effective_mut_rate = float(
                            np.clip(
                                self.mutation_rate * (1.0 + 0.5 * self.env.antibiotic_level + 0.4 * starvation),
                                0.0,
                                0.15,
                            )
                        )
                        if self.np_rng.random() < effective_mut_rate:
                            child_traits = mutate_traits(child_traits, self.np_rng, self.mutation_std)
                            child_genotype = self._mutant_label(child_traits)
                            if child_genotype not in self.known_genotypes:
                                self.known_genotypes.add(child_genotype)
                                novel_mutation_count += 1
                                if self.tracked_mutant_name is None:
                                    self.tracked_mutant_name = child_genotype

                        self.cells[(ny, nx)] = EColiCell(
                            cell_id=self.next_cell_id,
                            genotype=child_genotype,
                            x=nx,
                            y=ny,
                            traits=child_traits,
                            health=float(np.clip(cell.health * self.np_rng.uniform(0.92, 1.06), 0.2, 1.4)),
                            age_steps=0,
                        )
                        self.next_cell_id += 1

            self.env.update_secreted_fields()
            self._record_metrics(step, novel_mutation_count, prev_population)

            if step % max(1, self.snapshot_interval) == 0 or step == self.time_steps:
                final_snapshot = (
                    step,
                    self._build_genotype_map(),
                    self.env.public_goods.copy(),
                    self.env.toxins.copy(),
                )
                self.snapshots.append(final_snapshot)

        metrics_df = pd.DataFrame(self.metrics_rows)
        genotype_df = pd.DataFrame(self.genotype_rows).fillna(0.0)
        if final_snapshot is None:
            final_snapshot = (
                self.time_steps,
                self._build_genotype_map(),
                self.env.public_goods.copy(),
                self.env.toxins.copy(),
            )

        return metrics_df, genotype_df, final_snapshot


def compress_genotype_density(genotype_df: pd.DataFrame, keep_mutants: int = 40) -> pd.DataFrame:
    if genotype_df.empty:
        return genotype_df

    base_cols = [c for c in ["WT", "RES", "COOP"] if c in genotype_df.columns]
    mutant_cols = [c for c in genotype_df.columns if c.startswith("MUT_")]

    if not mutant_cols:
        selected = ["time_step"] + base_cols
        return genotype_df[selected]

    ranked = genotype_df[mutant_cols].mean().sort_values(ascending=False)
    top_mutants = ranked.head(max(1, keep_mutants)).index.tolist()
    other_mutants = [c for c in mutant_cols if c not in top_mutants]

    out = genotype_df[["time_step"] + base_cols + top_mutants].copy()
    if other_mutants:
        out["MUT_OTHER"] = genotype_df[other_mutants].sum(axis=1)

    return out


def load_config(config_path: Path) -> Dict:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def main() -> None:
    root = Path(__file__).resolve().parent
    cfg = load_config(root / "config.yaml")

    tier1_cfg = cfg.get("tier1", {})
    tier2_cfg = cfg.get("tier2", {})
    tier3_cfg = cfg.get("tier3", {})

    output_cfg = cfg.get("output", {})
    results_dir = root / str(output_cfg.get("results_dir", "."))
    charts_dir = root / str(output_cfg.get("charts_dir", "charts"))

    keep_mutants = int(output_cfg.get("keep_mutant_columns", 40))

    results_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    tier1_df = run_tier1_basic(tier1_cfg)
    tier2_df = run_tier2_intermediate(tier2_cfg)
    tier1_df.to_csv(results_dir / "tier1_metrics.csv", index=False)
    tier2_df.to_csv(results_dir / "tier2_metrics.csv", index=False)

    tier3 = Tier3AdvancedEColiSimulator(tier3_cfg)
    metrics_df, genotype_df_raw, final_snapshot = tier3.run()
    genotype_df = compress_genotype_density(genotype_df_raw, keep_mutants=keep_mutants)

    metrics_df.to_csv(results_dir / "simulation_metrics.csv", index=False)
    genotype_df.to_csv(results_dir / "genotype_density_timeseries.csv", index=False)
    genotype_df_raw.to_csv(results_dir / "genotype_density_timeseries_raw.csv", index=False)

    save_all_charts(metrics_df, genotype_df, final_snapshot, charts_dir)

    print("Saved:")
    print(f"- {results_dir / 'simulation_metrics.csv'}")
    print(f"- {results_dir / 'genotype_density_timeseries.csv'}")
    print(f"- {results_dir / 'genotype_density_timeseries_raw.csv'}")
    print(f"- {charts_dir}")


if __name__ == "__main__":
    main()
