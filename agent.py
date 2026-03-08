from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class EColiTraits:
    growth_rate: float
    resistance: float
    toxin_production: float
    cooperation: float
    quorum_threshold: float
    hgt_propensity: float
    uptake_efficiency: float


@dataclass
class EColiCell:
    cell_id: int
    genotype: str
    x: int
    y: int
    traits: EColiTraits
    health: float = 1.0
    age_steps: int = 0


def default_strain_traits() -> Dict[str, EColiTraits]:
    """Baseline E. coli trait profiles."""
    return {
        "WT": EColiTraits(
            growth_rate=0.92,
            resistance=0.22,
            toxin_production=0.20,
            cooperation=0.28,
            quorum_threshold=0.43,
            hgt_propensity=0.24,
            uptake_efficiency=0.95,
        ),
        "RES": EColiTraits(
            growth_rate=0.82,
            resistance=0.82,
            toxin_production=0.30,
            cooperation=0.18,
            quorum_threshold=0.34,
            hgt_propensity=0.32,
            uptake_efficiency=0.86,
        ),
        "COOP": EColiTraits(
            growth_rate=0.84,
            resistance=0.35,
            toxin_production=0.11,
            cooperation=0.78,
            quorum_threshold=0.40,
            hgt_propensity=0.36,
            uptake_efficiency=1.04,
        ),
    }


def clone_traits(tr: EColiTraits) -> EColiTraits:
    return EColiTraits(
        growth_rate=tr.growth_rate,
        resistance=tr.resistance,
        toxin_production=tr.toxin_production,
        cooperation=tr.cooperation,
        quorum_threshold=tr.quorum_threshold,
        hgt_propensity=tr.hgt_propensity,
        uptake_efficiency=tr.uptake_efficiency,
    )


def mutate_traits(tr: EColiTraits, rng: np.random.Generator, std: float) -> EColiTraits:
    return EColiTraits(
        growth_rate=float(np.clip(tr.growth_rate + rng.normal(0.0, std), 0.20, 1.40)),
        resistance=float(np.clip(tr.resistance + rng.normal(0.0, std), 0.01, 0.99)),
        toxin_production=float(np.clip(tr.toxin_production + rng.normal(0.0, std), 0.00, 0.99)),
        cooperation=float(np.clip(tr.cooperation + rng.normal(0.0, std), 0.00, 0.99)),
        quorum_threshold=float(np.clip(tr.quorum_threshold + rng.normal(0.0, std * 0.5), 0.10, 0.95)),
        hgt_propensity=float(np.clip(tr.hgt_propensity + rng.normal(0.0, std), 0.01, 0.99)),
        uptake_efficiency=float(np.clip(tr.uptake_efficiency + rng.normal(0.0, std), 0.20, 1.60)),
    )


def apply_hgt(receiver: EColiCell, donor: EColiCell, blend: float = 0.42) -> None:
    """
    Plasmid-like HGT: resistance/cooperation/toxin traits are partially transferred.
    """
    receiver.traits.resistance = float(
        np.clip((1.0 - blend) * receiver.traits.resistance + blend * donor.traits.resistance, 0.01, 0.99)
    )
    receiver.traits.cooperation = float(
        np.clip((1.0 - blend) * receiver.traits.cooperation + blend * donor.traits.cooperation, 0.00, 0.99)
    )
    receiver.traits.toxin_production = float(
        np.clip(
            (1.0 - blend) * receiver.traits.toxin_production + blend * donor.traits.toxin_production,
            0.00,
            0.99,
        )
    )
