from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _classify_growth_phase(pop_series: pd.Series) -> List[str]:
    """Smoothed labels: Lag, Log, Stationary, Death."""
    if len(pop_series) == 0:
        return []

    smooth = pop_series.rolling(window=7, center=True, min_periods=1).mean()
    growth = smooth.pct_change().fillna(0.0)
    n = len(smooth)
    max_pop = float(max(1.0, smooth.max()))

    phases: List[str] = []
    for i, (p, g) in enumerate(zip(smooth, growth)):
        if i < max(8, int(0.15 * n)) and p < 0.40 * max_pop:
            phase = "Lag"
        elif g > 0.015:
            phase = "Log"
        elif g < -0.020:
            phase = "Death"
        else:
            phase = "Stationary"
        phases.append(phase)
    return phases


def save_evolution_curves(metrics_df: pd.DataFrame, genotype_density_df: pd.DataFrame, charts_dir: Path) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 5))
    plt.plot(metrics_df["time_step"], metrics_df["total_population"], color="#2d6a4f", linewidth=2)
    plt.title("Total E. coli Population vs Time")
    plt.xlabel("Time Step")
    plt.ylabel("Living Cells")
    plt.tight_layout()
    plt.savefig(charts_dir / "population_over_time.png", dpi=200)
    plt.close()

    geno_cols = [c for c in genotype_density_df.columns if c not in ("time_step",)]
    if geno_cols:
        means = genotype_density_df[geno_cols].mean().sort_values(ascending=False)
        top_cols = means.head(10).index.tolist()

        plt.figure(figsize=(12, 5))
        for col in top_cols:
            plt.plot(genotype_density_df["time_step"], genotype_density_df[col], label=col)
        plt.title("Evolution Curves by Genotype Density")
        plt.xlabel("Time Step")
        plt.ylabel("Relative Density")
        plt.legend(ncol=2, fontsize=8)
        plt.tight_layout()
        plt.savefig(charts_dir / "genotype_density_curves.png", dpi=200)
        plt.close()


def save_resource_dynamics(metrics_df: pd.DataFrame, charts_dir: Path) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    phases = _classify_growth_phase(metrics_df["total_population"])
    metrics_df = metrics_df.copy()
    metrics_df["phase"] = phases

    phase_color = {
        "Lag": "#f4a261",
        "Log": "#2a9d8f",
        "Stationary": "#577590",
        "Death": "#e76f51",
    }

    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax2 = ax1.twinx()

    line_r = ax1.plot(
        metrics_df["time_step"], metrics_df["resource_concentration"], color="#264653", linewidth=2.0, label="Resource"
    )
    line_p = ax2.plot(
        metrics_df["time_step"], metrics_df["total_population"], color="#1d3557", linewidth=2.0, label="Population"
    )

    ax1.set_xlabel("Time Step")
    ax1.set_ylabel("Resource Concentration")
    ax2.set_ylabel("Population")
    plt.title("Resource Dynamics vs Bacterial Growth Phases")

    start = 0
    current_phase = phases[0] if phases else "Lag"
    for i in range(1, len(phases) + 1):
        if i == len(phases) or phases[i] != current_phase:
            x0 = metrics_df["time_step"].iloc[start]
            x1 = metrics_df["time_step"].iloc[i - 1]
            ax1.axvspan(x0, x1, color=phase_color[current_phase], alpha=0.08)
            start = i
            if i < len(phases):
                current_phase = phases[i]

    handles = line_r + line_p
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper right")
    ax1.grid(alpha=0.2)
    fig.tight_layout()
    plt.savefig(charts_dir / "resource_growth_phases.png", dpi=200)
    plt.close()


def save_spatial_maps(
    genotype_snapshot: np.ndarray,
    public_goods_snapshot: np.ndarray,
    toxins_snapshot: np.ndarray,
    step: int,
    charts_dir: Path,
) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)

    vmax = int(max(1, np.max(genotype_snapshot)))
    plot_map = genotype_snapshot.astype(float)
    plot_map[plot_map == 0] = np.nan

    cmap = plt.cm.get_cmap("tab20").copy()
    cmap.set_bad(color="white")

    plt.figure(figsize=(6.5, 6))
    plt.imshow(plot_map, cmap=cmap, interpolation="nearest", vmin=1, vmax=vmax)
    plt.title(f"Spatial Genotype Map (Step {step})")
    plt.colorbar(label="Genotype Index")
    plt.tight_layout()
    plt.savefig(charts_dir / "spatial_genotype_map.png", dpi=220)
    plt.close()

    pg_vis = np.log1p(public_goods_snapshot)
    tx_vis = np.log1p(toxins_snapshot)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    im0 = axs[0].imshow(pg_vis, cmap="YlGn", interpolation="nearest")
    axs[0].set_title("Biofilm/Public Goods Map (log1p)")
    fig.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)

    im1 = axs[1].imshow(tx_vis, cmap="Reds", interpolation="nearest")
    axs[1].set_title("Competition/Toxin Map (log1p)")
    fig.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    plt.savefig(charts_dir / "spatial_coop_vs_competition.png", dpi=220)
    plt.close()


def save_all_charts(
    metrics_df: pd.DataFrame,
    genotype_density_df: pd.DataFrame,
    final_snapshot: Tuple[int, np.ndarray, np.ndarray, np.ndarray],
    charts_dir: Path,
) -> None:
    save_evolution_curves(metrics_df, genotype_density_df, charts_dir)
    save_resource_dynamics(metrics_df, charts_dir)
    if final_snapshot:
        step, genotype_map, public_goods, toxins = final_snapshot
        save_spatial_maps(genotype_map, public_goods, toxins, step, charts_dir)
