# Midterm Submission Draft

## 1) Idea of Our Solution
We are building a **hybrid bacterial colony simulator for E. coli** that combines:
- **ABM (Agent-Based Model):** each bacterium is an agent with traits (growth, resistance, cooperation, toxin behavior, HGT propensity).
- **ODE-style resource/field dynamics:** nutrient and molecule fields (public goods, toxins, antibiotic stress) evolve continuously over discrete time.
- **Grid-based spatial visualization:** colony structure, genotype spread, cooperation zones, and competition boundaries are visible on a 2D lattice.

Core scientific objective:
- Track adaptation and survival under resource limits and antibiotic pressure.
- Quantify both friendly and adversarial colony behaviors.

## 2) Tech Stack
Current stack:
- **Language:** Python 3.x
- **Numerics/Data:** NumPy, Pandas
- **Visualization:** Matplotlib
- **Config/Reproducibility:** YAML (`config.yaml`), pinned dependencies (`requirements.txt`)
- **Architecture:** modular files (`agent.py`, `environment.py`, `simulate.py`, `visualize.py`)

Planned/next stack extensions:
- **ODE solver layer:** SciPy (`scipy.integrate`) for tighter ABM-ODE coupling
- **Live dashboards:** Plotly + Dash (or Streamlit)
- **RL module:** Gymnasium + Stable-Baselines3 + PyTorch

## 3) How Much We Have Completed
Estimated completion for the simulation core: **~70%**.

Completed now:
- Tier 1/2/3 simulation pipeline working end-to-end.
- E. coli-specific traits and interactions.
- Mutation, genotype tracking, HGT, quorum-like cooperation, toxin competition.
- Antibiotic schedules (gradual/spike), resource constraints.
- Required CSV outputs and chart generation automated.
- Spatial maps and genotype evolution curves generated successfully.

## 4) How Much Is Left
Estimated remaining: **~30%**.

Still to complete:
- Stronger ABM + formal ODE coupling (explicit differential equations for nutrient/antibiotic fields in report form).
- Live/interactive monitoring dashboard during simulation run.
- More rigorous biological calibration against literature ranges.
- Sensitivity analysis and ablation experiments.
- Packaging for reproducible benchmark runs and report-grade tables.

## 5) What Else We Are Planning to Add
### A) RL Control Layer (planned)
We plan to add an RL policy that adjusts environmental controls to keep the colony in biologically meaningful regimes:
- Reward stable, plausible growth trajectories.
- Penalize unrealistic collapse/explosion outside thresholds.
- Track and optimize cooperation-conflict balance.

Candidate RL actions:
- Nutrient inflow adjustment
- Antibiotic pulsing strategy
- Environmental perturbation scheduling

Candidate RL rewards:
- Positive reward for staying within target population/resource bands.
- Penalty for extinction, overgrowth, or biologically implausible oscillations.
- Multi-objective reward for balancing cooperation and competition indices.

### B) Better Explainability
- Add genotype-index legend export for spatial maps.
- Add event logs (major mutation emergence, HGT bursts, antibiotic turning points).
- Auto-generate summary statistics per run for faster evaluation.

## 6) Short Midterm Status Line (for slides)
We have a functioning hybrid E. coli ABM simulation with spatial and evolutionary dynamics, completed core metrics/visualization outputs, and are now integrating formal ODE coupling and RL-based adaptive control for behavior-aware colony regulation.
