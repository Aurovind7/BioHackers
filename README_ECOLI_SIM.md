# E. coli Tier 1-3 Simulation

This repository now contains two simulation engines:

## 1) Baseline Engine
- `simulate.py`
- Dictionary-agent implementation (good for readability and prototyping)

## 2) High-Performance SoA Engine
- `optimized_simulate.py`
- Structure-of-Arrays (SoA) vectorized implementation for large populations

## Core Files
- `agent.py`: E. coli trait definitions and mutation helpers.
- `environment.py`: nutrient/toxin/public-good fields with explicit finite-difference diffusion (`np.roll`).
- `visualize.py`: chart rendering and spatial maps.
- `calibration_env.py`: Gymnasium RL environment for parameter calibration.
- `evaluate_calibration.py`: compares baseline vs RL-found action vs random policy.
- `apply_best_params.py`: writes RL best parameters into `config.yaml`.

## Run Baseline
```bash
pip install -r requirements.txt
python simulate.py
```

## Run Optimized SoA
```bash
python optimized_simulate.py
```

## RL Calibration (offline)
```python
from calibration_env import train_calibration_agent
model, report = train_calibration_agent(total_timesteps=50000, algorithm="PPO")
```

## Check whether RL improved anything
```bash
python evaluate_calibration.py
```
Outputs:
- `calibration_policy_comparison.csv`
- `calibration_policy_comparison.md`

## Apply best RL parameters to config and rerun optimized sim
```bash
python apply_best_params.py
python optimized_simulate.py
```

## Main Outputs
Baseline:
- `simulation_metrics.csv`
- `genotype_density_timeseries.csv`

Optimized:
- `optimized_simulation_metrics.csv`
- `optimized_genotype_density_timeseries.csv`
- `optimized_genotype_density_timeseries_raw.csv`
- `optimized_run_summary.csv`

Calibration:
- `best_calibrated_parameters.yaml`
- `bacterial_calibrator_model.zip`
- `calibration_policy_comparison.csv`
- `calibration_policy_comparison.md`

## Required rubric columns in `simulation_metrics.csv`
- `time_step`
- `total_population`
- `resource_concentration`
- `genotype_X_density`
- `mutation_frequency`
- `cooperation_index`
- `competition_index`

See `UNITS_AND_METRICS.md` for strict unit interpretations and biological calibration assumptions.
