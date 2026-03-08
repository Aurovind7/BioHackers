# Units, Scaling, and Biological Calibration Notes

This file documents how to interpret the charts/CSV in a biologically consistent way.

## 1) Time Units
### Raw simulation axis
- `time_step` is a discrete simulation tick (integer, dimensionless).

### Biological calibration
- In the optimized model, we explicitly define `step_minutes` in `config.yaml`.
- Current calibrated default: `step_minutes = 3.0 min`.

So:
- 1 step = 3 minutes
- 10 steps = 30 minutes
- 450 steps = 1,350 minutes = 22.5 hours

This is why we removed the earlier blanket statement "1 step ~= 1.11 min" as a fixed truth. That value only applied to a specific old assumption and is not universally valid.

## 2) Generation Units
- In outputs, `generation` is model-derived biological time:
  - `generation = (time_step * step_minutes) / reference_generation_minutes`
- With `reference_generation_minutes = 25`, each generation is ~25 minutes.

## 3) Population / Living Cells Units
- `total_population` in CSV and "Living Cells" in charts are the same metric.
- Unit is **count of living bacterial agents** (`cells`).

## 4) Resource Concentration Units
- `resource_concentration` is a normalized nutrient field mean (simulation units / a.u.).
- It is not yet in mg/L or g/L unless experimentally calibrated.

## 5) Cooperation / Competition Index Units
- `cooperation_index`: per-cell normalized public-good field intensity (simulation units).
- `competition_index`: per-cell normalized toxin field intensity (simulation units).
- These are comparative model indices, not SI units.

## 6) Genotype Density Units
- Columns such as `WT`, `RES`, `COOP`, `MUT_*`, `MUT_OTHER` are fractions (0..1).
- They represent relative abundance at each step.

## 7) Genotype Index in Spatial Map
- "Genotype Index" is a categorical color identifier only.
- Not a physical or ranked quantity.
- `0` denotes empty site; positive integers denote genotype categories.

## 8) About "too fast growth in 10 steps"
Your concern is correct in principle: if 1 step were ~1 minute, very large growth in 10 steps would be biologically implausible.

To enforce realism, the optimized simulator now caps per-step division probability from time physics:
- `p_max = 1 - exp(-ln(2) * step_minutes / min_division_minutes)`

With defaults (`step_minutes=3`, `min_division_minutes=22`):
- max allowed per-step division probability ~= 0.09
- this bounds doubling speed near biological E. coli ranges (roughly 20-30 min under strong growth conditions).

## 9) About "200 to 1800 feels low"
That is controlled primarily by model capacity and grid size:
- On a 50x50 grid, total sites = 2,500 and carrying capacity is often set lower (e.g., 1,800).
- So 200->1,800 can be expected if K is configured near 1,800.

For larger colony counts:
- increase grid (e.g., 150x150 = 22,500 sites)
- increase `carrying_capacity` (e.g., 20,000)
- run longer horizons

The new `tier3_optimized` config already targets this larger scale.
