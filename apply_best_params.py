from __future__ import annotations

from pathlib import Path

import yaml


def apply_best_params(
    config_path: str = "config.yaml",
    best_path: str = "best_calibrated_parameters.yaml",
    section: str = "tier3_optimized",
    output_path: str | None = None,
) -> Path:
    cfg_p = Path(config_path)
    best_p = Path(best_path)
    if not cfg_p.exists():
        raise FileNotFoundError(f"Config not found: {cfg_p}")
    if not best_p.exists():
        raise FileNotFoundError(f"Best parameter file not found: {best_p}")

    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
    best = yaml.safe_load(best_p.read_text(encoding="utf-8")) or {}

    found = best.get("best_found_parameters", {})
    if not isinstance(found, dict) or not found:
        raise ValueError("best_found_parameters missing or empty in best_calibrated_parameters.yaml")

    if section not in cfg:
        cfg[section] = {}

    for key in ("resource_diffusion", "resource_regen_rich", "toxin_decay", "public_good_diffusion"):
        if key in found:
            cfg[section][key] = float(found[key])

    out = Path(output_path) if output_path else cfg_p
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    out = apply_best_params()
    print(f"Updated config written to: {out}")
