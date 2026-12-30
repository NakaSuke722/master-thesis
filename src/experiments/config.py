from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("configs/main/rcaeval_re1_zenodo_v2.yaml")


def load_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(f"Invalid config: {path}")

    return config


def resolve_granularity(
    config: dict,
    override: str | None = None,
) -> str:
    granularity = (
        override
        or config.get("evaluation", {}).get("granularity", "service")
    ).lower()

    if granularity not in {"service", "metric"}:
        raise ValueError(
            f"granularity must be 'service' or 'metric', got {granularity}"
        )

    return granularity


def matches_model_parameters(config: dict, saved: dict) -> bool:
    """Guard AMBER reruns while keeping older, unversioned ablation summaries usable."""
    model = config["model"]
    if model["target"] != "amber":
        return True
    params = model.get("params", {})
    if "model_parameters" not in saved:
        return params.get("scoring") != "sequential_ar_bayes_factor"
    return saved["model_parameters"] == params
