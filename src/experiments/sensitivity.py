"""One-factor-at-a-time sensitivity of the sequential AR service ranking."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
import json
import math
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from data_loader import load_benchmark_processed_case
from experiments.config import load_config
from experiments.re1 import case_metadata, check_ranking
from models.amber import AMBER

GRID = Path("configs/sensitivity/sequential_ar_re1.yaml")
RUNS = Path("results/sensitivity/rcaeval_re1/sequential_ar_re1")


def variants(main: dict, grid: dict) -> dict[str, dict]:
    """Build the P sweep plus distinct departures from the main prior."""
    base = main["model"]["params"]
    if (main["model"]["target"] != "amber"
            or base["scoring"] != "sequential_ar_bayes_factor" or not base["ar_include_intercept"]
            or main["evaluation"]["service_aggregation"]["method"] != "mean_top3"):
        raise ValueError("Expected sequential AR with intercept and mean_top3")
    orders = grid["orders"]
    if (len(set(orders)) != len(orders) or base["ar_order"] not in orders
            or any(type(p) is not int or p < 1 for p in orders)):
        raise ValueError("Orders must be distinct positive integers including the main order")
    params = {f"p{p}": dict(base, ar_order=p) for p in orders}
    for key, values in grid["prior"].items():
        if (key not in {"intercept_precision", "lag_precision", "alpha", "beta"}
                or len(set(values)) != len(values) or base["ar_bayes_prior"][key] not in values
                or any(not math.isfinite(x) or x <= 0 for x in values)):
            raise ValueError(f"Invalid prior grid: {key}")
        for value in values:
            if value != base["ar_bayes_prior"][key]:
                changed = deepcopy(base)
                changed["ar_bayes_prior"][key] = value
                params[f"{key}={value:g}"] = changed
    return params


def evaluate_case(main: dict, params: dict, meta: dict) -> dict[str, list[str]]:
    """Share only the input frames. Fit a fresh AMBER for each condition."""
    normal, abnormal, info = load_benchmark_processed_case(
        main["benchmark"]["name"], meta["dataset"], meta["case_id"],
        main["model"]["preprocess_strategy"], main["paths"]["processed_data_dir"],
    )
    if (info != meta or not normal.columns.equals(abnormal.columns)
            or normal.shape != (info["normal_samples"], info["n_metrics"])
            or abnormal.shape != (info["abnormal_samples"], info["n_metrics"])):
        raise ValueError(f"Input data mismatch: {meta['case_id']}")
    predictions = {}
    for name, settings in params.items():
        model = AMBER.from_params(
            settings, aggregate="service", store_trace=False,
            service_aggregation=main["evaluation"]["service_aggregation"]["method"],
        )
        predictions[name] = model.predict(normal, abnormal)
    return predictions


def _validate(params: dict, cases: dict, rankings: dict) -> None:
    if not cases or rankings.keys() != cases.keys():
        raise ValueError("Incomplete sensitivity cohort")
    for case_id, results in rankings.items():
        if results.keys() != params.keys():
            raise ValueError(f"Incomplete sensitivity conditions: {case_id}")
        services = None
        for ranking in results.values():
            check_ranking(ranking, case_id)
            # Standardization and service membership are fixed across all variants.
            if not ranking or (services is not None and set(ranking) != services):
                raise ValueError(f"Missing or inconsistent service set: {case_id}")
            services = set(ranking)


def save_run(folder: Path, params: dict, cases: dict, rankings: dict) -> Path:
    """Publish a complete, immutable run. Never replace a previous experiment."""
    _validate(params, cases, rankings)
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ.json")
    data = dict(parameters=params, cases=cases, rankings=rankings, aggregation="mean_top3")
    with NamedTemporaryFile(dir=folder, mode="w", encoding="utf-8") as tmp:
        json.dump(data, tmp, ensure_ascii=False, allow_nan=False)
        tmp.flush()
        # A hard link exposes the complete file at once and fails on a collision.
        output.hardlink_to(tmp.name)
    return output


def load_run(path: Path, params: dict, cases: dict) -> dict:
    """Reject old grids, stale case metadata and truncated result sets."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["parameters"] != params or data["cases"] != cases
            or data["aggregation"] != "mean_top3"):
        raise ValueError(f"Stale sensitivity settings or cases: {path}")
    _validate(params, cases, data["rankings"])
    return data["rankings"]


def run(workers: int) -> Path:
    """Evaluate each RE1 case once per condition and return the saved run path."""
    main = load_config()
    params = variants(main, load_config(GRID))
    cases = case_metadata(main)
    evaluate = partial(evaluate_case, main, params)
    rankings = {}
    print(f"RE1: {len(cases)} cases, {len(params)} settings, {workers} workers", file=sys.stderr, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for case_id, result in zip(cases, pool.map(evaluate, cases.values()), strict=True):
            rankings[case_id] = result
            if len(rankings) % 25 == 0:
                print(f"Completed {len(rankings)}/{len(cases)}", file=sys.stderr, flush=True)
    return save_run(RUNS, params, cases, rankings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(run(args.workers))
