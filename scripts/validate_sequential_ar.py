"""Paired synthetic experiments for AMBER's sequential Bayesian AR(P)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from experiments.config import load_config
from models.amber import AMBER


def _simulate(
    noise: np.ndarray, history: np.ndarray, *, phi: list[float], sigma: float, mean: float,
) -> np.ndarray:
    """Continue a batch of independent AR paths from the same boundary."""
    order = len(phi)
    if not order or history.shape != (order, noise.shape[1]) or sigma <= 0:
        raise ValueError("Check generating AR order, history and innovation scale")
    if np.max(np.abs(np.roots([1.0, *(-np.asarray(phi))]))) >= 1:
        raise ValueError("Synthetic AR coefficients must be stationary")
    series = np.empty((order + len(noise), noise.shape[1]))
    series[:order] = history
    intercept = mean * (1.0 - sum(phi))
    for t, innovation in enumerate(noise, start=order):
        series[t] = intercept + phi @ series[t-order:t][::-1] + sigma * innovation
    return series[order:]


def run_validation(config: dict) -> dict:
    params = load_config(config["model_config"])["model"]["params"]
    model = AMBER.from_params(params, aggregate="metric")
    if model.scoring != "sequential_ar_bayes_factor":
        raise ValueError("Expected a sequential AR model config")
    rng = np.random.default_rng(config["seed"])
    n = config["repetitions"]
    burn = config["burn_in"]
    order = len(config["normal"]["phi"])
    if (
        n < 1 or burn < 0 or config["normal_points"] <= max(order, model.ar_order)
        or config["abnormal_points"] < 1
    ):
        raise ValueError("Invalid repetitions, burn-in or window lengths")

    # Reuse innovations across scenarios so only the specified mechanism changes.
    normal = _simulate(
        rng.normal(size=(burn + config["normal_points"], n)),
        np.zeros((order, n)), **config["normal"],
    )[burn:]
    noise = rng.normal(size=(config["abnormal_points"], n))
    columns = [f"rep_{i+1}" for i in range(n)]
    pre = pd.DataFrame(normal, columns=columns)
    summaries, trajectories = {}, []
    for name, changes in config["scenarios"].items():
        post = _simulate(noise, normal[-order:], **{**config["normal"], **changes})
        model.fit_predict(pre, pd.DataFrame(post, columns=columns))
        paths = np.array([row["rcs_path"] for row in model.diagnostics_["metrics"]])
        final = paths[:, -1]
        summaries[name] = {
            "median_rcs": float(np.median(final)),
            "positive_fraction": float(np.mean(final > 0)),
        }
        frame = pd.DataFrame(paths.T, columns=columns)
        frame.insert(0, "t", np.arange(1, len(post) + 1))
        frame.insert(0, "scenario", name)
        trajectories.append(frame)

    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    report = {"experiment": config, "model_parameters": params, "scenarios": summaries}
    pd.concat(trajectories).to_csv(output / "rcs_paths.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path("configs/sensitivity/sequential_ar_synthetic.yaml")
    parser.add_argument("--config", type=Path, default=default)
    parser.add_argument("--update-tex", action="store_true")
    args = parser.parse_args()
    if args.update_tex and args.config != default:
        parser.error("--update-tex requires the thesis synthetic configuration")
    report = run_validation(load_config(args.config))
    print(json.dumps(report["scenarios"], indent=2))
    print(f"Saved to {report['experiment']['output_dir']}")
    if args.update_tex:
        subprocess.run([sys.executable, Path(__file__).with_name("update_thesis_tables.py")], check=True)
