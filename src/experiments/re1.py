"""Cases and common input conditions for the RE1 service-level comparisons."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from evaluation import evaluate_ranking
from experiments.paths import experiment_dir

DATASETS = ("re1_ob", "re1_ss", "re1_tt")
FAULTS = ("cpu", "mem", "disk", "delay", "loss")


def case_metadata(config: dict) -> dict[str, dict]:
    """Read the reference cohort independently of any method's predictions."""
    if (set(config["datasets"]) != set(DATASETS)
            or config["benchmark"]["name"] != "rcaeval_re1"
            or config["data"]["source"]["record"] != "14590730"
            or config["data"]["source"]["version"] != "v2"
            or any(config["data"][f"{p}_window_points"] != 600 for p in ("normal", "abnormal"))
            or config["evaluation"]["granularity"] != "service"):
        raise ValueError("Expected the RE1 v2 service benchmark")
    strategy = config["model"]["preprocess_strategy"]
    root = Path(config["paths"]["processed_data_dir"]) / strategy / "rcaeval_re1"
    cases = {}
    for dataset in DATASETS:
        services = set()
        observed = set()
        for path in sorted((root / dataset).glob("*/case_info.json")):
            info = json.loads(path.read_text(encoding="utf-8"))
            case_id = info["case_id"]
            preprocessing = info["preprocessing"]
            if (case_id in cases or case_id != path.parent.name
                    or info["dataset"] != dataset or info["benchmark"] != "rcaeval_re1"
                    or info["data_source"] != config["data"]["source"]
                    or preprocessing["strategy"] != strategy
                    or not info["root_cause_service"] or info["n_metrics"] <= 0):
                raise ValueError(f"Unexpected or duplicate case: {path}")
            for period in ("normal", "abnormal"):
                key = f"{period}_window_points"
                if (preprocessing[key] != config["data"][key]
                        or not 0 < info[f"{period}_samples"] <= config["data"][key]):
                    raise ValueError(f"{key} mismatch: {path}")
            services.add(info["root_cause_service"])
            observed.add(case_id)
            cases[case_id] = info
            if case_id != f"{dataset}__{info['root_cause_service']}_{info['fault_type']}__{info['repetition']}":
                raise ValueError(f"Inconsistent case ID: {path}")
        expected = {f"{dataset}__{s}_{f}__{rep}" for s in services for f in FAULTS for rep in range(1, 6)}
        if len(services) != 5 or observed != expected:
            raise ValueError(f"Expected 5 services × 5 faults × 5 repetitions in {root / dataset}")
    return cases


def check_ranking(ranking: list[str], case_id: str) -> None:
    """Allow short or empty predictions, never duplicate services."""
    if (not isinstance(ranking, list)
            or any(not isinstance(s, str) or not s for s in ranking)
            or len(ranking) != len(set(ranking))):
        raise ValueError(f"Invalid service ranking: {case_id}")


@dataclass(frozen=True)
class Observation:
    rank: float
    candidates: int
    seconds: float
    ranking: list[str]


def rank_of(ranking: list[str], truth: str) -> float:
    """Keep missing predictions in the denominator for every k."""
    return ranking.index(truth) + 1 if truth in ranking else math.inf


def scores(ranks: list[float]) -> tuple[float, ...]:
    """Return AC@1 through AC@5 followed by Avg@5 from unrounded counts."""
    hits = [sum(rank <= k for rank in ranks) for k in range(1, 6)]
    return (*[hit / len(ranks) for hit in hits], sum(hits) / (5 * len(ranks)))


def read_results(config: dict, cases: dict) -> dict[str, Observation]:
    """Validate case identity and experiment settings before deriving any tables."""
    root = experiment_dir(config) / "service"
    paths = {root / m["dataset"] / f"{key}.json": key for key, m in cases.items()}
    actual = set(root.glob("*/*.json"))
    if actual != paths.keys():
        raise ValueError(f"Missing or unexpected case in {root}: {next(iter(actual ^ paths.keys()))}")
    observations = {}
    for path, case_id in paths.items():
        meta = cases[case_id]
        data = json.loads(path.read_text(encoding="utf-8"))
        truth = meta["root_cause_service"]
        expected = {
            **{key: meta[key] for key in ("dataset", "benchmark", "fault_type", "data_source",
                                         "preprocessing", "source_case_path")},
            "case_id": case_id, "run_id": meta["repetition"],
            "evaluation_granularity": "service",
            "experiment_category": config["experiment"]["category"],
            "experiment_name": config["experiment"]["name"],
            "model_used": config["model"]["target"], "model_parameters": config["model"]["params"],
            "evaluation_ground_truth": truth, "ground_truth": truth,
            "input_samples": {"normal": meta["normal_samples"], "abnormal": meta["abnormal_samples"],
                              "metrics": meta["n_metrics"]},
        }
        for key, value in expected.items():
            if data.get(key) != value:
                raise ValueError(f"{key} mismatch: {path}")
        if config["model"]["target"] == "amber":
            if data["amber_diagnostics"]["service_aggregation"] != "mean_top3":
                raise ValueError(f"Service aggregation mismatch: {path}")
        ranking = data["predicted_ranking"]
        check_ranking(ranking, case_id)
        seconds = data["execution_time_sec"]
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"Invalid execution_time_sec: {path}")
        for key, value in evaluate_ranking(ranking, truth, config["evaluation"]["k_values"]).items():
            if data["metrics"].get(key) != value:
                raise ValueError(f"{key} inconsistent with ranking: {path}")
        observations[case_id] = Observation(rank_of(ranking, truth), len(ranking), seconds, ranking)
    return observations
