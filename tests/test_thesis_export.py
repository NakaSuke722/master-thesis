"""Test export guards without requiring the researcher's data or TeX installation."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from evaluation import evaluate_ranking
from experiments.config import load_config
from experiments.paths import case_result_dir
from experiments.re1 import read_results, scores
from experiments.sensitivity import GRID, save_run, variants
from scripts.update_thesis_tables import publish, row, sensitivity_rows, synthetic_rows


def test_fractional_accuracy_includes_short_and_empty_lists_and_exact_ties():
    assert scores([1, 2, 5, 6]) == (0.25, 0.5, 0.5, 0.5, 0.75, 0.5)
    assert row("x", [0.25, 0.25, 0.2], best=0.25) == (
        r"x & \best{0.2500} & \best{0.2500} & 0.2000 \\"
    )


@pytest.fixture
def example(tmp_path):
    cfg = load_config()
    cfg["paths"]["results_root"] = str(tmp_path)
    meta = dict(case_id="case", dataset="re1_ob", benchmark="rcaeval_re1", fault_type="cpu",
                repetition=1, root_cause_service="api", data_source=cfg["data"]["source"],
                source_case_path="api_cpu/1", preprocessing={"strategy": "default"},
                normal_samples=25, abnormal_samples=30, n_metrics=2)
    path = case_result_dir(cfg, "service", "re1_ob") / "case.json"
    path.parent.mkdir(parents=True)
    result = dict(meta, model_used="amber", model_parameters=cfg["model"]["params"],
                  experiment_category="main", experiment_name=cfg["experiment"]["name"],
                  evaluation_granularity="service", ground_truth="api", evaluation_ground_truth="api",
                  run_id=1, predicted_ranking=["db"], execution_time_sec=0.2,
                  input_samples=dict(normal=25, abnormal=30, metrics=2),
                  metrics=evaluate_ranking(["db"], "api"),
                  amber_diagnostics={"service_aggregation": "mean_top3"})
    path.write_text(json.dumps(result))
    return cfg, {"case": meta}, path, result


@pytest.mark.parametrize("change", [
    {"case_id": "extra"}, {"input_samples": {}}, {"data_source": {}}, {"preprocessing": {}},
    {"fault_type": "loss"}, {"model_parameters": {}}, {"evaluation_ground_truth": "db"},
    {"evaluation_granularity": "metric"}, {"predicted_ranking": ["db", "db"]},
    {"execution_time_sec": -1}, {"metrics": {}}, {"predicted_ranking": ["api"]},
])
def test_rejects_stale_or_incompatible_results(example, change):
    cfg, cases, path, result = example
    path.write_text(json.dumps(result | change))
    with pytest.raises(ValueError):
        read_results(cfg, cases)


def test_cohort_must_match_even_when_counts_match(example):
    cfg, cases, path, _ = example
    obs = read_results(cfg, cases)["case"]
    assert obs.rank > 5 and obs.seconds == 0.2 and obs.candidates == 1
    path.rename(path.with_name("other.json"))
    with pytest.raises(ValueError, match="case"):
        read_results(cfg, cases)


def test_check_only_and_no_unnecessary_rewrites(tmp_path):
    output = tmp_path / "results.tex"
    output.write_text("old")
    with pytest.raises(ValueError):
        publish(output, "new", check=True)
    assert output.read_text() == "old"
    publish(output, "new", check=False)
    stamp = output.stat().st_mtime_ns
    publish(output, "new", check=True)
    publish(output, "new", check=False)
    assert output.read_text() == "new" and output.stat().st_mtime_ns == stamp


def test_synthetic_rejects_partial_or_duplicate_trajectories(tmp_path):
    config = load_config("configs/sensitivity/sequential_ar_synthetic.yaml")
    config["output_dir"] = str(tmp_path)
    (tmp_path / "summary.json").write_text(json.dumps(dict(
        experiment=config, model_parameters=load_config()["model"]["params"], scenarios={},
    )))
    (tmp_path / "rcs_paths.csv").write_text(
        "scenario,t," + ",".join(f"rep_{i+1}" for i in range(32)) + "\n" +
        ("lag_change,1," + ",".join(["1"] * 32) + "\n") * 2
    )
    with pytest.raises(ValueError):
        synthetic_rows(config, load_config())


@pytest.mark.parametrize("command", [
    ["run_main.sh", "service"], ["run_baselines.sh", "--baro", "--aggregate-only"],
    ["run_baselines.sh", "--thesis", "--aggregate-only"],
    ["run_sensitivity.sh", "2"],
])
def test_shell_sync_is_opt_in_and_follows_success(tmp_path, command):
    root = Path(__file__).resolve().parents[1]
    log = tmp_path / "calls"
    stub = tmp_path / "stub"
    stub.write_text(f"#!{sys.executable}\nimport sys\n"
                    f"with open({str(log)!r}, 'a') as f: print(*sys.argv[1:], file=f)\n")
    stub.chmod(0o755)
    for options in ([], ["--update-tex"]):
        log.write_text("")
        subprocess.run(["zsh", str(root / "scripts" / command[0]), *command[1:], *options],
                       env=dict(os.environ, AMBER_PYTHON=str(stub)), check=True)
        calls = log.read_text().splitlines()
        if "--thesis" in command:
            jobs = [line for line in calls if "aggregate_results.py" in line]
            assert len(jobs) == 4 and any("baro.yaml" in job for job in jobs)
            assert not any("run.yaml" in job for job in jobs)
        assert sum("update_thesis_tables.py" in line for line in calls) == len(options)
        if options:
            assert "update_thesis_tables.py" in calls[-1]
    stub.write_text("#!/bin/sh\nexit 3\n")
    failed = subprocess.run(["zsh", str(root / "scripts" / command[0]), *command[1:], "--update-tex"],
                            env=dict(os.environ, AMBER_PYTHON=str(stub)))
    assert failed.returncode == 3


def test_prior_rows_cover_every_setting_and_match_the_main_ranking(example, tmp_path):
    cfg, cases, path, result = example
    result.update(predicted_ranking=["db", "api"], metrics=evaluate_ranking(["db", "api"], "api"))
    path.write_text(json.dumps(result))
    baseline = read_results(cfg, cases)
    params = variants(cfg, load_config(GRID))
    guesses = {name: ["db", "api"] for name in params}
    guesses["p13"] = ["api", "db"]
    for dataset in ("re1_ss", "re1_tt"):
        cases[dataset] = dict(cases["case"], dataset=dataset, case_id=dataset)
        baseline[dataset] = baseline["case"]
    predictions = {i: dict(guesses, p13=["db", "api"]) for i in cases}
    predictions["case"] = guesses
    run = save_run(tmp_path, params, cases, predictions)
    rows = sensitivity_rows(cfg, cases, baseline, run)
    assert rows["OrderChange"] == rows["OrderGain"] == 1
    assert rows["OrderLoss"] == 0 and rows["BaseAvg"] == "0.8000"
    assert sum("&" in line for line in rows["PriorRows"]) == 15
    guesses["p3"] = ["api", "db"]
    stale = save_run(tmp_path, params, cases, predictions)
    with pytest.raises(ValueError, match="baseline"):
        sensitivity_rows(cfg, cases, baseline, stale)


@pytest.mark.parametrize("command", [
    ["run_main.sh", "metric"], ["run_main.sh", "service", "other.yaml"],
    ["run_baselines.sh", "--run"], ["run_sensitivity.sh", "0"],
])
def test_unsupported_export_is_rejected_before_starting(command):
    root = Path(__file__).resolve().parents[1]
    failed = subprocess.run(["zsh", str(root / "scripts" / command[0]), *command[1:], "--update-tex"],
                            env=dict(os.environ, AMBER_PYTHON="/usr/bin/false"))
    assert failed.returncode == 2


def test_synthetic_export_rejects_a_mislabeled_change(tmp_path):
    from scripts.validate_sequential_ar import run_validation

    config = load_config("configs/sensitivity/sequential_ar_synthetic.yaml")
    config["output_dir"] = str(tmp_path)
    run_validation(config)
    values, data = synthetic_rows(config, load_config())
    assert len(values["SimulationRows"]) == 4
    assert data.splitlines()[1] == "0 0 0 0 0"
    assert len(data.splitlines()) == 302
    config["scenarios"]["level_change"]["mean"] = 1.5
    run_validation(config)
    with pytest.raises(ValueError):
        synthetic_rows(config, load_config())


def test_incomplete_sensitivity_is_not_published(example, tmp_path):
    cfg, cases, _, _ = example
    params = variants(cfg, load_config(GRID))
    rankings = {name: ["api", "db"] for name in params}
    rankings["p7"] = ["api"]
    with pytest.raises(ValueError):
        save_run(tmp_path, params, cases, {"case": rankings})
    assert not list(tmp_path.glob("run-*.json"))


def test_synthetic_update_rejects_custom_config_before_running(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/validate_sequential_ar.py", "--config", str(tmp_path / "other.yaml"),
         "--update-tex"], cwd=root, capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH=str(root / "src")),
    )
    assert result.returncode == 2 and "requires the thesis" in result.stderr


def test_re1_protocol_must_match_across_methods():
    from scripts.update_thesis_tables import check_protocol

    cfg = load_config()
    baseline = load_config("configs/baselines/baro.yaml")
    check_protocol(cfg, baseline, "baro")
    with pytest.raises(ValueError):
        check_protocol(cfg, baseline, "circa")
    baseline["data"]["normal_window_points"] = 500
    with pytest.raises(ValueError):
        check_protocol(cfg, baseline, "baro")
