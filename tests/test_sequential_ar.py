"""Numerical checks against batch integrals and the AR(1) worked example."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from benchmarks.base import BenchmarkCase
from experiments.config import load_config
from main import run_experiment, select_amber_diagnostics
from models.amber import AMBER
from models.ar_bayes_factor import (
    ARBayesFactorPrior,
    _ar_design,
    _bayesian_regression_log_marginal,
)
from models.sequential_ar import sequential_ar_scores


MAIN = Path("configs/main/rcaeval_re1_zenodo_v2.yaml")


def test_ar1_worked_example_predicts_before_learning_from_both_observations():
    model = AMBER(ar_order=1, ar_include_intercept=False)
    model.fit_predict(
        pd.DataFrame({"a_cpu": [-1, 1, -1, 1]}),
        pd.DataFrame({"a_cpu": [1, 1]}),
    )
    row = model.diagnostics_["metrics"][0]
    # The normal NIG posterior is (m, kappa, alpha, beta) = (-.75, 4, 3.5, 1.375).
    assert row["prediction_m0"] == pytest.approx([-0.75, -0.4])
    assert row["prediction_m1"] == pytest.approx([0.0, 0.5])
    assert row["log_predictive_m0"][0] == pytest.approx(
        student_t.logpdf(1, 7, loc=-0.75, scale=np.sqrt(1.375 / 3.5 * 1.25))
    )
    assert row["log_predictive_m1"][0] == pytest.approx(student_t.logpdf(1, 4))
    assert row["rcs_path"] == pytest.approx([1.61, 2.65], abs=0.005)
    assert row["score"] == row["rcs_path"][-1]


@pytest.mark.parametrize("order", [1, 3, 5])
@pytest.mark.parametrize("intercept", [False, True])
def test_every_prefix_matches_independent_batch_marginal(order, intercept):
    rng = np.random.default_rng(28)
    normal = rng.normal(5, 0.7, (37, 2))
    abnormal = rng.normal(6, 0.9, (14, 2))
    prior = ARBayesFactorPrior(
        intercept_mean=0.3, lag_mean=-0.1, intercept_precision=0.7,
        lag_precision=1.5, alpha=3.25, beta=1.4,
    )
    scores = sequential_ar_scores(
        normal, abnormal, order=order, include_intercept=intercept, prior=prior,
    )

    def batch(x, y):
        start = 0 if intercept else 1
        return _bayesian_regression_log_marginal(
            x[:, start:], y,
            prior_mean=np.array([0.3] + [-0.1] * order)[start:],
            prior_precision=np.array([0.7] + [1.5] * order)[start:],
            alpha=3.25, beta=1.4,
        )

    for i, row in enumerate(scores):
        n, a = normal[:, i], abnormal[:, i]
        pre = (n - n.mean()) / n.std()
        post = (a - n.mean()) / n.std()
        xn, yn = _ar_design(pre, order)
        xa, ya = _ar_design(post, order, history=pre)
        log_n, mean_n, *_ = batch(xn, yn)
        assert row["ar_coefficients"] == pytest.approx(mean_n)
        assert row["ar_pre_rows"] == len(pre) - order
        assert row["ar_post_rows"] == len(post)
        log_shared, log_separate = log_n, 0.0
        for t in range(1, len(post) + 1):
            log0, mean0, *_ = batch(np.vstack((xn, xa[:t])), np.r_[yn, ya[:t]])
            log1, mean1, *_ = batch(xa[:t], ya[:t])
            assert row["log_predictive_m0"][t-1] == pytest.approx(log0 - log_shared, abs=1e-10)
            assert row["log_predictive_m1"][t-1] == pytest.approx(log1 - log_separate, abs=1e-10)
            assert row["rcs_path"][t-1] == pytest.approx(log_n + log1 - log0, abs=1e-10)
            log_shared, log_separate = log0, log1
        assert row["ar_m0_coefficients"] == pytest.approx(mean0)
        assert row["ar_m1_coefficients"] == pytest.approx(mean1)


def test_boundary_first_lags_and_scales_are_independent_of_future_observations():
    rng = np.random.default_rng(9)
    n = rng.normal(2, 3, (60, 1))
    a = rng.normal(1, 0.2, (15, 1))
    full = sequential_ar_scores(n, a)[0]
    first = sequential_ar_scores(n, a[:1])[0]
    assert first["score"] == full["rcs_path"][0]
    assert first["ar_input_center"] == pytest.approx(n.mean())
    assert first["ar_input_scale"] == pytest.approx(n.std())
    x = np.r_[1, ((n[-3:, 0] - n.mean()) / n.std())[::-1]]
    assert first["prediction_m0"][0] == pytest.approx(x @ first["ar_coefficients"])
    assert first["prediction_m1"][0] == 0
    changed = a.copy()
    changed[4:] += 1000
    later = sequential_ar_scores(n, changed)[0]
    assert later["rcs_path"][:4] == full["rcs_path"][:4]
    assert later["prediction_m0"][:5] == full["prediction_m0"][:5]
    assert later["prediction_m1"][:5] == full["prediction_m1"][:5]
    transformed = sequential_ar_scores(100 * n + 3, 100 * a + 3)[0]
    assert transformed["rcs_path"] == pytest.approx(full["rcs_path"])


def test_missing_lags_do_not_collapse_time_and_invalid_metrics_are_not_ranked():
    n = pd.DataFrame({
        "a_cpu": np.arange(12.0), "b_cpu": np.ones(12),
        "c_cpu": np.arange(12.0), "d_cpu": [np.nan] * 12,
    })
    a = pd.DataFrame({
        "a_cpu": [1, np.nan, 2, 3, 4, 5], "b_cpu": np.arange(6),
        "c_cpu": [np.inf] * 6, "d_cpu": np.arange(6),
    })
    model = AMBER(aggregate="service")
    assert model.predict(n, a) == ["a"]
    r, constant, missing, insufficient = model.diagnostics_["metrics"]
    assert r["ar_post_rows"] == 2
    assert r["log_predictive_m0"][1:5] == [None] * 4
    assert r["rcs_path"][1:5] == [r["rcs_path"][0]] * 4
    assert constant["skip_reason"] == "numerically_constant_normal"
    assert missing["skip_reason"] == "no_valid_ar_transitions"
    assert insufficient["skip_reason"] == "insufficient_normal_data"
    assert all(row["rank"] is None for row in [constant, missing, insufficient])
    json.dumps(model.diagnostics_, allow_nan=False)
    assert model.predict(n[["b_cpu"]], a[["b_cpu"]]) == []
    assert model.diagnostics_["ranking_path"] == [[]] * len(a)


def test_service_path_uses_top_three_at_each_step_and_summary_preserves_scores():
    rng = np.random.default_rng(39)
    cols = ["api_cpu", "api_mem", "api_disk", "api_latency", "db_cpu"]
    normal = pd.DataFrame(rng.normal(size=(130, 5)), columns=cols)
    abnormal = pd.DataFrame(rng.normal(size=(45, 5)), columns=cols)
    abnormal.loc[20:, "api_cpu"] += 3
    model = AMBER(aggregate="service")
    ranked = model.fit_predict(normal, abnormal)
    assert model.ar_order == 3 and model.ar_include_intercept
    assert ranked.iloc[0]["service"] == "api"
    paths = np.array([row["rcs_path"] for row in model.diagnostics_["metrics"]])
    expected = np.sort(paths[:4], axis=0)[-3:].mean(axis=0)
    by_service = {r["service"]: r for r in model.diagnostics_["services"]}
    assert by_service["api"]["rcs_path"] == pytest.approx(expected)
    assert by_service["api"]["score"] == pytest.approx(expected[-1])
    assert by_service["db"]["rcs_path"] == pytest.approx(paths[-1])
    compact = AMBER(aggregate="service", store_trace=False)
    pd.testing.assert_frame_equal(compact.fit_predict(normal, abnormal), ranked)
    assert select_amber_diagnostics(model.diagnostics_, "summary") == compact.diagnostics_


@pytest.mark.parametrize("kwargs", [
    {"ar_order": 0}, {"ar_order": 1.5}, {"ar_order": True},
    {"ar_include_intercept": "false"}, {"ar_input_scaling": "none"},
    {"ar_stationarity": "root_projection"}, {"winsor_quantile": 0.01},
    {"residualization": "ar", "scoring": "sequential_ar_bayes_factor"},
])
def test_rejects_invalid_sequential_configuration(kwargs):
    with pytest.raises(ValueError):
        AMBER(**kwargs)


def test_invalid_window_lengths_and_large_finite_lags():
    normal = np.arange(24.0)[:, None]
    with pytest.raises(ValueError, match="more than P"):
        sequential_ar_scores(normal[:3], normal)
    with pytest.raises(ValueError, match="abnormal"):
        sequential_ar_scores(normal, normal[:0])
    scores = sequential_ar_scores(normal, np.full((60, 1), 1e10))
    assert np.isfinite(scores[0]["rcs_path"]).all()


def test_main_config_runs_through_benchmark_without_changing_legacy_outputs(tmp_path):
    config = load_config(MAIN)
    config["paths"].update(processed_data_dir=str(tmp_path), results_root=str(tmp_path))
    case = BenchmarkCase("rcaeval_re1", "re1_ob", "example", "api", "cpu", 120)
    case_dir = tmp_path / "default" / case.benchmark / case.dataset / case.case_id
    case_dir.mkdir(parents=True)
    (case_dir / "case_info.json").write_text(json.dumps(case.to_dict()))
    rng = np.random.default_rng(22)
    for name, size, shift in [("normal", 120, 0), ("abnormal", 45, 3)]:
        pd.DataFrame({
            "api_cpu": rng.normal(shift, 1, size),
            "db_cpu": rng.normal(size=size),
        }).to_csv(case_dir / f"{name}_data.csv", index=False)
    result, output = run_experiment(
        "re1_ob", "cpu", 1, config=config, config_path=str(MAIN),
        granularity="service", benchmark_case=case, batch=True,
    )
    assert "amber_sequential_ar3_zenodo_v2" in output
    assert json.loads(Path(output).read_text()) == result
    assert result["predicted_ranking"] == ["api", "db"]
    diag = result["amber_diagnostics"]
    assert diag["ar_order"] == 3
    assert diag["scoring"] == "sequential_ar_bayes_factor"
    assert "rcs_path" not in diag["metrics"][0]
    assert "rcs_path" not in diag["services"][0]
    assert result["metrics"]["AC@1"] == 1


def test_prefix_ranking_uses_only_available_observations_and_breaks_ties_by_name():
    rng = np.random.default_rng(21)
    normal = pd.DataFrame({"z_cpu": rng.normal(size=30)})
    normal["a_cpu"] = normal["z_cpu"]
    normal["later_cpu"] = normal["z_cpu"]
    abnormal = pd.DataFrame({
        "z_cpu": [1, 2, 3, 4, 5, 6],
        "a_cpu": [1, 2, 3, 4, 5, -6],
        "later_cpu": [np.nan, 0, 1, 2, 3, 4],
    })
    model = AMBER(aggregate="service")
    final = model.predict(normal, abnormal)
    paths = model.diagnostics_["ranking_path"]
    assert paths[0] == ["a", "z"]
    for t, ranked in enumerate(paths, start=1):
        early = AMBER(aggregate="service", store_trace=False)
        assert ranked == early.predict(normal, abnormal.iloc[:t])
    assert final == paths[-1]


def test_synthetic_experiment_reuses_main_and_writes_reproducible_paths(tmp_path):
    from scripts.validate_sequential_ar import run_validation

    config = load_config("configs/sensitivity/sequential_ar_synthetic.yaml")
    config.update(output_dir=str(tmp_path), repetitions=4)
    report = run_validation(config)
    saved = pd.read_csv(tmp_path / "rcs_paths.csv")
    assert report == json.loads((tmp_path / "summary.json").read_text())
    assert report["model_parameters"] == load_config(MAIN)["model"]["params"]
    assert report == run_validation(config)
    assert set(report["scenarios"]) == set(config["scenarios"])
    for scenario, stats in report["scenarios"].items():
        series = saved.loc[saved.scenario == scenario]
        assert len(series) == config["abnormal_points"]
        assert np.median(series.filter(like="rep_").iloc[-1]) == pytest.approx(stats["median_rcs"])
        assert (stats["median_rcs"] < 0) == (scenario == "no_change")


def test_yaml_constructor_preserves_archived_amber_modes():
    from scripts.analyze_ar_pseudo_fault_calibration import _build_model

    root = Path("configs/ablation/rcaeval_re1_zenodo_v2")
    for config_path in root.glob("*.yaml"):
        params = load_config(config_path)["model"]["params"]
        model = AMBER.from_params(params)
        assert model.scoring == params["scoring"]
        assert model.residualization == params["residualization"]
    configured = _build_model(load_config(MAIN)["model"]["params"], "configured")
    assert configured.scoring == "sequential_ar_bayes_factor"
    assert configured.ar_bayes_prior == ARBayesFactorPrior()


def test_resume_and_aggregation_reject_stale_ar_order(tmp_path):
    from aggregate_results import aggregate_config, load_recorded_summary, write_summary
    from experiments.paths import case_result_dir, summary_path
    from runner import _is_completed_case_result

    config = load_config(MAIN)
    config["paths"]["results_root"] = str(tmp_path)
    config["datasets"] = ["re1_ob"]
    case = BenchmarkCase("rcaeval_re1", "re1_ob", "example", "api", "cpu", 120)
    case_dir = case_result_dir(config, "service", case.dataset)
    case_dir.mkdir(parents=True)
    path = case_dir / "example.json"
    path.write_text(json.dumps({
        "model_used": "amber", "model_parameters": config["model"]["params"],
        "experiment_name": config["experiment"]["name"], "experiment_category": "main",
        "dataset": case.dataset, "case_id": case.case_id, "evaluation_granularity": "service",
        "metrics": {"AC@1": 1}, "execution_time_sec": 0.1,
    }))
    summary = aggregate_config(config, "service")
    write_summary(summary_path(config, "service"), summary)
    assert load_recorded_summary(config, "service") == summary
    assert _is_completed_case_result(path, config=config, granularity="service", case=case)
    config["model"]["params"]["ar_order"] = 5
    assert not _is_completed_case_result(path, config=config, granularity="service", case=case)
    assert load_recorded_summary(config, "service") is None
    with pytest.raises(ValueError, match="parameters differ"):
        aggregate_config(config, "service")
