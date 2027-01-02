"""The RQ4 sweep changes only one setting relative to the published model."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from experiments.config import load_config
from experiments.sensitivity import GRID, variants, evaluate_case, save_run, load_run


def test_sweep_keeps_main_and_isolates_each_factor():
    main = load_config()
    before = copy.deepcopy(main)
    grid = load_config(GRID)
    configs = variants(main, grid)
    assert main == before
    assert list(configs)[:7] == [f"p{p}" for p in (1, 3, 5, 7, 9, 11, 13)]
    assert configs["p3"] == main["model"]["params"]
    for name, params in configs.items():
        expected = copy.deepcopy(configs["p3"])
        if name.startswith("p"):
            expected["ar_order"] = int(name[1:])
        else:
            factor, value = name.split("=")
            expected["ar_bayes_prior"][factor] = float(value)
        assert params == expected
    assert len({json.dumps(p, sort_keys=True) for p in configs.values()}) == len(configs)


def test_sweep_rejects_stale_model_or_duplicate_settings():
    main, grid = load_config(), load_config(GRID)
    with pytest.raises(ValueError):
        variants(main, dict(grid, orders=[3, 3]))
    main["model"]["params"]["scoring"] = "bayes_factor"
    with pytest.raises(ValueError):
        variants(main, grid)


def test_run_preserves_previous_results_and_checks_metadata(tmp_path):
    main = load_config()
    main["paths"].update(processed_data_dir=str(tmp_path), results_root=str(tmp_path))
    meta = dict(dataset="re1_ob", case_id="a", normal_samples=40, abnormal_samples=15,
                n_metrics=2, root_cause_service="api")
    folder = tmp_path / "default/rcaeval_re1/re1_ob/a"
    folder.mkdir(parents=True)
    (folder / "case_info.json").write_text(json.dumps(meta))
    rng = np.random.default_rng(17)
    for part, n in (("normal", 40), ("abnormal", 15)):
        pd.DataFrame({"api_cpu": rng.normal(0 if n == 40 else 6, 1, n),
                      "db_cpu": rng.normal(size=n)}).to_csv(folder / f"{part}_data.csv", index=False)
    params = variants(main, load_config(GRID))
    ranks = evaluate_case(main, params, meta)
    assert ranks["p3"] == ["api", "db"]
    assert ranks.keys() == params.keys()
    cases = {"a": meta}
    first = save_run(tmp_path, params, cases, {"a": ranks})
    second = save_run(tmp_path, params, cases, {"a": ranks})
    assert first != second and first.read_bytes() == second.read_bytes()
    assert load_run(first, params, cases)["a"] == ranks
    with pytest.raises(ValueError):
        load_run(first, params, {"a": dict(meta, normal_samples=41)})
    with pytest.raises(ValueError):
        load_run(first, {"p3": params["p3"]}, cases)
    with pytest.raises(ValueError):
        save_run(tmp_path, params, cases, {})
