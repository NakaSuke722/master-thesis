"""Validate saved RE1 runs and render the numerical material for Section 4."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory

from experiments.config import load_config
from experiments.re1 import DATASETS, FAULTS, case_metadata, rank_of, read_results, scores
from experiments.sensitivity import GRID, RUNS, load_run, variants

OUTPUT = Path("paper/thesis/generated/experiment.tex")
SYNTHETIC = Path("configs/sensitivity/sequential_ar_synthetic.yaml")
METHODS = {
    "amber": "AMBER", "circa": "CIRCA", "baro": "BARO", "rcd": "RCD",
    "epsilon_diagnosis": r"$\epsilon$-Diagnosis",
}
SYSTEMS = dict(zip(DATASETS, ("Online Boutique", "Sock Shop", "Train Ticket"), strict=True))
KINDS = dict(zip(FAULTS, ("CPU負荷", "メモリ負荷", "ディスク負荷", "通信遅延", "パケット損失"), strict=True))
SCENARIOS = {
    "no_change": r"変化なし & \NA",
    "lag_change": r"自己回帰係数 & $\phi_3:0.25\to-0.25$",
    "variance_change": r"誤差分散 & $\sigma^2:1\to4$",
    "level_change": r"平均水準 & $\mu:0\to2$",
}
FACTORS = {
    "intercept_precision": r"\lambda_c", "lag_precision": r"\lambda_\phi",
    "alpha": r"\alpha", "beta": r"\beta",
}


def row(label: str, values: list, best: float | None = None) -> str:
    """Bold exact maxima before rounding. Preserve preformatted cells."""
    cells = [label]
    for value in values:
        cell = f"{value:.4f}" if isinstance(value, float) else str(value)
        cells.append(rf"\best{{{cell}}}" if best is not None and value == best else cell)
    return " & ".join(cells) + r" \\"


def by_column(matrix: dict) -> list[str]:
    """Compare all methods or orders within each column, including ties."""
    maxima = [max(column) for column in zip(*matrix.values(), strict=True)]
    return [
        row(label, [rf"\best{{{v:.4f}}}" if v == top else v
                    for v, top in zip(values, maxima, strict=True)])
        for label, values in matrix.items()
    ]


def synthetic_rows(config: dict, main: dict) -> tuple[dict, str]:
    """Reconstruct the quartiles and plot from the same 32 paired trials."""
    root = Path(config["output_dir"])
    report = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    # These values are also typeset in the equations and row labels of Section 4.
    if (report["experiment"] != config or report["model_parameters"] != main["model"]["params"]
            or config["normal"] != dict(phi=[0.45, -0.15, 0.25], sigma=1, mean=0)
            or config["scenarios"] != dict(no_change={}, lag_change=dict(phi=[0.45, -0.15, -0.25]),
                                            variance_change=dict(sigma=2), level_change=dict(mean=2))
            or (config["burn_in"], config["normal_points"], config["abnormal_points"],
                config["repetitions"]) != (200, 300, 300, 32)):
        raise ValueError("Unexpected synthetic experiment or model")
    n, end = config["repetitions"], config["abnormal_points"]
    samples = {}
    with (root / "rcs_paths.csv").open(encoding="utf-8", newline="") as stream:
        records = csv.reader(stream)
        if next(records, None) != ["scenario", "t", *(f"rep_{i+1}" for i in range(n))]:
            raise ValueError("Unexpected synthetic CSV columns")
        for name, step, *cells in records:
            key = name, int(step)
            values = list(map(float, cells))
            if (key in samples or name not in SCENARIOS or not 1 <= key[1] <= end
                    or len(values) != n or not all(map(math.isfinite, values))):
                raise ValueError(f"Invalid or duplicate trajectory: {key}")
            samples[key] = values
    if len(samples) != len(SCENARIOS) * end or report["scenarios"].keys() != SCENARIOS.keys():
        raise ValueError("Incomplete synthetic trajectories")

    table = []
    for name, label in SCENARIOS.items():
        values = samples[name, end]
        count = sum(x > 0 for x in values)
        stats = report["scenarios"][name]
        if (median(values) != stats["median_rcs"] or count / n != stats["positive_fraction"]):
            raise ValueError(f"Synthetic summary mismatch: {name}")
        quartiles = [f"${q:.2f}$" for q in quantiles(values, method="inclusive")]
        table.append(row(label, [*quartiles, count]))

    plot = ["t " + " ".join(SCENARIOS), "0 0 0 0 0"]
    for t in range(1, end + 1):
        plot.append(f"{t} " + " ".join(f"{median(samples[s, t]):.5f}" for s in SCENARIOS))
    return {
        "SimulationRows": table,
        "LagEarly": f"{median(samples['lag_change', 50]):.2f}",
        "LagMiddle": f"{median(samples['lag_change', 100]):.2f}",
        "LagEnd": f"{median(samples['lag_change', end]):.2f}",
        "VarianceEnd": f"{median(samples['variance_change', end]):.2f}",
        "LevelEnd": f"{median(samples['level_change', end]):.2f}",
    }, "\n".join(plot)


def comparison_rows(cases: dict, results: dict) -> dict:
    """Compute all comparisons from the same case IDs, including paired hits."""
    systems = {d: [i for i, m in cases.items() if m["dataset"] == d] for d in SYSTEMS}
    faults = {f: [i for i, m in cases.items() if m["fault_type"] == f] for f in KINDS}

    def spread(ids, field):
        counts = [cases[i][field] for i in ids]
        low, high = min(counts), max(counts)
        return f"{low:,}--{high:,}" if low != high else f"{low:,}"

    def accuracy(method, ids):
        return scores([results[method][i].rank for i in ids])

    def hits(method, k, ids=cases):
        return {i for i in ids if results[method][i].rank <= k}

    def seconds(method, ids):
        return f"{median(results[method][i].seconds for i in ids):.2f}"

    def groups(labels, subsets):
        rows = []
        for key, label in labels.items():
            ids = subsets[key]
            values = [accuracy(method, ids)[-1] for method in METHODS]
            rows.append(row(f"{label} & {len(ids)}", values, best=max(values)))
        return rows

    def gap(dataset):
        ids = systems[dataset]
        return f"{abs(accuracy('amber', ids)[-1] - accuracy('circa', ids)[-1]):.4f}"

    first, other = hits("amber", 1), hits("circa", 1)
    five, other_five = hits("amber", 5), hits("circa", 5)
    ob, tt = systems["re1_ob"], systems["re1_tt"]
    mem, loss, cpu = faults["mem"], faults["loss"], faults["cpu"]
    return {
        "InputRows": [row(SYSTEMS[d], [spread(ids, key) for key in
                      ("normal_samples", "abnormal_samples", "n_metrics")])
                      for d, ids in systems.items()],
        "AccuracyRows": by_column({name: accuracy(m, cases) for m, name in METHODS.items()}),
        "RuntimeRows": [row(name, [seconds(m, ids) for ids in (*systems.values(), cases)])
                        for m, name in METHODS.items()],
        "SystemRows": groups(SYSTEMS, systems),
        "FaultRows": groups(KINDS, faults),
        "AmberFirst": len(first), "CircaFirst": len(other), "BothFirst": len(first & other),
        "AmberOnly": len(first - other), "CircaOnly": len(other - first),
        "ExtraFive": len(five - first), "AmberFive": len(five), "CircaFive": len(other_five),
        "FirstGap": abs(len(first) - len(other)), "FifthGap": abs(len(five) - len(other_five)),
        "BaroFirst": len(hits("baro", 1)), "RcdFirst": len(hits("rcd", 1)),
        "BaroFive": len(hits("baro", 5)), "RcdFive": len(hits("rcd", 5)),
        "RcdShort": sum(v.candidates < 5 for v in results["rcd"].values()),
        "EpsilonShort": sum(v.candidates < 5 for v in results["epsilon_diagnosis"].values()),
        "AmberTime": seconds("amber", cases), "BaroTime": seconds("baro", cases),
        "AmberTrain": seconds("amber", tt), "BaroTrain": seconds("baro", tt),
        "CircaTrain": seconds("circa", tt),
        "SockGap": gap("re1_ss"), "TrainGap": gap("re1_tt"), "BoutiqueGap": gap("re1_ob"),
        "BoutiqueOne": f"{accuracy('amber', ob)[0]:.4f}",
        "BoutiqueThree": f"{accuracy('circa', ob)[2]:.4f}",
        "BoutiqueFive": f"{accuracy('baro', ob)[4]:.4f}",
        "MemoryAvg": f"{accuracy('amber', mem)[-1]:.4f}",
        "LossAvg": f"{accuracy('amber', loss)[-1]:.4f}",
        "MemoryFirst": len(first.intersection(mem)),
        "MemorySecond": len(hits("amber", 2, mem) - first),
        "LossFirst": len(first.intersection(loss)), "LossMiss": len(set(loss) - five),
        "CpuCirca": len(other.intersection(cpu)), "CpuAmber": len(first.intersection(cpu)),
    }


def sensitivity_rows(main: dict, cases: dict, reference: dict, path: Path) -> dict:
    """Check the shared baseline, then isolate order and each prior parameter."""
    grid = load_config(GRID)
    params = variants(main, grid)
    rankings = load_run(path, params, cases)
    if (grid["orders"] != list(range(1, 14, 2)) or grid["prior"].keys() != FACTORS.keys()
            or main["model"]["params"]["ar_order"] != 3):
        raise ValueError("Check the orders, prior factors and reference in Section 4")
    for i, item in rankings.items():
        if item["p3"] != reference[i].ranking:
            raise ValueError(f"Sensitivity baseline disagrees with main ranking: {i}")

    ranks = {
        key: {i: rank_of(rankings[i][key], case["root_cause_service"]) for i, case in cases.items()}
        for key in params
    }
    overall = {key: scores(list(values.values())) for key, values in ranks.items()}
    orders = {}
    for order in grid["orders"]:
        key = f"p{order}"
        ac = overall[key]
        systems = [scores([ranks[key][i] for i in cases if cases[i]["dataset"] == d])[-1]
                   for d in DATASETS]
        orders[str(order)] = [ac[0], ac[2], ac[4], ac[-1], *systems]

    def prior_row(label, value, key):
        ac = overall[key]
        return row(label, [value, ac[0], ac[2], ac[4], ac[-1]])

    prior = [prior_row("主実験", r"\NA", "p3")]
    for factor, symbol in FACTORS.items():
        baseline = main["model"]["params"]["ar_bayes_prior"][factor]
        prior.append(r"\midrule")
        label = "$" + symbol + "$"
        for value in grid["prior"][factor]:
            if value != baseline:
                prior.append(prior_row(label, f"{value:g}", f"{factor}={value:g}"))
                label = ""

    first = {k: {i for i, r in ranks[k].items() if r == 1} for k in ("p3", "p13")}
    return {
        "OrderRows": by_column(orders), "PriorRows": prior,
        "BaseAvg": f"{overall['p3'][-1]:.4f}", "HighAvg": f"{overall['p13'][-1]:.4f}",
        "OrderChange": sum(item["p3"][0] != item["p13"][0] for item in rankings.values()),
        "OrderGain": len(first["p13"] - first["p3"]), "OrderLoss": len(first["p3"] - first["p13"]),
        "BetaLow": f"{overall['beta=0.1'][-1]:.4f}", "BetaHigh": f"{overall['beta=10'][-1]:.4f}",
    }


def check_protocol(main: dict, config: dict, name: str) -> None:
    """Check shared inputs and evaluation, allowing method-specific aggregation."""
    target = "baro_robust_scorer" if name == "baro" else name
    if (config["model"]["target"] != target
            or any(config[key] != main[key] for key in ("benchmark", "data", "datasets"))
            or config["model"]["preprocess_strategy"] != main["model"]["preprocess_strategy"]
            or config["paths"]["processed_data_dir"] != main["paths"]["processed_data_dir"]
            or any(config["evaluation"][key] != main["evaluation"][key]
                   for key in ("granularity", "k_values"))):
        raise ValueError(f"Inconsistent RE1 protocol: {name}")


def render(path: Path) -> str:
    """Build a single TeX snapshot so the figure, prose and tables change together."""
    main = load_config()
    # Reject a change to the reference prior printed in equations (4.1) and (4.4).
    prior = main["model"]["params"]["ar_bayes_prior"]
    if prior != dict(intercept_mean=0, lag_mean=0, intercept_precision=0.01,
                     lag_precision=1, alpha=2, beta=1):
        raise ValueError("Check the main prior in Section 4")
    cases = case_metadata(main)
    results = {"amber": read_results(main, cases)}
    for name in METHODS:
        if name == "amber":
            continue
        config = load_config(f"configs/baselines/{name}.yaml")
        check_protocol(main, config, name)
        results[name] = read_results(config, cases)
    macros, plot = synthetic_rows(load_config(SYNTHETIC), main)
    macros.update(comparison_rows(cases, results))
    macros.update(sensitivity_rows(main, cases, results["amber"], path))
    lines = ["% Generated by scripts/update_thesis_tables.py. Do not edit by hand."]
    for name, value in macros.items():
        if isinstance(value, list):
            value = "%\n    " + "\n    ".join(value) + "%\n"
        lines.append(rf"\newcommand{{\Exp{name}}}{{{value}}}")
    lines.extend([r"\pgfplotstableread{", plot, r"}\ExpRcsData"])
    return "\n".join(lines) + "\n"


def publish(output: Path, content: str, check: bool) -> None:
    """Verify without writing, or replace only a complete, changed snapshot."""
    if output.is_file() and output.read_text(encoding="utf-8") == content:
        return
    if check:
        raise ValueError(f"Out of date: {output}. Run scripts/update_thesis_tables.sh")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        pending = Path(folder) / output.name
        pending.write_text(content, encoding="utf-8")
        pending.replace(output)


def update(path: Path | None = None, check: bool = False) -> None:
    """Use the requested sensitivity result, or validate the latest completed run."""
    if path is None:
        path = max(RUNS.glob("run-*.json"), default=None)
        if path is None:
            raise ValueError("Missing RQ4 results. Run scripts/run_sensitivity.sh first")
    print(f"RQ4: {path}")
    publish(OUTPUT, render(path), check)
    print(f"{'Checked' if check else 'Synchronized'}: {OUTPUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity-run", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        update(args.sensitivity_run, args.check)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"TeX export failed: {exc}\n")
