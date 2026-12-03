import gzip
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from src.search_space.search_space import SearchSpace
from src.visualizations.preprocessing.config_export import export_configurations

TASK_CONFIG = {
    "problem_type": "regression",
    "random_state": 78,
    "search_space": {
        "classifiers": ["LGBM"],
        "regressors": ["LGBM", "FastAIMLP"],
        "preprocessors": {
            "scalers": ["StandardScaler"],
            "dim_reducers": ["None"],
            "imputers": ["NumericalSimpleImputer"],
            "encoders": ["OneHotEncoder"],
            "feat_selectors": ["None"],
        },
    },
}


def _write_configs(path, configs):
    """Serialize like RunHistory: every value is stringified."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {f"iter_{i}": {str(k): str(v) for k, v in dict(c).items()} for i, c in enumerate(configs)}
    path.write_text(yaml.dump(payload, default_flow_style=False, sort_keys=False))


def _write_history(path, n_iterations, n_folds=2):
    pd.DataFrame({
        "iteration": [i for i in range(n_iterations) for _ in range(n_folds)],
        "fold": list(range(n_folds)) * n_iterations,
    }).to_csv(path, index=False)


def _write_run(run_dir, configs_by_layout, mitigation):
    run_dir.mkdir(parents=True)
    (run_dir / "task_config.yaml").write_text(yaml.dump({**TASK_CONFIG, "mitigation_strategy": mitigation}))
    total = 0
    for (configs_name, history_name), configs in configs_by_layout.items():
        _write_configs(run_dir / configs_name, configs)
        _write_history(run_dir / history_name, len(configs))
        total += len(configs)
    if "history.csv" not in [h for _, h in configs_by_layout]:
        _write_history(run_dir / "history.csv", total)


@pytest.fixture
def sampled_configs():
    space = SearchSpace(TASK_CONFIG).get_space()
    space.seed(0)
    return [
        {k: v.item() if isinstance(v, np.generic) else v for k, v in dict(c).items()}
        for c in space.sample_configuration(12)
    ]


@pytest.fixture
def experiment(tmp_path, sampled_configs):
    exp_dir = tmp_path / "LGBM_1_20260101_000000"
    _write_run(exp_dir / "run_cv", {("configs.yaml", "history.csv"): sampled_configs[:4]}, "cv")
    _write_run(
        exp_dir / "run_mlplan",
        {
            ("phase1/configs.yaml", "history_phase_one.csv"): sampled_configs[4:10],
            ("phase2/configs.yaml", "history_phase_two.csv"): sampled_configs[10:],
        },
        "mlplan",
    )
    return exp_dir


def test_export_nests_native_values_by_experiment_phase_and_iteration(experiment, sampled_configs, tmp_path):
    output = export_configurations([experiment], tmp_path / "configs.jsonl.gz", verbose=False)
    with gzip.open(output, "rt") as f:
        lines = [json.loads(line) for line in f]

    source = experiment.name
    assert lines == [
        {f"{source}::run_cv": {str(i): c for i, c in enumerate(sampled_configs[:4])}},
        {
            f"{source}::run_mlplan": {
                "mlplan_phase1": {str(i): c for i, c in enumerate(sampled_configs[4:10])},
                "mlplan_phase2": {str(i): c for i, c in enumerate(sampled_configs[10:])},
            }
        },
    ]
    mlplan = lines[1][f"{source}::run_mlplan"]
    exported = [
        *lines[0][f"{source}::run_cv"].values(),
        *mlplan["mlplan_phase1"].values(),
        *mlplan["mlplan_phase2"].values(),
    ]
    # Dict equality treats 1 == 1.0 == True, so check native types separately.
    assert [{k: type(v) for k, v in c.items()} for c in exported] == [
        {k: type(v) for k, v in c.items()} for c in sampled_configs
    ]


def test_export_rejects_configs_that_do_not_match_history(experiment, tmp_path):
    _write_history(experiment / "run_mlplan" / "history_phase_two.csv", n_iterations=3)

    with pytest.raises(ValueError, match="missing configs for \\[2\\]"):
        export_configurations([experiment], tmp_path / "configs.jsonl.gz", verbose=False)
    assert not (tmp_path / "configs.jsonl.gz").exists()
