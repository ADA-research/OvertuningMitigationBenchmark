"""Export every evaluated hyperparameter configuration to one gzipped JSON Lines file.

Each line holds one experiment and maps its ``experiment_id`` (the column in the released
results and trajectory tables) to its configurations, keyed by iteration::

    {"<experiment_id>": {"0": {"<hyperparameter>": <value>, ...}, "1": {...}, ...}}

ML-Plan restarts its iteration counter in phase 2, so ML-Plan experiments add a phase level::

    {"<experiment_id>": {"mlplan_phase1": {"0": {...}, ...}, "mlplan_phase2": {"0": {...}, ...}}}

Hyperparameters are listed as in ``configs.yaml``. Values are decoded from their stringified form
using the run's ConfigSpace, so they keep their native JSON types; inactive conditional
hyperparameters are omitted.

The file consists of one gzip member per experiment source; standard gzip readers
(``gzip.open``, ``zcat``, pandas) read it as one stream.
"""

from __future__ import annotations

import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    FloatHyperparameter,
    IntegerHyperparameter,
    OrdinalHyperparameter,
)

from src.search_space.search_space import SearchSpace

# (mlplan_phase key, configs.yaml location, history CSV holding the same iterations)
_PHASE_LAYOUTS = {
    False: ((None, "configs.yaml", "history.csv"),),
    True: (
        ("mlplan_phase1", "phase1/configs.yaml", "history_phase_one.csv"),
        ("mlplan_phase2", "phase2/configs.yaml", "history_phase_two.csv"),
    ),
}

_SPACE_CACHE: dict[str, object] = {}

try:
    _YAML_LOADER = yaml.CSafeLoader
except AttributeError:  # pragma: no cover - libyaml is optional
    _YAML_LOADER = yaml.SafeLoader


def _native(value):
    return value.item() if isinstance(value, np.generic) else value


def _get_space(task_config: dict):
    key = json.dumps(
        [task_config["problem_type"], task_config["search_space"], task_config["random_state"]],
        sort_keys=True,
    )
    if key not in _SPACE_CACHE:
        _SPACE_CACHE[key] = SearchSpace(task_config).get_space()
    return _SPACE_CACHE[key]


def _choices(hp) -> tuple:
    if isinstance(hp, CategoricalHyperparameter):
        return tuple(_native(c) for c in hp.choices)
    if isinstance(hp, OrdinalHyperparameter):
        return tuple(_native(c) for c in hp.sequence)
    if isinstance(hp, Constant):
        return (_native(hp.value),)
    raise TypeError(f"Unsupported hyperparameter type for '{hp.name}': {type(hp).__name__}")


def _decode_value(hp, raw):
    raw = raw if isinstance(raw, str) else str(raw)
    if isinstance(hp, IntegerHyperparameter):
        return int(raw)
    if isinstance(hp, FloatHyperparameter):
        return float(raw)
    matches = [c for c in _choices(hp) if str(c) == raw]
    if len(matches) != 1:
        raise ValueError(f"Value {raw!r} does not match exactly one choice of '{hp.name}'")
    return matches[0]


def _run_dirs(exp_dir: Path) -> list[Path]:
    """Run directories included in the released tables (same rule as ``load_experiment``)."""
    return sorted(p for p in exp_dir.iterdir() if p.is_dir() and (p / "history.csv").exists())


def _load_task_config(run_dir: Path) -> dict:
    with open(run_dir / "task_config.yaml") as f:
        return yaml.safe_load(f)


def _phase_configs(run_dir: Path, space, configs_name: str, history_name: str) -> dict[str, dict]:
    configs_path = run_dir / configs_name
    if not configs_path.exists():
        raise FileNotFoundError(f"Missing configurations file: {configs_path}")
    with open(configs_path) as f:
        raw_configs = yaml.load(f, Loader=_YAML_LOADER) or {}

    by_iteration = {}
    for iteration_key, config in raw_configs.items():
        iteration = int(str(iteration_key).removeprefix("iter_"))
        decoded = {}
        for name, raw in config.items():
            if name not in space:
                raise ValueError(f"Hyperparameter '{name}' in {configs_path} is not in the run's search space")
            try:
                decoded[name] = _decode_value(space[name], raw)
            except ValueError as error:
                raise ValueError(f"{configs_path} [{iteration_key}]: {error}") from error
        by_iteration[iteration] = decoded

    history_iterations = set(pd.read_csv(run_dir / history_name, usecols=["iteration"])["iteration"])
    if set(by_iteration) != history_iterations:
        raise ValueError(
            f"{configs_path} iterations do not match {run_dir / history_name}: "
            f"missing configs for {sorted(history_iterations - set(by_iteration))[:10]}, "
            f"configs without results for {sorted(set(by_iteration) - history_iterations)[:10]}"
        )
    return {str(i): by_iteration[i] for i in sorted(by_iteration)}


def _run_entry(run_dir: Path) -> tuple[dict, int]:
    task_config = _load_task_config(run_dir)
    space = _get_space(task_config)
    is_mlplan = task_config.get("mitigation_strategy") == "mlplan"
    phases = {
        phase: _phase_configs(run_dir, space, configs_name, history_name)
        for phase, configs_name, history_name in _PHASE_LAYOUTS[is_mlplan]
    }
    n_configs = sum(len(configs) for configs in phases.values())
    return (phases if is_mlplan else phases[None]), n_configs


def _source_block(exp_dir: str) -> tuple[bytes, int, int]:
    """Gzip-compressed JSON Lines for one experiment source, plus its run and configuration counts."""
    exp_path = Path(exp_dir)
    lines, n_configs = [], 0
    for run_dir in _run_dirs(exp_path):
        entry, n = _run_entry(run_dir)
        n_configs += n
        lines.append(json.dumps({f"{exp_path.name}::{run_dir.name}": entry}, separators=(",", ":"), allow_nan=False))
    data = "".join(line + "\n" for line in lines).encode()
    return gzip.compress(data, compresslevel=9, mtime=0), len(lines), n_configs


def export_configurations(
    experiment_dirs: list[str],
    output_path: str | Path,
    n_jobs: int = 1,
    verbose: bool = True,
) -> Path:
    """Write all configurations of the given experiment directories to one ``.jsonl.gz`` file.

    ``n_jobs`` processes handle experiment directories in parallel (-1 uses all CPUs);
    lines are written in the order of ``experiment_dirs``.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    experiment_dirs = [str(d) for d in experiment_dirs]
    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1

    tmp_path = output_path.with_name(output_path.name + ".tmp")
    n_runs = n_configs = 0
    with ExitStack() as stack:
        map_fn = map if n_jobs == 1 else stack.enter_context(ProcessPoolExecutor(max_workers=n_jobs)).map
        try:
            with open(tmp_path, "wb") as f:
                blocks = map_fn(_source_block, experiment_dirs)
                for index, (exp_dir, (block, runs, configs)) in enumerate(zip(experiment_dirs, blocks), start=1):
                    f.write(block)
                    n_runs += runs
                    n_configs += configs
                    if verbose:
                        print(
                            f"[configurations] Completed {index}/{len(experiment_dirs)}; "
                            f"experiment={Path(exp_dir).name}, runs={runs:,}, configurations={configs:,}",
                            flush=True,
                        )
            os.replace(tmp_path, output_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    if verbose:
        print(f"Wrote {n_configs:,} configurations of {n_runs:,} experiments to {output_path}")
    return output_path


if __name__ == "__main__":
    import argparse

    from src.visualizations.preprocessing.pipeline import discover_experiment_dirs
    from src.visualizations.preprocessing.shared_utils import CONFIGURATIONS_FILE

    parser = argparse.ArgumentParser(description="Export all evaluated configurations to gzipped JSON Lines.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", default=f"src/visualizations/data/{CONFIGURATIONS_FILE}")
    parser.add_argument("--n-jobs", type=int, default=-1, help="-1 uses all CPUs.")
    args = parser.parse_args()

    try:
        experiment_dirs = discover_experiment_dirs(args.results_dir)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    export_configurations([str(path) for path in experiment_dirs], args.output, n_jobs=args.n_jobs)
