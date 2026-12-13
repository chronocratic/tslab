# Getting started with the lab

The lab needs Python 3.12 or newer and no torch: `uv add tslab` installs only the lab.
With [uv](https://docs.astral.sh/uv/):

```bash
uvx tslab new my-experiments --template lab
cd my-experiments
uv sync
uv run python -m my_experiments.experiment --scale 2.0
```

`tslab new --template lab` copies a small project you own from then on. The
default template is `ts` when torch is installed and `lab` otherwise (see [the ts getting started page](../ts/getting-started.md)).

Inside an existing Python project (a `pyproject.toml` in a folder above), the new
folder is also linked into it as a uv workspace member: the parent gains
`[tool.uv.workspace]`, `[tool.uv.sources]` and a `dev` dependency, and the new
project depends on the parent. Tables the parent already has are not edited; the
lines to add are logged. `--layout standalone` skips the linking.

| File | What it is |
|---|---|
| `src/my_experiments/stages.py` | an example stage, `measure`, that returns `Metrics` |
| `src/my_experiments/experiment.py` | the config and one run that calls the stage |
| `src/my_experiments/studies/` | one package per study (see [Studies and HPC](studies.md)) |
| `machines/` | a local and an example SLURM machine profile |
| `tests/test_smoke.py` | runs the script once and dry-runs the `example` study |

## A first stage and run

A {term}`stage` is a function with keyword-only arguments. The decorator caches its result
by a {term}`fingerprint` of its settings and inputs:

```python
import numpy as np

import tslab.lab


@tslab.lab.stage(name='measure', output=tslab.lab.Metrics, version=1)
def measure(*, run: tslab.lab.Run, scale: float) -> tslab.lab.Metrics:
    rng = np.random.default_rng(run.seed)
    return tslab.lab.Metrics(data={'value': scale * float(rng.random())})
```

A run owns a folder, seeds the random number generators and calls the stages:

```python
with tslab.lab.Run(config=config, root=Path('runs'), relative_path=Path('experiment')) as run:
    measure(run=run, scale=config.scale)
```

Each call of a stage in a run is an {term}`instance`, here `measure[default]`.
Caching, states and `tslab status` work per instance.

Run the script again: the instance loads its result. Change `--scale` and only the
affected instances run again. The lab seeds Python `random` and NumPy; for torch, see
[Seeding](run-options.md#seeding).

## What runs again, and what does not

A fingerprint covers the settings and inputs of a stage, not its code and not
the content behind a plain path. Two changes therefore reuse an old result:

- **A file edited at the same path.** A `Path` setting is fingerprinted as
  text. Pass the file as an artifact instead, so its content counts:

  ```python
  @tslab.lab.stage(name='measure', output=tslab.lab.Metrics, version=1)
  def measure(*, run: tslab.lab.Run, data: tslab.lab.Json) -> tslab.lab.Metrics: ...


  measure(run=run, data=tslab.lab.Json.external(path=Path('data/values.json')))
  ```

  `Json` reads a JSON file; for CSV, Parquet or any other format, use a
  [data folder](extending.md#a-data-folder).
- **Changed stage code.** Bump `version` in the decorator (`version=2`) when a
  change can change the result.

## Check that every instance succeeded

A failing instance does not stop the run. It is recorded as `failed`, the
instances that receive its result as `skipped`, and the run still ends as
`finished` with exit code 0 (see {term}`run state`). Check the run before you use its results:

```bash
uv run tslab status runs/experiment --exit-code
```

It returns 0 when every instance is `done` and 4 when any failed or was
skipped. See [Resume and failures](resume-and-failures.md).

## Run a study

```bash
uv run tslab study submit example --machine local --dry-run
uv run tslab study submit example --machine local
uv run tslab status runs/
```

See [Concepts](concepts.md) for what is cached and why, and
[Studies and HPC](studies.md) for grids on a laptop or a cluster.
