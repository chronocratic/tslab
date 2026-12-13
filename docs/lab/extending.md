# Extending the lab

Everything the lab offers ready-made has a small interface you can implement.
Trainers and data sources are in [Extending ml](../ml/extending.md). The other
layers are in [Extending ts](../ts/extending.md).

## A stage

```python
@tslab.lab.stage(name='measure', output=tslab.lab.Metrics, version=1)
def measure(
    *,
    run: tslab.lab.Run,
    name: tslab.lab.InstanceName | None = None,
    values: tslab.lab.Json,
    scale: float,
) -> tslab.lab.Metrics: ...
```

Arguments are keyword-only. Artifacts among them are the inputs of the stage; the
rest are settings and must be fingerprintable. Omit `name` for a stage that
runs once per run. `in_place=True` lets a long stage write into its final
folder while running and resume from what it wrote.

An artifact you build yourself (not returned by a stage) has no fingerprint
and cannot be passed to a stage: compute it in a stage, or use
`Artifact.external(path=...)` for a file.

Only artifacts passed **directly** as arguments count as inputs. An artifact
wrapped inside another object is invisible to TSLab: a failure upstream would
not skip the stage. Pass it as its own argument instead.

A stage that uses torch must import `tslab.ml`, so the run seeds torch and
records the torch metadata. See [Seeding](run-options.md#seeding).

## An artifact

Subclass `tslab.lab.Artifact` and implement `save(*, directory)` and the class
method `load(cls, *, directory)`: `save` writes the files into a folder, `load`
reads them back.

### A data folder

`external` brings an outside folder in through `load`, fingerprinted by the
content of every file in it. This small artifact makes any data folder (CSV,
Parquet, text) a stage input, so editing a file runs the stages that use it
again:

```python
import shutil
from pathlib import Path
from typing import Self

import tslab.lab


class DataFolder(tslab.lab.Artifact):
    """A folder of data files, fingerprinted by the content of every file."""

    def __init__(self, *, path: Path) -> None:
        self.path = path

    def save(self, *, directory: Path) -> None:
        shutil.copytree(self.path, directory, dirs_exist_ok=True)

    @classmethod
    def load(cls, *, directory: Path) -> Self:
        return cls(path=directory)


@tslab.lab.stage(name='fit', output=tslab.lab.Metrics, version=1)
def fit(*, run: tslab.lab.Run, data: DataFolder) -> tslab.lab.Metrics:
    rows = (data.path / 'train.csv').read_text().splitlines()
    ...


fit(run=run, data=DataFolder.external(path=Path('data')))
```

The folder is not copied into the run folder: the stage reads it where it is.

## A tracker

Subclass `tslab.lab.Tracker`: `start`, `log_params`, `log_metrics`, `log_file`,
`finish`. Pass instances to `Run(trackers=...)`.
