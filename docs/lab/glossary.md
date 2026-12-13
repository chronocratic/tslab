# Glossary

The words TSLab uses, in the order you meet them. [Concepts](concepts.md)
explains how they fit together.

## Runs and stages

```{glossary}
run
  One execution of your script inside `with tslab.lab.Run(...) as run:`. It
  owns a {term}`run folder`, seeds the random number generators and records a
  {term}`run state`.

run folder
  The folder of a run, `root / relative_path`. It holds `config.yaml`,
  `meta.json`, `status.json`, the logs and one folder per {term}`instance`.

stage
  A cached step: a function decorated with `@tslab.lab.stage`, or a ready one
  such as `tslab.ml.stages.train`. A stage is the definition; each call of it
  in a run is an {term}`instance`.

instance
  One call of a {term}`stage` in a run, for example `measure[small/a]`.
  Caching, states, error files and `tslab status` all work per instance: a
  stage called three times has three instances, each with its own
  {term}`fingerprint`, folder and {term}`instance state`.

instance name
  The `name=` of a call, such as `('small', 'a')`, which tells the instances of
  one stage apart. A stage called once needs none; its instance is
  `<stage>[default]`.

instance state
  The state of one {term}`instance` in `status.json`: `running`, `done`,
  `failed` (its stage raised an exception) or `skipped` (an input it needs
  failed or was skipped).

run state
  The state of the whole {term}`run`: `running`, `finished`, `failed` or
  `crashed`. `finished` means the `with Run` block completed, **not** that every
  instance is `done`: a failed instance does not stop the run. `failed` means
  an exception left the block (for example with `--run.fail-fast`); `crashed`
  means Ctrl-C or a non-zero `sys.exit`. `tslab status` also shows
  `interrupted` for a run that says `running` but has no live process. Use
  `tslab status --exit-code` to check that every instance is `done`.
```

## Caching

```{glossary}
artifact
  The result of an {term}`instance`, saved in its folder: `tslab.lab.Json`,
  `tslab.lab.Metrics`, `tslab.ml.Tensors`, `tslab.ml.Checkpoint` or your own
  subclass of `tslab.lab.Artifact`. An artifact passed to a stage is an input
  of it.

external artifact
  A file or folder that no stage produced, brought in with
  `SomeArtifact.external(path=...)`. Its {term}`fingerprint` is the hash of
  its content, so editing the file at the same path runs the stages that use
  it again.

fingerprint
  A hash of what an {term}`instance` depends on: the {term}`stage` name and
  {term}`stage version`, the seed, the settings it was called with and the
  fingerprints of its input artifacts. A matching fingerprint loads the saved
  result. It does not cover the code of the stage, nor the content behind a
  plain `Path` setting.

stage version
  The `version=` of `@tslab.lab.stage`. Bump it after changing the code of a
  stage, so results of the old code are not reused.
```

## Configs and studies

```{glossary}
config
  A frozen dataclass whose fields are the settings of a run and the flags of
  its command line. See [Configs and presets](configs-and-presets.md).

preset
  A named, complete config for one run by hand, such as `mean-small`. The
  command `no-preset` starts from the config class instead.

study
  A saved definition of a round of experiments: a named set of
  {term}`grids <grid>` that is submitted, checked, resubmitted and collected as
  one. See [Studies and HPC](studies.md).

grid
  Part of a study: one script command run for every combination of the values
  of its {term}`axes <axis>`. Each combination is one {term}`run`.

axis
  One dimension of a {term}`grid`: a mapping from value names to settings,
  such as the seeds, datasets or recipes to try.

recipe
  The usual name of the axis that chooses the method, often built from
  presets with `from_presets`.

machine profile
  A TOML file in `machines/` that says where and how a study runs on one
  machine: the {term}`launcher`, the output root, resources and machine
  settings.

launcher
  How a machine profile starts runs: `local` (processes on this machine) or
  `slurm` (SLURM job arrays).
```
