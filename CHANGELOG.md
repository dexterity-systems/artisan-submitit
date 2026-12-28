# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Steps on SLURM can use configured calls: pass `called_operations` to
  `runner.prepare` and to the pipeline step. Called operations run inside the
  parent's job and cannot request GPUs.
- `SlurmRunner` and `SlurmIntraRunner` make prepared `external_files` available to
  jobs through the shared filesystem.
- Artisan records the worker's log, tool output, and command records for successful
  SLURM units and for units whose operation failed. See
  [failure evidence](docs/slurm.md#failure-evidence).
- `SlurmRunner` for Submitit-managed SLURM job arrays.
- `SlurmIntraRunner` for bounded `srun` execution inside an allocation.
- Unit, real-SLURM Docker, packaging, documentation, and release workflows.
- Runnable tutorials using Artisan's built-in operations for queue execution,
  existing allocations, batching, and managed commands, with a Pixi notebook
  environment and real-SLURM notebook tests.

### Changed

- Curators such as `Filter` and `Merge` run as one unit, in a SLURM job or step like any
  other operation, with the same resources, logs, cancellation and requeue handling.
  `prepare_curator`, `resolve_curator` and `launch_curator` are removed: replace
  `runner.prepare_curator(Merge())` with `runner.prepare(Merge)`. This needs an Artisan
  version whose runners declare `supports_curators`. Upgrade both packages in the
  controller and worker environments, then call `runner.prepare` again.
- `RunnerResources` without a `time_limit` is accepted. A job gets one hour, and an
  `srun` step inside an allocation has no limit of its own.
- Errors, logs, and command records of a unit keep the values of SLURM's own variables,
  such as the rank and task count, so paths and line numbers stay readable. This needs
  an Artisan version whose workers accept `public_runtime_env`. Upgrade both packages in
  the controller and worker environments, then call `runner.prepare` again.
- The provider requires a current Artisan `main`, which passes creator workers their
  own local paths instead of the pipeline store. Earlier Artisan versions no longer
  work. Upgrade both packages in the controller and worker environments, then call
  `runner.prepare` again.
- Workers start from Artisan's shared dependency installation and its separate layer
  for local packages. `prepare` removes environments unused for 14 days. The cache
  filesystem must support `flock` between nodes to protect running jobs. See
  [shared cache and file locks](docs/slurm.md#shared-cache-and-file-locks).
- SLURM execution moved out of Artisan core into this optional provider.
- Versions are derived from Git tags with hatch-vcs.
- Scheduler arguments reject abbreviated forms of Artisan-managed resource and
  topology options. Empty GRES overrides preserve portable GPU requests, and
  array/intra-allocation concurrency limits require positive integers.
- Cancellation implements Artisan 0.2.0's typed evidence contract. Workers
  compose the public local runner for Python and managed-command cleanup;
  confirmation requires native ownership evidence and terminal transport.
  Missing or nested uncertain evidence remains UNKNOWN.
- Cancellation uses one bounded background cleanup budget, persistent per-batch
  requests, and exact job or validated step IDs. Collection reads atomic provider
  outcomes without Submitit's unbounded result or watcher waits.
- Intra-allocation execution rejects asynchronous launch and allocation override
  options. Current APIs and fresh format-7 stores are required.
- CI pins the selected core candidate, verifies mounted source revisions, and
  smoke-tests clean built distributions. Publication requires the actual
  published Artisan 0.2.0 package to pass the installed-provider smoke.
- Docker integration modules collect under pytest 9; real `sbatch` and `srun`
  suites exercise the package against the inherited Prefect Submitit container.
- Submitit result/log directories are unique per router invocation, preventing
  stale envelopes when a recreated scheduler reuses numeric job IDs.
