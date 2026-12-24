# Queue-based SLURM execution

Use `SlurmRunner` when each worker pack needs a scheduler allocation. Follow the
[complete preparation example](../README.md#prepare-and-run) first. The selected
environment must contain the installed application, core, provider and pinned
Submitit packages. Execution never installs missing software.

```python
# Continue with the prepared runner and pipeline from the README.
step = pipeline.run(
    DataTransformer,
    inputs={"dataset": generated.output("datasets")},
    step_runner=runner,
    runner_resources={"cpus": 4, "memory_gb": 16, "gpus": 0, "time_limit": "02:00:00"},
    batch_strategy={"artifacts_per_unit": 4, "units_per_worker": 2, "max_workers": 8},
)
assert step.status == StepStatus.SUCCEEDED, step.error
```

Each pack is one `AutoExecutor.submit`, one node and one task. The provider uses
Submitit's Slurm executor explicitly. `max_workers` bounds concurrent packs;
there are no arrays, scheduler-sized waves or `MaxArraySize` lookups.

Use `slurm_partition` for the default partition. The `parameters` mapping accepts
`slurm_partition`, `slurm_account`, `slurm_qos`, `slurm_constraint`,
`slurm_comment`, `slurm_nodelist` and checked `srun_args`. Step-local values may
use `RunnerResources.extra`. Resource/topology/bootstrap overrides and array
settings are rejected; `slurm_gres` cannot override the typed GPU count.

GPU work requires `parameters={'slurm_nodelist': 'node-name'}` with one concrete
node, not a range or an assumed homogeneous partition. A scheduled probe measures
the current driver/launcher software before cache lookup. A probe failure retains
its owner and cannot authorize scientific admission. UUIDs belong to the fresh
allocation, not reusable software identity. Native/Pixi execution and prepared
Apptainer SIF tools use this same allocation check. For SIF tools, the probe also
checks prepared image metadata, launcher configuration and the GPU libraries
selected for injection. Worker entry repeats these checks before loading
scientific calls.
Leave the controller runtime's `gpu_devices` unset so only the fresh allocation
supplies devices. Docker GPU tools remain rejected. Qualify actual SIF mounts
and device visibility on your site before relying on this runtime combination.

## Configured calls

Pass the same `called_operations` mapping to `runner.prepare` and to the pipeline
step. A called operation runs inside the parent's job: in the worker process when it
uses the worker environment, and otherwise in a separate process on the same node.
It never submits another job.

```python
# Continue with the prepared runner and pipeline from the README.
from artisan.execution import CalledOperation
from artisan.operations.examples import ConfiguredGenerator

selected = {"generator": CalledOperation(DataGenerator, {"count": 1})}
runner.prepare(ConfiguredGenerator, called_operations=selected)
step = pipeline.run(ConfiguredGenerator, called_operations=selected)
assert step.status == StepStatus.SUCCEEDED, step.error
```

Called operations that request GPUs are rejected, even when the parent step has GPUs.
Artisan selects their devices where the pipeline runs, which is not the compute node.
Request CPU and memory for the calls on the parent step.

## External files

Give the runner prepared installations with `external_files`, keyed by artifact ID, as
for Artisan's `LocalRunner`. The installation must be mounted at the same absolute
path on the compute nodes. The job reads it in place and does not copy it.

## Shared cache and file locks

The cache holds two kinds of directory. `deps/` has installed dependencies, which
environments with the same locked dependencies share. `targets/` has a small Python
layer for each version of your local packages. After a code change, `prepare` builds
only the layer.

`prepare` and `prepare_curator` then remove environments that nothing has used for
14 days, including those that other projects prepared in the same cache. A process
that uses an environment holds a shared `flock` on it, and cleanup skips a locked
environment. The controller holds the lock while a job waits in the queue. On the
compute node, the job's bootstrap and worker processes hold it until they exit.

This protection needs a filesystem where `flock` works between nodes. Some mounts
keep these locks on one node, for example Lustre with `localflock` or NFS with
`local_lock=flock` or `nolock`. A cleanup on another node cannot see a lock on such
a mount. Test the cache directory with two nodes:

```bash
touch /shared/artisan/prepared/flock-test
srun --nodes=1 flock --shared /shared/artisan/prepared/flock-test sleep 60 &
# Once the job runs, this must fail from a different node:
flock --exclusive --nonblock /shared/artisan/prepared/flock-test true
```

If the last command succeeds while the job runs, call `prepare` only when no jobs
use the cache, or give each project its own cache. If `flock` reports an error, the
filesystem does not support it and workers cannot start from that cache.

## Failure evidence

`inspect_failures` reports the error and traceback of a SLURM unit whose operation
failed, and its `log` column contains the unit's log with any tool output. Command
records are kept too. A unit that is cancelled, or whose worker process or job dies,
has an error but no log.

Artisan redacts the values of environment variables passed to a unit, and these include
SLURM's own, such as the rank and task count. A short value such as `0` or `1` is replaced
wherever it appears, so some digits in paths and line numbers read `<redacted>`.

## Ownership evidence

The provider binds the exact Submitit payload digest before `sbatch`; bootstrap
verifies it before SDK deserialization. The worker checks prepared target
availability and Python/package compatibility without auditing every installed
file. The scheduler's initial shell is a trusted site boundary; the fixed prelude
removes loader and startup injections before the prepared Python starts.

Cancellation targets only retained numeric job identities. Unit replies and
whole-worker closure are separate facts. A valid early receipt does not prove a
later worker closed. Cleanup uses one absolute deadline for command draining,
worker termination and scheduler cancellation. Missing, malformed or late
closure evidence remains `UNKNOWN` and blocks current retry/resume.

Queued non-start proof requires exact fresh accounting evidence; a `CANCELLED`
state alone is insufficient. Provider redelivery creates a fresh entry and
scratch directory. Success of that entry never proves a previous unresolved
entry closed.
