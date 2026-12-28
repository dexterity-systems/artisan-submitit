"""The provider reuses qualified local resolution and explicit application roots."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from artisan.execution import CalledOperation
from artisan.operations.curator import Merge
from artisan.operations.examples import ConfiguredGenerator, DataGenerator
from artisan.orchestration.runner_api import (
    CuratorRunner,
    Definition,
    LocalRunner,
    PreparedLocalBindings,
    RunnerResources,
    compile_definition,
    merge_runner_resources,
)

from artisan_submitit.runner import _validate_parameters
from artisan_submitit.slurm import SlurmRunner
from artisan_submitit.srun import SlurmIntraRunner


def _runner() -> SlurmRunner:
    runner = object.__new__(SlurmRunner)
    object.__setattr__(runner, "parameters", {})
    object.__setattr__(runner, "scheduler_bin", Path("/usr/bin"))
    return runner


@pytest.mark.parametrize("definition", [DataGenerator, Merge])
def test_resolution_preserves_measured_application_selection(
    monkeypatch: pytest.MonkeyPatch, definition: Definition
) -> None:
    local = Mock(spec=PreparedLocalBindings)
    local.worker_is_observed = False
    local.native_gpu = None
    local.application_modules = ("example_application",)
    resolve = Mock(return_value=local)
    monkeypatch.setattr(LocalRunner, "resolve", resolve)
    scheduler = Mock()
    monkeypatch.setattr(
        "artisan_submitit.runner.SchedulerSoftware.capture", lambda *_args: scheduler
    )
    plan = compile_definition(definition, allow_curator=True)
    resources = RunnerResources(cpus=2, memory_gb=3, gpus=0)
    software = _runner().resolve(
        plan, resources, application_modules=local.application_modules
    )
    assert resolve.call_args.args == (plan, resources)
    assert resolve.call_args.kwargs == {
        "application_modules": local.application_modules
    }
    assert software.local is local
    assert software.scheduler is scheduler
    assert software.application_modules == local.application_modules
    assert software.resources == resources


@pytest.mark.parametrize(
    "key",
    [
        "max_array_size",
        "slurm_array_parallelism",
        "slurm_python",
        "slurm_setup",
        "nodes",
        "cpus_per_task",
    ],
)
def test_owned_scheduler_options_reject_explicitly(key: str) -> None:
    with pytest.raises(ValueError, match=r"owned|Unsupported"):
        _validate_parameters({key: 2})


def test_capture_rejects_application_mismatch_before_serialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from artisan_submitit.calls import capture_pack

    serialize = Mock()
    monkeypatch.setattr("artisan_submitit.calls.serialize_worker_call", serialize)
    with pytest.raises(ValueError, match="Application selection"):
        capture_pack(
            (),
            SimpleNamespace(application_modules=("measured",)),
            SimpleNamespace(application_modules=("other",)),
            tmp_path,
        )
    serialize.assert_not_called()


@pytest.mark.parametrize("definition", [DataGenerator, Merge])
@pytest.mark.parametrize("override", [None, RunnerResources(memory_gb=96)])
def test_preparation_keeps_authored_defaults_without_login_node_gpu_selection(
    monkeypatch: pytest.MonkeyPatch,
    definition: Definition,
    override: RunnerResources | None,
) -> None:
    prepare = Mock()
    monkeypatch.setattr(LocalRunner, "prepare", prepare)
    before = None if override is None else override.model_dump()
    _runner().prepare(
        definition,
        runner_resources=override,
        application_modules=("example_application",),
    )
    defaults = RunnerResources(
        cpus=8,
        memory_gb=64,
        gpus=2,
        time_limit="02:00:00",
        extra={"slurm_partition": "gpu"},
    )
    effective = merge_runner_resources(
        defaults, prepare.call_args.kwargs["runner_resources"]
    )
    assert effective == RunnerResources(
        cpus=8,
        memory_gb=64 if override is None else 96,
        gpus=0,
        time_limit="02:00:00",
        extra={},
    )
    assert prepare.call_args.args == (definition,)
    assert prepare.call_args.kwargs["application_modules"] == ("example_application",)
    assert (None if override is None else override.model_dump()) == before
    assert defaults.gpus == 2
    assert defaults.extra == {"slurm_partition": "gpu"}


@pytest.mark.parametrize("definition", [DataGenerator, Merge])
@pytest.mark.parametrize("step_extra", [False, True])
def test_cpu_intra_dispatch_preserves_declared_node_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    definition: Definition,
    step_extra: bool,
) -> None:
    runner = object.__new__(SlurmIntraRunner)
    selection = {"slurm_nodelist": "selected-node"}
    object.__setattr__(runner, "parameters", {} if step_extra else selection)
    object.__setattr__(runner, "scheduler_bin", Path("/usr/bin"))
    object.__setattr__(runner, "log_folder", tmp_path)
    local = Mock(spec=PreparedLocalBindings)
    local.worker_is_observed = False
    local.native_gpu = None
    monkeypatch.setattr(LocalRunner, "resolve", Mock(return_value=local))
    capture = Mock()
    monkeypatch.setattr("artisan_submitit.runner.SchedulerSoftware.capture", capture)
    resources = RunnerResources(gpus=0, extra=selection if step_extra else {})
    software = runner.resolve(
        compile_definition(definition, allow_curator=True), resources
    )
    owner = Mock()
    monkeypatch.setattr("artisan_submitit.srun._SrunPack", owner)
    monkeypatch.setenv("SLURM_JOB_ID", "41")

    runner.create_owner((), software, Mock())

    assert owner.call_args.args[-1] == ["--nodelist=selected-node"]
    assert runner.parameters == ({} if step_extra else selection)
    assert software.resources == resources


@pytest.mark.parametrize("definition", [DataGenerator, Merge])
def test_gpu_intra_preparation_keeps_node_selection_without_probing(
    monkeypatch: pytest.MonkeyPatch, definition: Definition
) -> None:
    runner = object.__new__(SlurmIntraRunner)
    object.__setattr__(runner, "parameters", {"slurm_nodelist": "gpu-node"})
    object.__setattr__(runner, "scheduler_bin", Path("/usr/bin"))
    local = Mock(spec=PreparedLocalBindings)
    local.worker_is_observed = False
    local.native_gpu = None
    monkeypatch.setattr(LocalRunner, "resolve", Mock(return_value=local))
    monkeypatch.setattr("artisan_submitit.runner.SchedulerSoftware.capture", Mock())
    probe = Mock()
    monkeypatch.setattr(SlurmIntraRunner, "_measure_gpu", probe)

    def prepare(
        self: SlurmIntraRunner, subject: Definition, **options: RunnerResources
    ) -> None:
        plan = compile_definition(subject, allow_curator=True)
        self.resolve(plan, options["runner_resources"])

    monkeypatch.setattr(LocalRunner, "prepare", prepare)
    runner.prepare(definition, runner_resources=RunnerResources(gpus=2))

    probe.assert_not_called()
    assert runner.parameters == {"slurm_nodelist": "gpu-node"}


@pytest.mark.parametrize("kind", [SlurmRunner, SlurmIntraRunner])
def test_runners_declare_curator_support(
    kind: type[SlurmRunner | SlurmIntraRunner],
) -> None:
    assert isinstance(object.__new__(kind), CuratorRunner)


def test_preparation_forwards_called_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare = Mock()
    monkeypatch.setattr(LocalRunner, "prepare", prepare)
    selected = {"generator": CalledOperation(DataGenerator, {"count": 1})}

    _runner().prepare(ConfiguredGenerator, called_operations=selected)

    assert prepare.call_args.kwargs["called_operations"] == selected


class _GPUGenerator(DataGenerator):
    """A generator that asks for its own GPU."""

    name = "gpu_generator"
    runner_resources: RunnerResources = RunnerResources(gpus=1)


@pytest.mark.parametrize("method", ["prepare", "resolve"])
def test_called_operation_gpu_rejects_before_local_selection(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    local = Mock()
    monkeypatch.setattr(LocalRunner, method, local)
    selected = {"generator": CalledOperation(_GPUGenerator, {"count": 1})}
    runner = _runner()
    plan = compile_definition(ConfiguredGenerator, called_operations=selected)
    call = (
        partial(runner.prepare, ConfiguredGenerator, called_operations=selected)
        if method == "prepare"
        else partial(runner.resolve, plan, RunnerResources(gpus=1))
    )
    with pytest.raises(ValueError, match="GPUs to called operation 'generator'"):
        call()
    local.assert_not_called()
