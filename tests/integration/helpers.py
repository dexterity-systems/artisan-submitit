"""Shared assertions for real scheduler tests using installed packages."""

from __future__ import annotations

import fcntl
import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pytest
from artisan.execution import CalledOperation
from artisan.operations.curator import Merge
from artisan.operations.examples import (
    ConfiguredGenerator,
    DataGenerator,
    DataTransformer,
)
from artisan.orchestration import CancellationStatus, PipelineManager, StepStatus
from artisan.orchestration.engine.current_outputs import read_current_step_outputs
from artisan.orchestration.runner_api import LocalWorkerProfile, OwnershipState
from artisan.schemas import Environment

from artisan_submitit import SlurmIntraRunner, SlurmRunner
from artisan_submitit.control import PackRequest

if TYPE_CHECKING:
    from artisan.orchestration._creator_step import CreatorStep
    from artisan.orchestration._curator_step import CuratorStep

APPLICATIONS = ("slurm_qualification_app",)
CALLED_OPERATIONS = {"generator": CalledOperation(DataGenerator, {"count": 1})}
RESOURCES = {"cpus": 1, "memory_gb": 1, "time_limit": "00:05:00"}


def runner(
    root: Path, mode: Literal["sbatch", "srun"]
) -> SlurmRunner | SlurmIntraRunner:
    """Require installed app and canonical profile; prepare only by explicit opt-in."""
    app = importlib.import_module(APPLICATIONS[0])
    assert Path(app.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    manifest = Path(os.environ["ARTISAN_SLURM_MANIFEST"]).resolve()
    cache = Path(os.environ["ARTISAN_SLURM_CACHE"]).resolve()
    options = (
        {"slurm_partition": os.environ.get("SLURM_TEST_PARTITION", "cpu")}
        if mode == "sbatch"
        else {}
    )
    kind = SlurmRunner if mode == "sbatch" else SlurmIntraRunner
    selected = kind(
        environment=Environment.from_pixi(
            manifest, name=os.environ.get("ARTISAN_SLURM_ENVIRONMENT", "worker")
        ),
        cache_root=cache,
        pixi=Path(
            os.environ.get("ARTISAN_SLURM_PIXI", str(Path.home() / ".pixi/bin/pixi"))
        ),
        log_folder=root / "scheduler",
        **options,
    )
    if os.environ.get("ARTISAN_SLURM_PREPARE") == "1":
        for operation in (DataGenerator, DataTransformer):
            selected.prepare(operation, application_modules=APPLICATIONS)
        selected.prepare(
            ConfiguredGenerator,
            called_operations=CALLED_OPERATIONS,
            application_modules=APPLICATIONS,
        )
        for operation in (app.ObservableWait, app.ManagedWait, app.PackedWait):
            selected.prepare(
                operation,
                params={"marker_root": str(root / "prepare-marker"), "duration": 1},
                application_modules=APPLICATIONS,
            )
        selected.prepare_curator(Merge(), application_modules=APPLICATIONS)
    return selected


def pipeline(
    root: Path, selected: SlurmRunner | SlurmIntraRunner, name: str = "scheduler-test"
) -> PipelineManager:
    return PipelineManager.create(
        name,
        str(root / "delta"),
        str(root / "staging"),
        working_root=str(root / "working"),
        default_step_runner=selected,
        application_modules=APPLICATIONS,
    )


def wait_ready(root: Path) -> None:
    """Wait for actual science, not just scheduler admission or bootstrap."""
    deadline = time.monotonic() + 90
    while not (root / "heartbeat").exists():
        assert time.monotonic() < deadline, f"Worker did not start: {root}"
        time.sleep(0.05)


def executions(owner: PipelineManager) -> tuple[CreatorStep | CuratorStep, ...]:
    """Return the manager's submitted steps, which retain their provider handles."""
    return tuple(owner._steps.attempts.values())


def assert_closed(owner: PipelineManager) -> None:
    assert owner.ownership_state() == OwnershipState.CLOSED
    for execution in executions(owner):
        assert all(
            handle.ownership_state() == OwnershipState.CLOSED
            for handle in execution.handles
        )


def configured_calls(root: Path, mode: Literal["sbatch", "srun"]) -> None:
    """Run a selected generator twice inside one scheduled parent worker."""
    with pipeline(root, runner(root, mode)) as owner:
        result = owner.run(
            ConfiguredGenerator,
            called_operations=CALLED_OPERATIONS,
            runner_resources=RESOURCES,
        )
        assert result.status == StepStatus.SUCCEEDED, result.error
        assert result.step_run_id is not None
        (role,) = read_current_step_outputs(owner._committer, result.step_run_id)
        assert len(role.occurrences) == 2
        (handle,) = executions(owner)[-1].handles
        diagnostics = handle.delivery_diagnostics()
        assert diagnostics is not None
        assert diagnostics.outcome == "success"
    assert_closed(owner)


def _lock_holders(path: Path) -> set[int]:
    """Read which processes hold a shared flock on one file of this node."""
    inode = path.stat().st_ino
    return {
        int(fields[4])
        for fields in map(str.split, Path("/proc/locks").read_text().splitlines())
        if fields[1:4] == ["FLOCK", "ADVISORY", "READ"]
        and int(fields[5].rsplit(":", 1)[1]) == inode
    }


def worker_locks_environment(root: Path, mode: Literal["sbatch", "srun"]) -> None:
    """Require the science process itself to keep its environment from cleanup."""
    from slurm_qualification_app import ObservableWait

    marker = root / "marker"
    with pipeline(root, runner(root, mode)) as owner:
        running = owner.submit(
            ObservableWait,
            params={"marker_root": str(marker), "duration": 120},
            runner_resources=RESOURCES,
        )
        try:
            wait_ready(marker)
            worker = json.loads((marker / "ready.json").read_text())["pid"]
            assert worker != os.getpid()
            (pack,) = (root / "scheduler").glob("*/pack.json")
            request = PackRequest.model_validate_json(pack.read_bytes())
            environment = LocalWorkerProfile.from_json(request.profile.encode()).worker
            assert environment.code is not None
            for entry in (environment.workspace, environment.code):
                used = entry.with_name(f".{entry.name}.used")
                assert worker in _lock_holders(used)
                with (
                    used.open("rb") as stream,
                    pytest.raises(BlockingIOError),
                ):
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            marker.mkdir(parents=True, exist_ok=True)
            (marker / "stop").touch()
        result = running.result(timeout=60)
        assert result.status == StepStatus.SUCCEEDED, result.error
    assert_closed(owner)


def cancelled_worker_keeps_sibling(root: Path, mode: Literal["sbatch", "srun"]) -> None:
    """Cancel one managed command while another exact worker remains live."""
    from slurm_qualification_app import ManagedWait

    first_root, second_root = root / "first", root / "second"
    first_marker, second_marker = root / "marker-first", root / "marker-second"
    first = pipeline(first_root, runner(first_root, mode))
    second = pipeline(second_root, runner(second_root, mode))
    with first, second:
        cancelled = first.submit(
            ManagedWait,
            params={"marker_root": str(first_marker), "duration": 120},
            runner_resources=RESOURCES,
        )
        wait_ready(first_marker)
        surviving = second.submit(
            ManagedWait,
            params={"marker_root": str(second_marker), "duration": 120},
            runner_resources=RESOURCES,
        )
        try:
            wait_ready(second_marker)
            first.cancel()
            result = cancelled.result(timeout=35)
            assert result.status == StepStatus.CANCELLED, result.error
            assert result.cancellation_status == CancellationStatus.CONFIRMED
            before = (second_marker / "heartbeat").read_bytes()
            time.sleep(0.15)
            assert (second_marker / "heartbeat").read_bytes() != before
            settled = (first_marker / "heartbeat").read_bytes()
            time.sleep(0.15)
            assert (first_marker / "heartbeat").read_bytes() == settled
        finally:
            second_marker.mkdir(parents=True, exist_ok=True)
            (second_marker / "stop").touch()
        result = surviving.result(timeout=60)
        assert result.status == StepStatus.SUCCEEDED, result.error
    assert_closed(first)
    assert_closed(second)
