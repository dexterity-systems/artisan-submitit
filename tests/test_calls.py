"""Workers receive only their own unit's local paths and callable code."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import cloudpickle
import pytest
from artisan.execution import CalledOperation
from artisan.operations.curator import Merge
from artisan.operations.examples import ConfiguredGenerator, DataGenerator
from artisan.orchestration.runner_api import (
    AdmittedAssignment,
    AssignmentDispatch,
    CompiledPlan,
    Definition,
    WorkerExecutionContext,
    compile_definition,
)

from artisan_submitit import calls
from artisan_submitit.software import SlurmSoftware


def _assignment() -> AdmittedAssignment:
    return _admit(
        compile_definition(
            ConfiguredGenerator,
            called_operations={
                "generator": CalledOperation(DataGenerator, {"count": 1})
            },
        )
    )


def _admit(plan: CompiledPlan) -> AdmittedAssignment:
    return AdmittedAssignment(
        plan,
        {
            "attempt": {
                "assignment": {"step_run_id": "a" * 32, "unit_index": 3},
                "attempt": 0,
                "generation": 2,
                "recipe_digest": plan.recipe.digest,
                "software_digest": "c" * 64,
                "input_context_digest": "d" * 32,
            },
            "record_digest": "e" * 32,
        },
    )


def _software(called_operations: tuple[object, ...] = ()) -> SlurmSoftware:
    return cast(
        SlurmSoftware,
        SimpleNamespace(
            local=SimpleNamespace(
                called_operations=called_operations,
                worker=SimpleNamespace(source=SimpleNamespace(packages=()), wheels=()),
                worker_profile=SimpleNamespace(to_json=lambda: b"profile"),
            ),
            gpu=None,
            compatibility="compatibility",
            application_modules=("example",),
        ),
    )


def _dispatch(root: Path) -> AssignmentDispatch:
    # The controller's dispatch holds live callbacks that no worker can receive.
    return AssignmentDispatch(
        admissions_root=root / "admissions",
        files_root=root / "files",
        staging_root=root / "staging",
        working_root=root / "working",
        runtime_env={"SETTING": "value"},
        application_modules=("example",),
        on_dispatch_event=Mock(__reduce__=Mock(side_effect=TypeError("live callback"))),
    )


def test_assignment_call_sends_its_local_paths_instead_of_the_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    admitted = _assignment()
    execute = Mock()
    monkeypatch.setattr(calls, "execute_staged_assignment", execute)
    monkeypatch.setenv("ARTISAN_SUBMITIT_ENTRY_ID", "b" * 32)
    monkeypatch.setenv("SLURM_JOB_ID", "41")

    arguments = calls._worker_arguments(admitted, _software(), _dispatch(tmp_path))
    arguments = cloudpickle.loads(cloudpickle.dumps(arguments))
    calls.execute_assignment_call(*arguments, "e" * 32, 1)

    sent, _software_argument, context = execute.call_args.args
    assert sent.attempt == admitted.attempt
    assert isinstance(context, WorkerExecutionContext)
    assignment_id = admitted.attempt.assignment.assignment_id
    assert context.admission_dir == tmp_path / "admissions" / assignment_id / "2"
    assert context.carriers_root == tmp_path / "files"
    assert context.output_staging_root == tmp_path / "staging"
    assert context.runtime_env["SETTING"] == "value"
    assert context.runtime_env["SLURM_JOB_ID"] == "41"
    assert "SLURM_JOB_ID" in context.public_runtime_env
    assert "SETTING" not in context.public_runtime_env
    assert execute.call_args.kwargs == {
        "working_root": tmp_path / "working" / ("e" * 32) / ("b" * 32) / "unit-1"
    }


def test_assignment_call_omits_code_of_isolated_called_operations(
    tmp_path: Path,
) -> None:
    admitted = _assignment()
    assert admitted.plan.called_operations

    sent, *_rest = calls._worker_arguments(
        admitted, _software(called_operations=()), _dispatch(tmp_path)
    )

    assert sent.plan.called_operations == ()
    assert sent.plan.recipe == admitted.plan.recipe


@pytest.mark.parametrize("definition", [DataGenerator, Merge])
def test_only_a_curator_call_can_reach_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, definition: Definition
) -> None:
    execute = Mock()
    monkeypatch.setattr(calls, "execute_staged_assignment", execute)
    monkeypatch.setenv("ARTISAN_SUBMITIT_ENTRY_ID", "b" * 32)
    monkeypatch.setenv("SLURM_JOB_ID", "41")
    admitted = _admit(compile_definition(definition, allow_curator=True))
    store = tmp_path / "pipeline-store"
    dispatch = replace(_dispatch(tmp_path), store_root=store)

    arguments = calls._worker_arguments(admitted, _software(), dispatch)
    sent = cloudpickle.dumps(arguments)
    calls.execute_assignment_call(*cloudpickle.loads(sent), "e" * 32, 0)

    context = execute.call_args.args[2]
    assert context.store_root == (store if definition is Merge else None)
    assert (store.name.encode() in sent) == (definition is Merge)
    assert context.runtime_env["SLURM_JOB_ID"] == "41"
    assert context.public_runtime_env == ("SLURM_JOB_ID",)
    assert execute.call_args.kwargs == {
        "working_root": tmp_path / "working" / ("e" * 32) / ("b" * 32) / "unit-0"
    }


def test_capture_checks_local_packages_against_the_prepared_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    software = _software()
    versions = Mock(return_value={"example-package": "1.2.3"})
    monkeypatch.setattr(calls, "overlay_package_versions", versions)
    serialize = Mock(side_effect=RuntimeError("captured"))
    monkeypatch.setattr(calls, "serialize_worker_call", serialize)

    with pytest.raises(RuntimeError, match="captured"):
        calls.capture_pack((_assignment(),), software, _dispatch(tmp_path), tmp_path)

    versions.assert_called_once_with(software.local.worker)
    assert serialize.call_args.kwargs["overlay_packages"] == {
        "example-package": "1.2.3"
    }
