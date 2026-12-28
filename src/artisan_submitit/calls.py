"""Capture trusted core calls without transporting controller-hydrated artifacts."""

from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from artisan.orchestration.runner_api import (
    AdmittedAssignment,
    AssignmentDispatch,
    AssignmentReplyContext,
    InertWorkerCall,
    SealedDelivery,
    WorkerExecutionContext,
    execute_staged_assignment,
    overlay_package_versions,
    serialize_worker_call,
    strip_isolated_called_operations,
)

from artisan_submitit.control import CallRecord, PackRequest, write_once
from artisan_submitit.gpu import GPUProbeSpec
from artisan_submitit.launcher import ALLOCATION_VARIABLES, PRELUDE_SHA256
from artisan_submitit.software import SlurmSoftware


def capture_pack(
    assignments: Sequence[AdmittedAssignment],
    software: SlurmSoftware,
    dispatch: AssignmentDispatch,
    directory: Path,
) -> PackRequest:
    """Capture the closed entrypoint and exact admission before scheduler submit."""
    if dispatch.application_modules != software.application_modules:
        msg = "Application selection differs from resolved scheduler software"
        raise ValueError(msg)
    calls = []
    for index, admitted in enumerate(assignments):
        arguments = _worker_arguments(admitted, software, dispatch)
        call = serialize_worker_call(
            execute_assignment_call,
            compatibility=software.compatibility,
            application_modules=software.application_modules,
            args=(*arguments, directory.name, index),
            overlay_packages=overlay_package_versions(software.local.worker),
        )
        sensitive = tuple(dispatch.runtime_env.values())
        context = AssignmentReplyContext(
            attempt=admitted.attempt,
            payload_sha256=call.header.payload_sha256,
            sensitive_values=sensitive,
        )
        inert = InertWorkerCall(
            call.header, call.payload, context.model_dump_json().encode()
        )
        write_once(directory / f"call-{index}.bin", inert.payload)
        calls.append(
            CallRecord(
                index=index,
                header=inert.header,
                reply_context=inert.reply_context.decode(),
            )
        )
    request = PackRequest(
        pack_id=directory.name,
        prelude_sha256=PRELUDE_SHA256,
        profile=software.local.worker_profile.to_json().decode(),
        calls=tuple(calls),
        gpu=software.gpu,
        working_root=dispatch.working_root,
        runtime_env=dict(dispatch.runtime_env),
        preserve_working=dispatch.preserve_working,
    )
    write_once(directory / "pack.json", request.model_dump_json().encode())
    return request


def _worker_arguments(
    admitted: AdmittedAssignment, software: SlurmSoftware, dispatch: AssignmentDispatch
) -> tuple[AdmittedAssignment, SlurmSoftware, WorkerExecutionContext]:
    """Send only what this unit's worker may read; only a curator gets the store."""
    plan = strip_isolated_called_operations(
        admitted.plan, software.local.called_operations
    )
    return (
        replace(admitted, plan=plan),
        software,
        WorkerExecutionContext.from_dispatch(admitted, dispatch),
    )


def _working_root(root: Path, pack_id: str, index: int) -> Path:
    entry = os.environ["ARTISAN_SUBMITIT_ENTRY_ID"]
    if uuid.UUID(hex=entry).hex != entry:
        msg = "Provider entry identity is invalid"
        raise ValueError(msg)
    return root / pack_id / entry / f"unit-{index}"


def execute_assignment_call(
    admitted: AdmittedAssignment,
    software: SlurmSoftware,
    context: WorkerExecutionContext,
    pack_id: str,
    index: int,
) -> SealedDelivery:
    return execute_staged_assignment(
        admitted,
        software,
        _allocated(context),
        working_root=_working_root(context.working_root, pack_id, index),
    )


def _allocated(context: WorkerExecutionContext) -> WorkerExecutionContext:
    values: dict[str, str] = {
        key: os.environ[key] for key in ALLOCATION_VARIABLES if key in os.environ
    }
    return replace(
        context,
        runtime_env={**context.runtime_env, **values},
        public_runtime_env=(*context.public_runtime_env, *values),
    )


@dataclass(frozen=True)
class ProbeDispatch:
    """Only scratch is needed for fixed qualification; no store is invented."""

    working_root: Path

    @property
    def runtime_env(self) -> dict[str, str]:
        return {}


type PackDispatch = AssignmentDispatch | ProbeDispatch


def capture_probe(
    probe: GPUProbeSpec,
    software: SlurmSoftware,
    dispatch: ProbeDispatch,
    directory: Path,
) -> PackRequest:
    request = PackRequest(
        pack_id=directory.name,
        prelude_sha256=PRELUDE_SHA256,
        profile=software.local.worker_profile.to_json().decode(),
        calls=(),
        probe=probe,
        working_root=dispatch.working_root,
        runtime_env={},
    )
    write_once(directory / "pack.json", request.model_dump_json().encode())
    return request
