"""Qualify GPU unit cancellation and typed transport injections with real admissions."""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path

from artisan.orchestration import CancellationStatus, PipelineManager, StepStatus
from artisan.orchestration.engine.current_outputs import read_current_step_outputs
from artisan.orchestration.runner_api import OwnershipState
from artisan.schemas import MetricArtifact
from slurm_qualification_app import CommandGPUIncrement


def qualify(
    pipeline: PipelineManager,
    marker: Path,
    *,
    manifest: Path,
    literal: str,
    selected: str,
) -> dict[str, object]:
    """Cancel one unit and accept only its sibling's output."""
    # Core has no public option for values injected into a worker's environment.
    pipeline._dispatch = replace(
        pipeline._dispatch,
        runtime_env={
            "QUALIFICATION_LITERAL": literal,
            "QUALIFICATION_SELECTED": selected,
        },
    )
    pending = pipeline.submit(
        CommandGPUIncrement,
        inputs={
            "source": [
                MetricArtifact.draft({"value": value}, f"input-{value}.json").finalize()
                for value in (1, 2)
            ]
        },
        params={"manifest": str(manifest), "hold": 120, "marker": str(marker)},
        runner_resources={
            "cpus": 1,
            "memory_gb": 2,
            "gpus": 1,
            "time_limit": "00:05:00",
        },
        batch_strategy={
            "artifacts_per_unit": 1,
            "units_per_worker": 2,
            "max_workers": 1,
        },
    )
    deadline = time.monotonic() + 180
    # The tool creates the marker before its JSON write finishes.
    while True:
        assert time.monotonic() < deadline, "First GPU tool did not start"
        try:
            pids = json.loads(marker.read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(0.05)
            continue
        break
    assert set(pids) == {"parent", "child"}
    for pid in pids.values():
        assert Path(f"/proc/{pid}").is_dir()
        assert os.readlink(f"/proc/{pid}/ns/pid") == os.readlink("/proc/self/ns/pid")
    first, second = pending.dispatched_attempts()
    assert pipeline.cancel_unit(first).status in {
        CancellationStatus.REQUESTED,
        CancellationStatus.CONFIRMED,
    }
    result = pending.result(timeout=120)
    assert result.status == StepStatus.PARTIAL, result.error
    assert result.succeeded_count == result.failed_count == 1
    assert pipeline.ownership_state() == OwnershipState.CLOSED
    assert all(not Path(f"/proc/{pid}").exists() for pid in pids.values())
    assert result.step_run_id is not None
    (role,) = read_current_step_outputs(pipeline._committer, result.step_run_id)
    (output,) = role.occurrences
    artifact = output.artifact
    assert isinstance(artifact, MetricArtifact)
    values = artifact.values
    assert values["input_value"] == 2
    assert values["output"] == 42
    assert values["literal"] == literal
    assert values["selected"] == selected
    assert values["activation"] == "prepared-native-gpu"
    assert values["preprocess_pid"] == values["postprocess_pid"]
    assert values["tool_pid"] != values["preprocess_pid"]
    assert values["device_count"] == 1
    assert values["cuda_visible_devices"].startswith("GPU-")
    return {
        "terminal": result.model_dump(mode="json"),
        "cancelled": first.model_dump(mode="json"),
        "survivor": second.model_dump(mode="json"),
        "kernel": values,
        "cancelled_pids": pids,
        "ownership": pipeline.ownership_state().value,
    }
