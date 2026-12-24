"""Cancel one of two units that share a scheduler worker and keep its sibling."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from artisan.orchestration import CancellationStatus, PipelineManager, StepStatus
from artisan.orchestration.engine.current_outputs import read_current_step_outputs
from artisan.orchestration.runner_api import OwnershipState
from artisan.schemas import MetricArtifact
from slurm_qualification_app import PackedWait


def qualify(pipeline: PipelineManager, marker: Path) -> dict[str, object]:
    """Cancel the waiting first unit and accept only the second unit's output."""
    pending = pipeline.submit(
        PackedWait,
        inputs={
            "source": [
                MetricArtifact.draft({"value": value}, f"input-{value}.json").finalize()
                for value in (0, 1)
            ]
        },
        params={"marker_root": str(marker), "duration": 120},
        runner_resources={"cpus": 1, "memory_gb": 1, "time_limit": "00:05:00"},
        batch_strategy={
            "artifacts_per_unit": 1,
            "units_per_worker": 2,
            "max_workers": 1,
        },
    )
    deadline = time.monotonic() + 90
    while not (marker / "0/heartbeat").exists():
        assert time.monotonic() < deadline, "First unit did not enter authored work"
        time.sleep(0.05)
    first, second = pending.dispatched_attempts()
    assert pipeline.cancel_unit(first).status in {
        CancellationStatus.REQUESTED,
        CancellationStatus.CONFIRMED,
    }
    result = pending.result(timeout=120)
    assert result.status == StepStatus.PARTIAL, result.error
    assert result.succeeded_count == result.failed_count == 1
    assert pipeline.cancel_unit(second).status == CancellationStatus.REJECTED
    assert pipeline.ownership_state() == OwnershipState.CLOSED
    assert result.step_run_id is not None
    (role,) = read_current_step_outputs(pipeline._committer, result.step_run_id)
    (output,) = role.occurrences
    assert isinstance(output.artifact, MetricArtifact)
    assert output.artifact.values["value"] == 2
    return {
        "terminal": result.model_dump(mode="json"),
        "cancelled": first.model_dump(mode="json"),
        "survivor": second.model_dump(mode="json"),
        "ownership": pipeline.ownership_state().value,
    }


def main() -> None:
    from artisan.schemas import Environment

    from artisan_submitit import SlurmIntraRunner, SlurmRunner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("sbatch", "srun"), required=True)
    parser.add_argument("--partition", default="cpu")
    parser.add_argument("--pixi", type=Path, default=Path.home() / ".pixi/bin/pixi")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    kind = SlurmRunner if args.mode == "sbatch" else SlurmIntraRunner
    options = {"slurm_partition": args.partition} if args.mode == "sbatch" else {}
    runner = kind(
        environment=Environment.from_pixi(args.manifest.resolve(), name="worker"),
        cache_root=args.cache_root.resolve(),
        pixi=args.pixi.resolve(),
        log_folder=root / "scheduler",
        **options,
    )
    with PipelineManager.create(
        "unit-cancel",
        str(root / "delta"),
        str(root / "staging"),
        working_root=str(root / "working"),
        default_step_runner=runner,
        application_modules=("slurm_qualification_app",),
    ) as pipeline:
        receipt = qualify(pipeline, root / "markers")
    (root / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
