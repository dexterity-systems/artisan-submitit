"""Build prepared worker installations on disk without Pixi or SLURM."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

from artisan.orchestration.runner_api import (
    PreparedLocalBindings,
    PreparedNativeEnvironment,
    RunnerResources,
)

from artisan_submitit.software import SchedulerSoftware, SlurmSoftware

BOOTSTRAP = Path("lib/python3.12/site-packages/artisan_submitit/bootstrap.py")


def install_worker(root: Path, *, layered: bool) -> PreparedNativeEnvironment:
    """Create the interpreters of a dependency prefix and optional local-code layer.

    The layer's interpreter is a symlink into the prefix, as in a virtual environment.
    """
    prefix = root / "worker"
    interpreter = prefix / "bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.touch(mode=0o755)
    code = None
    if layered:
        code = root / "code"
        (code / "bin").mkdir(parents=True)
        (code / "bin/python").symlink_to(interpreter)
    # Only the presence of local wheels matters to executable lookup.
    return PreparedNativeEnvironment.model_construct(
        prefix=prefix, code=code, wheels=(object(),) if layered else ()
    )


def install_bootstrap(root: Path) -> Path:
    """Install a placeholder provider bootstrap in one environment root."""
    script = root / BOOTSTRAP
    script.parent.mkdir(parents=True)
    script.write_text("# installed provider bootstrap\n")
    return script


def slurm_software(
    worker: PreparedNativeEnvironment,
    *,
    scheduler: object,
    resources: RunnerResources | None = None,
) -> SlurmSoftware:
    """Bind real provider software to an on-disk worker."""
    local = SimpleNamespace(
        worker_is_observed=False,
        native_gpu=None,
        worker=worker,
        system_env=Path("/usr/bin/env"),
        compatibility=SimpleNamespace(
            python_version="3.12.12",
            packages=(SimpleNamespace(name="artisan-submitit"),),
        ),
    )
    return SlurmSoftware(
        cast(PreparedLocalBindings, local),
        cast(SchedulerSoftware, scheduler),
        (resources or RunnerResources()).model_dump_json(),
    )
