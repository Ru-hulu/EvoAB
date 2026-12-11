"""Run records: artifacts, logging and trajectory events."""

import os
from collections.abc import Mapping
from pathlib import Path


def default_runs_root(environ: Mapping[str, str] | None = None) -> Path:
    """Where every command writes and reads runs: ``EVOAB_RUNS_ROOT`` or ``~/evoab-runs``."""
    environment = os.environ if environ is None else environ
    return Path(environment.get("EVOAB_RUNS_ROOT") or Path.home() / "evoab-runs").expanduser()
