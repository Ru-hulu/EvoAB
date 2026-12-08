"""Structured readers for saved results and trajectory artifacts."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterator

from evoab.records.artifacts.trajectory import TRAJECTORY, read_run_records
from evoab.records.artifacts.usage import collect_run_accounting


@dataclass(frozen=True)
class RunResult:
    """Finalized episode result, including persistence failures independently of success."""

    session_dir: Path
    record: dict[str, Any]
    exit_code: int

    @property
    def task_success(self) -> bool | None:
        return self.record["task_success"]

    @property
    def agent_finished(self) -> bool:
        return self.record["agent_finished"]

    @property
    def accepted(self) -> bool:
        return self.record["accepted"]

    @property
    def retryable(self) -> bool:
        return self.record["retryable"]

    @property
    def failure_category(self) -> str | None:
        return self.record["failure_category"]

    @property
    def storage_errors(self) -> dict[str, str]:
        return dict(self.record.get("storage_errors", {}))

    @property
    def usage(self) -> dict[str, int]:
        return collect_run_accounting(self.session_dir)["usage"]

    @property
    def usage_by_model(self) -> dict[str, dict[str, int]]:
        return collect_run_accounting(self.session_dir)["usage_by_model"]

    @property
    def timing(self) -> dict[str, Any]:
        raw = self.record.get("timing")
        return dict(raw) if isinstance(raw, dict) else {}


@dataclass(frozen=True)
class RunRecord:
    """Read a completed run without loading agents or connecting to an environment."""

    session_dir: Path

    @classmethod
    def open(cls, directory: str | Path) -> RunRecord:
        path = Path(directory).expanduser().resolve()
        record = cls(path)
        _ = record.result
        return record

    @property
    def result(self) -> dict[str, Any]:
        record = read_run_records(self.session_dir).result
        if record is None:
            raise FileNotFoundError(f"No finalized run record in {self.session_dir}")
        return record

    def events(self) -> Iterator[dict[str, Any]]:
        with (self.session_dir / TRAJECTORY).open(encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n") and line.strip():
                    yield json.loads(line)

    def artifact(self, relative_path: str) -> Path:
        path = (self.session_dir / relative_path).resolve()
        if not path.is_relative_to(self.session_dir):
            raise ValueError("Artifact path must remain inside the run directory")
        return path
