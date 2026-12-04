"""Track results whose worker lives outside the episode executor queue."""

from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import Any, Literal


@dataclass(frozen=True)
class JobUpdate:
    status: Literal["running", "succeeded", "timed_out", "failed", "cancelled"]
    detail: dict[str, Any]

    @property
    def terminal(self) -> bool:
        return self.status != "running"


@dataclass(frozen=True)
class BackgroundJob:
    job_id: str
    read: Callable[[], JobUpdate]
    done: Callable[[], bool]
    cancel: Callable[[], None]


class BackgroundJobs:
    def __init__(self) -> None:
        self._lock = Lock()
        self._jobs: dict[str, tuple[str, BackgroundJob]] = {}

    def track(self, tool_name: str, job: BackgroundJob) -> None:
        with self._lock:
            self._jobs[job.job_id] = (tool_name, job)

    def pending(self) -> tuple[tuple[str, BackgroundJob], ...]:
        with self._lock:
            return tuple(self._jobs.values())

    def complete(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)
