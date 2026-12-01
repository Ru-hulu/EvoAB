"""Path-only verification requests and completion receipts."""
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict
from evoab.records.artifacts.trajectory import TRAJECTORY


class VerificationJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: UUID
    trajectory_path: Path

    @classmethod
    def for_session(cls, directory: Path, request_id: UUID) -> "VerificationJob":
        directory = directory.resolve()
        return cls(request_id=request_id, trajectory_path=directory / TRAJECTORY)


class Completion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: UUID
    status: Literal["completed"]
