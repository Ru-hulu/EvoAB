"""A selectable robot backend and its episode service identity."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RobotBackend:
    robot: str
    backend: str
    integration: str
    module: str
    physical: bool

    def check_identity(self, info) -> None:
        metadata = info.environment.metadata
        if info.integration != self.integration or metadata.get("physical_hardware") is not self.physical:
            raise ValueError(f"Expected {self.robot}/{self.backend}, received {info.integration} "
                             f"with physical_hardware={metadata.get('physical_hardware')!r}")
        from evoab.envs.protocol.contracts import INSTRUCTION_AWARE_FINISH
        if not info.episode_instance_id or INSTRUCTION_AWARE_FINISH not in info.capabilities:
            raise ValueError("Restart the robot episode service with this EvoAB version "
                             "for instance checks and instruction-aware finish")
