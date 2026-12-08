"""Robot targets available to the CLI, SDK and Studio."""

from evoab.embody.backend import RobotBackend
from evoab.embody.openarm import GAZEBO
from evoab.embody.r1_lite import BACKENDS
from evoab.embody.zerith_h1 import MUJOCO as ZERITH_H1_MUJOCO

ROBOT_BACKENDS = {entry.integration: entry for entry in (*BACKENDS, GAZEBO, ZERITH_H1_MUJOCO)}


def robot_backend(robot: str, backend: str | None) -> RobotBackend:
    for entry in ROBOT_BACKENDS.values():
        if (entry.robot, entry.backend) == (robot, backend):
            return entry
    raise ValueError(f"Unknown robot/backend {robot}/{backend}. See evoab robots list")
