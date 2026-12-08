"""OpenArm 2.0 Gazebo reach episodes."""

from evoab.embody.backend import RobotBackend

GAZEBO = RobotBackend("openarm", "gazebo", "openarm_gazebo", __name__, False)


def reach_instruction(side: str) -> str:
    return (f"Measure the starting pose of the {side} wrist. Raise it by 4 cm along "
            "arm_origin +Z while keeping its orientation. Verify and report the measured "
            "lift. The target tolerances are 5 mm and 0.05 rad.")


def get_integration_spec():
    from evoab.envs.simulation import build_simulation_spec

    spec = build_simulation_spec(GAZEBO.integration)
    spec.deployment_module = __name__ + ".deployment"
    return spec
