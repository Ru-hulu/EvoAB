"""Zerith H1 simulation integration; native libraries live on the service host."""

from evoab.embody.backend import RobotBackend

MUJOCO = RobotBackend("zerith_h1", "mujoco", "zerith_h1_mujoco", __name__, False)


def get_integration_spec():
    from evoab.envs.simulation import build_simulation_spec

    spec = build_simulation_spec(MUJOCO.integration)
    return spec
