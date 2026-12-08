"""R1 Lite MuJoCo client integration."""

from evoab.embody.r1_lite import MUJOCO


def get_integration_spec():
    from evoab.envs.simulation import build_simulation_spec

    spec = build_simulation_spec(MUJOCO.integration)
    return spec
