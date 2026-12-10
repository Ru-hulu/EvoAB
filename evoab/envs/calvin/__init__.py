"""CALVIN single-task episodes with shared gripper and scene tools."""


def get_integration_spec():
    from evoab.envs.simulation import build_simulation_spec

    spec = build_simulation_spec("calvin")
    spec.deployment_module = "evoab.envs.calvin.deployment"
    return spec
