"""RoboTwin 2.0 with the shared Direct dual-arm gripper tools."""


def get_integration_spec():
    from evoab.integrations.simulation import build_simulation_spec
    from evoab.integrations.robotwin.action_binding import create_binding

    spec = build_simulation_spec("robotwin", binding_factory=create_binding)
    spec.deployment_module = "evoab.integrations.robotwin.deployment"
    return spec
