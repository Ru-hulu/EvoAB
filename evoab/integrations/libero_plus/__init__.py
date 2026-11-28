"""LIBERO-Plus through the shared Direct and Hybrid tools."""

from evoab.integrations.libero import LiberoOptions, add_cli_args


def get_integration_spec():
    from evoab.integrations.simulation import build_simulation_spec
    from evoab.integrations.libero.action_binding import create_binding

    spec = build_simulation_spec("libero_plus", binding_factory=create_binding)
    spec.add_cli_args = add_cli_args
    spec.config_model = LiberoOptions
    spec.deployment_module = "evoab.integrations.libero_plus.deployment"
    return spec
