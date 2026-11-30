"""LIBERO-PRO through the shared motion and policy tools."""

from evoab.envs.libero import LiberoOptions, add_cli_args


def get_integration_spec():
    from evoab.envs.simulation import build_simulation_spec
    from .action_binding import create_binding

    spec = build_simulation_spec("libero_pro", binding_factory=create_binding)
    spec.add_cli_args = add_cli_args
    spec.config_model = LiberoOptions
    spec.deployment_module = "evoab.envs.libero_pro.deployment"
    spec.suites = suites()
    return spec


#: LIBERO-PRO's perturbation of each base LIBERO suite, by suite-name suffix.
VARIANTS = {"": "", "_env": "changed environment", "_object": "perturbed object attributes",
            "_swap": "swapped object positions", "_task": "modified task", "_lan": "rephrased instruction"}


def suites():
    from evoab.envs.base import Suite
    from evoab.envs.libero.family import BUDGETS, SUITE_SUMMARIES
    return tuple(Suite(base + suffix, SUITE_SUMMARIES[base] + (f"; {change}" if change else ""))
                 for base in BUDGETS for suffix, change in VARIANTS.items())
