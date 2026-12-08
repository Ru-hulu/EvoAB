"""Original LIBERO with shared motion and policy tools."""
from evoab.envs.gripper import GripperOptions, add_gripper_cli_args


class LiberoOptions(GripperOptions):
    init_state_index: int = 0


def add_cli_args(parser):
    add_gripper_cli_args(parser)
    parser.add_argument("--init-state-index", type=int, default=0,
                        help="Index in the task's official list of initial states (default: 0)")


def get_integration_spec():
    from evoab.envs.simulation import build_simulation_spec
    from .action_binding import create_binding

    spec = build_simulation_spec("libero", binding_factory=create_binding)
    spec.add_cli_args = add_cli_args
    spec.config_model = LiberoOptions
    spec.deployment_module = "evoab.envs.libero.deployment"
    spec.suites = suites()
    return spec


def suites():
    from evoab.envs.base import Suite
    from .family import SUITE_SUMMARIES
    return tuple(Suite(name, summary) for name, summary in SUITE_SUMMARIES.items())
