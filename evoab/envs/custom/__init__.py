"""User-defined benchmarks: a Gym-style environment described by a manifest.

Existing manifests keep running; Studio and the CLI no longer register new ones.
The environment is ``make(task_id, seed)`` returning a Gym-style env; see
``examples/benchmarks/libero_gym.py`` for a wrapper and ``manifest.py`` for the format.
"""


def get_integration_spec():
    from evoab.envs.composition import ToolModule
    from evoab.envs.simulation import build_simulation_spec
    from evoab.tools.rl_sop.provider import NAME, TrainingOptions, TrainingTools

    spec = build_simulation_spec("custom")
    spec.deployment_module = "evoab.envs.custom.deployment"
    spec.tool_modules = (*spec.tool_modules, ToolModule("rl_sop",
        lambda session, selection: TrainingTools(selection.options, session.context.session_dir / "training"),
        tools=(NAME,), options=TrainingOptions, label="RoboDojo policy training",
        description="Submit a prepared RoboDojo curriculum for background training and evaluation."))
    return spec
