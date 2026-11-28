"""Adopt a pinned LIBERO-Plus installation for local episodes."""
import re

from evoab.services.deployment.config import Recipe
from evoab.services.deployment.runtime import check_python, query_python
from .local import episode_plan, refresh_catalog, task_catalog
from .server import BUDGETS, REVISION

empty_catalog_hint = (
    "LIBERO-Plus lists only tasks with the official BDDL under "
    "<native-root>/libero/libero/bddl_files/<suite>/ and the matching initial state under "
    "<native-root>/libero/libero/init_files/<suite>/ (new-object perturbations use "
    "init_files/libero_newobj/<suite>/). Unpack the official assets under libero/libero/assets "
    "and add those files, then rerun the same setup command."
)


def recipe(args):
    return Recipe.load(__package__, "deployment.toml")


def validate(args):
    if args.runtime_profile is not None and args.runtime_profile not in BUDGETS:
        raise ValueError("Unknown LIBERO-Plus suite")
    if args.command == "setup" and not getattr(args, "container", False) and not (args.runtime_python and args.native_root):
        raise ValueError("Adopting LIBERO-Plus requires --runtime-python and --native-root, or --container")


def _state_path(root, suite, name):
    # Mirror the pinned benchmark's perturbation-to-initial-state mapping.
    for marker in ("_language_", "_view_"):
        if marker in name:
            return root / suite / (name.split(marker, 1)[0] + ".pruned_init")
    if "_add_" in name or "_level" in name:
        return root / "libero_newobj" / suite / (name + ".pruned_init")
    if "_light_" in name:
        return root / suite / (name.split("_light_", 1)[0] + ".pruned_init")
    for marker in ("_tb_", "_table_"):
        if marker in name:
            return root / suite / (re.sub(marker + r"\d+", "", name) + ".pruned_init")
    return None


def external_data(args):
    return task_catalog(args, BUDGETS, _state_path, bddl_name=task_bddl_name)


def refresh_external_data(args, runtime):
    """Rescan the installation recorded by setup; an empty result disables its tasks."""
    return refresh_catalog(args, runtime, BUDGETS, _state_path, bddl_name=task_bddl_name)


def task_bddl_name(name):
    # The Plus wrapper decodes the virtual view suffix and loads the base BDDL.
    if "_view_" in name and "_initstate_" in name:
        name = name.split("_view_", 1)[0]
    return f"{name}.bddl"


def verify(runtime):
    # The native interpreter must run this checkout's evoab distribution.
    check_python(runtime.python, environment=runtime.environment)
    code = (
        "import json, sys; from pathlib import Path; from importlib.metadata import version; "
        "from evoab.integrations.simulation import source_root; from evoab.services import hosting; "
        "source_root(Path(sys.argv[1]), sys.argv[2]); "
        "print(json.dumps({'robosuite': version('robosuite'), 'native_revision': sys.argv[2]}))"
    )
    result = query_python(runtime.python, code, runtime.data["native_root"], REVISION,
                          environment=runtime.environment)
    if result["robosuite"] != "1.4.0":
        raise ValueError("LIBERO-Plus requires robosuite 1.4.0")
    return result


def plan(args, runtime, output, run_id):
    index = getattr(args, "init_state_index", 0)
    if index < 0:
        raise ValueError("--init-state-index must be nonnegative")
    actor_enabled = bool(getattr(args, "action_model_url", None))
    if actor_enabled and args.runtime_profile != "libero_object":
        raise ValueError("FLOWER control is available for the LIBERO-Plus Object suite")
    return episode_plan(args, runtime, output, run_id, "libero_plus", 18781,
                        init_state_index=index, extra_args=("--flower",) if actor_enabled else ())
