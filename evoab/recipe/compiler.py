"""Compile a recipe against one integration into resolved run settings.

The compiler is the only place where a recipe becomes runtime settings. It
checks the roles and their ways of acting, then writes the entry role's settings
onto the run namespace that ``session.py`` assembles. Other roles are compiled too and reached through the
delegation graph.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evoab.recipe.schema import Recipe, Role


@dataclass(frozen=True)
class CompiledRole:
    """One role, checked against an integration and ready to assemble."""

    name: str
    role: Role
    direct: Any | None = None
    prompt_text: str = ""

    @property
    def act(self) -> tuple[str, ...]:
        return tuple(self.role.act)

    @property
    def stateless(self) -> bool:
        return self.role.stateless

    @property
    def emits_chunks(self) -> bool:
        """Action chunks as a tool in an agent session (``action`` next to tools or code)."""
        return "action" in self.role.act and not self.role.stateless


@dataclass(frozen=True)
class CompiledRecipe:
    recipe: Recipe
    roles: dict[str, CompiledRole]
    base_dir: Path | None = None
    user_tools: tuple[Callable, ...] = ()

    @property
    def entry(self) -> CompiledRole:
        return self.roles[self.recipe.loop.entry]


def compile_recipe(recipe: Recipe, spec: Any, *, base_dir: Path | None = None) -> CompiledRecipe:
    """Check a recipe against an integration without opening any service."""
    if recipe.integrations is not None and spec.name not in recipe.integrations:
        raise ValueError(f"method {recipe.id!r} supports {', '.join(recipe.integrations)}, not {spec.name!r}")
    roles = {name: CompiledRole(name, role, _direct_config(role, base_dir) if "action" in role.act else None,
                                _prompt_text(role, base_dir)) for name, role in recipe.roles.items()}
    user_tools = ()
    if recipe.inputs.tools_file:
        if recipe.entry.stateless:
            raise ValueError("inputs.tools_file requires a tool or code role")
        from evoab.tools.user import load_tools, resolve_file
        user_tools = tuple(load_tools(resolve_file(recipe.inputs.tools_file, base_dir)))
    if len({repr(role.direct) for role in roles.values() if role.emits_chunks}) > 1:
        raise ValueError("roles that emit action chunks in an agent session must share one action setting")
    for name, role in roles.items():
        if role.role.initial_observation and not any(module.name == "scene" for module in spec.tool_modules):
            raise ValueError(f"role {name!r}: initial_observation requires scene observations")
        for target in role.role.delegates:
            if not roles[target].stateless and recipe.execution.resource_scheduling == "global-serial":
                raise ValueError(f"role {name!r} delegates to the agent role {target!r}, whose "
                                 "tool calls would wait behind the delegation under global-serial scheduling")
    return CompiledRecipe(recipe, roles, base_dir, user_tools)


def _direct_config(role: Role, base_dir: Path | None):
    from evoab.agent.act.action import prompts
    from evoab.agent.act.action.actions import REPRESENTATIONS
    from evoab.agent.act.action.runner import DirectConfig

    action = role.action
    if action.representation not in REPRESENTATIONS:
        raise ValueError(f"unknown action representation {action.representation!r}; "
                         f"choose from {', '.join(REPRESENTATIONS)}")
    blocks = tuple(action.blocks) if action.blocks is not None else prompts.BLOCKS
    if unknown := sorted(set(blocks) - set(prompts.BLOCKS)):
        raise ValueError(f"unknown direct prompt blocks {unknown}; choose from {list(prompts.BLOCKS)}")
    if not {"robot", "timing"} <= set(blocks):
        raise ValueError("action.blocks must include robot and timing")
    robot = None
    if action.robot_prompt_file:
        robot = _resolve(action.robot_prompt_file, base_dir).read_text(encoding="utf-8")
    # A stateless role has no agent prompt; its method text joins the action prompt instead.
    method_text = _prompt_text(role, base_dir) if role.stateless else ""
    custom = "\n\n".join(part for part in (action.custom_prompt, method_text) if part)
    return DirectConfig(
        representation=action.representation, min_horizon=action.horizon[0], max_horizon=action.horizon[1],
        history_length=action.history[0], history_stride=action.history[1], blocks=blocks,
        robot_prompt=robot, custom_prompt=custom, translation_limit_m=float(action.step_limits[0]),
        rotation_limit_rad=float(action.step_limits[1]), joint_step_limit_rad=action.joint_step_limit_rad,
        repair_attempts=action.repair_attempts, max_calls=action.max_calls)


def _resolve(path: str, base_dir: Path | None) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        if base_dir is None:
            raise ValueError(f"relative prompt file {path!r} needs a method directory")
        candidate = (base_dir / candidate).resolve()
        if not candidate.is_relative_to(base_dir.resolve()):
            raise ValueError(f"prompt file {path!r} must stay inside its method directory")
    if not candidate.is_file():
        raise ValueError(f"prompt file {path!r} does not exist")
    return candidate


def _prompt_text(role: Role, base_dir: Path | None) -> str:
    parts = [_resolve(path, base_dir).read_text(encoding="utf-8").strip() for path in role.prompt.files]
    if role.prompt.append.strip():
        parts.append(role.prompt.append.strip())
    return "\n\n".join(part for part in parts if part)


# -- run settings -----------------------------------------------------------------

#: CLI flags that override the entry role's brain when given explicitly.
BRAIN_FLAGS = {"--model": "model", "--reasoning-effort": "reasoning_effort"}


def apply_to_args(args: Any, compiled: CompiledRecipe, *, explicit: set[str] = frozenset()) -> None:
    """Write the entry role's settings onto the run namespace.

    Explicit ``--model``/``--reasoning-effort`` win over the recipe (which model);
    everything about how the agent works comes from the recipe, overridden only
    through ``--set``. Every role runs on the built-in agent.
    """
    recipe, entry = compiled.recipe, compiled.entry
    brain = entry.role.brain
    args.agent_backend = "native"
    if ("--model" not in explicit or not getattr(args, "model", None)) and (brain.model or brain.model_preset):
        args.model = brain.model or brain.model_preset
    if "--reasoning-effort" not in explicit and brain.reasoning_effort is not None:
        args.reasoning_effort = brain.reasoning_effort
    args.max_turns = entry.role.max_turns
    args.recipe = recipe
    args.recipe_id = recipe.id
    args.recipe_dir = str(compiled.base_dir) if compiled.base_dir else None
    args.compiled_recipe = compiled
    args.act = entry.act
    args.tool_style = entry.role.style
    args.initial_observation = entry.role.initial_observation
    args.delegates = entry.role.delegates
    args.direct_config = entry.direct
    args.prompt_append = entry.prompt_text
    args.depth = recipe.inputs.depth
    execution = recipe.execution
    args.tool_return_mode = "immediate"
    args.resource_scheduling = execution.resource_scheduling
    args.execution_mode = execution.mode
    if args.tool_style == "compact":
        # The compact style exposes completed results only.
        if execution.return_mode != "immediate":
            raise ValueError("the compact tool style requires execution.return_mode: immediate")
        if entry.act != ("tools",):
            raise ValueError("the compact tool style requires act: [tools]")


def check_inputs(inputs: Any, description: Any) -> None:
    """Fail when a connected environment gives the agent other inputs than the recipe asks for."""
    cameras = getattr(getattr(description, "environment", None), "cameras", None) or ()
    wanted = inputs.depth
    actual = {getattr(camera, "has_depth", None) for camera in cameras} - {None}
    if wanted is not None and actual and actual != {wanted}:
        raise ValueError(f"the recipe sets inputs.depth: {str(wanted).lower()}, but the environment "
                         f"{'provides' if True in actual else 'does not provide'} depth; start it to match "
                         f"(evoab run applies the recipe, or evoab deploy env --{'' if wanted else 'no-'}depth)")


# -- process boundary ---------------------------------------------------------------

#: Compiled objects on the run namespace; they cross process boundaries as recipe data.
RUNTIME_OBJECTS = ("compiled_recipe", "direct_config")


def portable_args(args: Any) -> dict:
    """The run namespace as JSON-ready data: the recipe as a document, compiled objects dropped."""
    values = {name: value for name, value in vars(args).items() if name not in RUNTIME_OBJECTS}
    if isinstance(values.get("recipe"), Recipe):
        values["recipe"] = values["recipe"].model_dump(mode="json")
    return values


def restore_compiled(args: Any) -> None:
    """Recompile the recipe a parent process resolved; every other setting is already resolved."""
    from evoab.envs import load_integration

    recipe = Recipe.model_validate(args.recipe)
    spec = load_integration(args.integration).get_integration_spec()
    compiled = compile_recipe(recipe, spec, base_dir=Path(args.recipe_dir) if args.recipe_dir else None)
    entry = compiled.entry
    args.recipe, args.compiled_recipe = recipe, compiled
    args.direct_config = entry.direct
