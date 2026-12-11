"""Environment prompt builders and shared runtime assembly."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from evoab.tools.toolkit import ImageAttachment

#: Evaluation-side episode facts the model must never receive.
EVALUATION_ONLY = ("max_episode_steps", "remaining_steps")

_ENV_METADATA_MODEL_KEYS = ("workspace_bounds", "motion_parameters", "robot_prompt")


def environment_for_model(environment, *, indent: int | None = None) -> str:
    """Compact model-facing environment summary without internal service/evaluation metadata."""
    import json
    from evoab.tools.presentation import round_physical

    raw = environment.model_dump(mode="json")
    metadata = raw.get("metadata") or {}
    opening_models = metadata.get("gripper_opening_models") or {}

    arms = []
    grasp_descriptions = []
    for arm in raw.get("arms") or ():
        entry: dict[str, Any] = {
            "name": arm["name"],
            "control_frame": arm["control_frame"],
        }
        if arm.get("joint_names"):
            entry["joint_names"] = arm["joint_names"]
        model = opening_models.get(arm["name"])
        if isinstance(model, dict) and "min_opening_m" in model and "max_opening_m" in model:
            entry["gripper_opening_range_m"] = [model["min_opening_m"], model["max_opening_m"]]
        desc = arm.get("grasp_site_description")
        if desc:
            grasp_descriptions.append(desc)
            entry["grasp_site_description"] = desc
        arms.append(entry)

    compact: dict[str, Any] = {"arms": arms}
    # Avoid repeating identical multi-line grasp-site descriptions across dual arms.
    if len(arms) > 1 and len(grasp_descriptions) == len(arms) and len(set(grasp_descriptions)) == 1:
        compact["grasp_site_description"] = grasp_descriptions[0]
        for entry in arms:
            entry.pop("grasp_site_description", None)

    cameras = [
        {
            "name": cam["name"],
            "role": cam.get("role"),
            "has_depth": cam.get("has_depth"),
            "has_calibration": cam.get("has_calibration"),
        }
        for cam in (raw.get("cameras") or ())
    ]
    if cameras:
        compact["cameras"] = cameras
    if raw.get("control_frequency_hz") is not None:
        compact["control_frequency_hz"] = raw["control_frequency_hz"]
    for key in _ENV_METADATA_MODEL_KEYS:
        value = metadata.get(key)
        if value is not None and value != "":
            compact[key] = value.strip() if isinstance(value, str) else value

    return json.dumps(round_physical(compact), ensure_ascii=False, indent=indent)


def without_evaluation_facts(state: dict[str, Any]) -> dict[str, Any]:
    """A copy of an environment state without evaluation-side metadata."""
    import copy
    result = copy.deepcopy(state)
    for key in EVALUATION_ONLY:
        result.get("metadata", {}).pop(key, None)
    return result


_PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


@dataclass(frozen=True)
class Prompt:
    """Initial system/user input for one agent session."""

    user: str
    system: str | None = None
    sources: tuple[str, ...] = ()
    images: tuple[ImageAttachment, ...] = ()

    def flatten(self) -> str:
        """Flatten input for agents accepting a single string."""
        if self.system is None:
            return self.user
        return f"{self.system.rstrip()}\n\n{self.user.lstrip()}"

    def append(
        self,
        *,
        system: str | None = None,
        user: str | None = None,
        source: str | None = None,
    ) -> Prompt:
        """Append a section with consistent paragraph spacing and source tracking."""
        next_system = self.system
        if system:
            next_system = _append_text(next_system, system)
        next_user = self.user
        if user:
            next_user = _append_text(next_user, user)
        sources = self.sources + ((source,) if source else ())
        return replace(self, user=next_user, system=next_system, sources=sources)


@dataclass(frozen=True)
class PromptContext:
    """Complete prompt inputs for one agent session."""

    integration_name: str
    task: str
    episode: Any | None = None
    session_dir: Path | None = None
    # The first user message already carries a calibrated RGB observation.
    initial_observation: bool = False
    tool_return_mode: str = "immediate"
    resource_scheduling: str = "per-resource"
    tool_names: tuple[str, ...] = ()
    tool_prompt_resources: tuple[str, ...] = ()


@dataclass(frozen=True)
class PromptContribution:
    """Capability-profile content that can be composed into the final prompt."""

    system: str | None = None
    user: str | None = None
    source: str | None = None


PromptBuilder = Callable[[PromptContext], Prompt]
TaskPromptBuilder = Callable[[str], Prompt]


def assemble_prompt(
    base: Prompt,
    context: PromptContext,
) -> Prompt:
    """Append concise runtime guidance, then persist the complete agent input."""
    prompts = get_prompts_dir()
    if context.tool_return_mode not in {"immediate", "background"}:
        raise ValueError(f"Invalid tool return mode: {context.tool_return_mode}")
    if context.resource_scheduling not in {"per-resource", "global-serial"}:
        raise ValueError(f"Invalid resource scheduling: {context.resource_scheduling}")
    prompt = _append_resource(base, prompts / "runtime" / "common.md")
    for name in context.tool_prompt_resources:
        prompt = _append_resource(prompt, prompts / "runtime" / name)
        prompt = _append_integration_resource(prompt, context.integration_name, name)
    if context.session_dir is not None:
        (context.session_dir / "effective_prompt.md").write_text(
            prompt.flatten(), encoding="utf-8",
        )
    return prompt


def _append_resource(prompt: Prompt, path: Path) -> Prompt:
    return prompt.append(system=path.read_text(encoding="utf-8"), source=str(path))


def _append_integration_resource(prompt: Prompt, integration: str, filename: str) -> Prompt:
    """Read optional environment-specific runtime notes only from bundled resources."""
    root = get_prompts_dir().resolve()
    path = (root / integration / filename).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Integration prompt path must remain inside bundled resources")
    return _append_resource(prompt, path) if path.is_file() else prompt


def get_prompts_dir() -> Path:
    """Resolve bundled prompt resources independently of the working directory."""
    return Path(__file__).resolve().parents[2] / "resources" / "prompts"


def render_prompt_files(
    prompt_dir: str | Path,
    *,
    variables: Mapping[str, object],
) -> Prompt:
    """Render system.md and user.md while preserving message roles."""
    prompt_path = Path(prompt_dir)
    return Prompt(
        system=_render(prompt_path / "system.md", variables),
        user=_render(prompt_path / "user.md", variables),
        sources=(str(prompt_path / "system.md"), str(prompt_path / "user.md")),
    )


def _render(path: Path, variables: Mapping[str, object]) -> str:
    text = path.read_text(encoding="utf-8")

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            raise KeyError(f"missing prompt variable {name!r} for {path}")
        return str(variables[name])

    return _PLACEHOLDER.sub(replace, text)


def _append_text(current: str | None, addition: str) -> str:
    """Join prompt sections using stable blank-line rules."""
    if not current:
        return addition
    return f"{current.rstrip()}\n\n{addition.lstrip()}"


_PROMPT_REGISTRY: dict[str, PromptBuilder] = {}


def register_prompt_builder(integration: str) -> Callable[[PromptBuilder], PromptBuilder]:
    """Register the environment builder for one integration."""
    def wrapper(builder: PromptBuilder) -> PromptBuilder:
        _PROMPT_REGISTRY[integration] = builder
        return builder

    return wrapper


def get_prompt_builder(integration: str) -> PromptBuilder:
    """Resolve an environment builder, falling back to the generic base prompt."""
    return _PROMPT_REGISTRY.get(integration, _PROMPT_REGISTRY["*"])


@register_prompt_builder("*")
def _default_prompt(context: PromptContext) -> Prompt:
    return Prompt(
        system=(
            f"You are an embodied agent interacting with a prepared environment through the {context.integration_name!r} integration. "
            "Use the registered tools to complete the instruction and verify effects with current observations. "
            "Do not inspect source code, scripts, processes, servers, or simulator internals. "
            "Do not use shell/exec or bypass the registered tools."
        ),
        user=context.task,
    )
