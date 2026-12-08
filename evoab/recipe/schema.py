"""The recipe: one serializable description of how agents control a robot.

A recipe is the single source of truth for a run's method. It names one or more
roles (each an agent with a brain, the ways it acts and a context
policy), the loop that connects them, and the execution settings shared by their
tools. Recipes are validated offline, before any environment or model service starts.

An agent acts in three ways, in any combination (``act``):

* ``tools``: call registered tools (motion, perception, a policy, ``@tool`` functions);
* ``code``: write Python programs that call the same tools (``run_program``);
* ``action``: emit an action chunk that the environment controller executes row
  by row. Alone, every inference is one stateless request with a window of recent
  frames; next to tools or code, the chunk is one more call in the agent's session.

Tool and code roles share every tool the connected episode provides.

The loop connects roles: the entry role runs the episode and other roles are
reachable only through their callers' ``delegates``. ``loop.episodes`` repeats
whole episodes while carrying experience (programs) between them.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

Act = Literal["tools", "code", "action"]
Style = Literal["full", "compact"]
ROLE_NAME = r"^[a-z][a-z0-9_]{0,31}$"


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Brain(Spec):
    """The model of one role: a model preset and effort, both optional (the run's by default).

    Every role runs on EvoAB's built-in agent; a role that acts only through
    ``action`` has no transcript: each inference is one request to the role's model.
    """

    model: str | None = None
    model_preset: str | None = Field(default=None, min_length=1)
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None

    @model_validator(mode="after")
    def exclusive_model_source(self):
        if self.model is not None and self.model_preset is not None:
            raise ValueError("Choose either brain.model or brain.model_preset")
        return self


class ActionSpec(Spec):
    """Action chunks: representation, size, step limits and, when acting only this way, the frame window."""

    representation: str = "abs_eef"
    horizon: tuple[int, int] = (3, 15)
    history: tuple[int, int] = (15, 7)
    step_limits: tuple[float, float] = (0.02, 0.1)
    joint_step_limit_rad: float = Field(default=0.05, gt=0)
    blocks: list[str] | None = None
    robot_prompt_file: str | None = None
    custom_prompt: str = ""
    repair_attempts: int = Field(default=2, ge=0)
    max_calls: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def valid_ranges(self):
        low, high = self.horizon
        if not 1 <= low <= high <= 64:
            raise ValueError("action.horizon must satisfy 1 <= MIN <= MAX <= 64")
        length, stride = self.history
        if length < 1 or stride < 1:
            raise ValueError("action.history values must be positive")
        if min(self.step_limits) <= 0:
            raise ValueError("action.step_limits must be positive")
        return self


class PromptSpec(Spec):
    """Method text appended to the environment prompt of a role."""

    append: str = ""
    files: list[str] = Field(default_factory=list)


class Role(Spec):
    description: str = ""
    brain: Brain = Field(default_factory=Brain)
    act: list[Act] = Field(default_factory=lambda: ["tools"])
    delegates: list[str] = Field(default_factory=list)
    style: Style = "full"
    initial_observation: bool = False
    action: ActionSpec | None = None
    prompt: PromptSpec = Field(default_factory=PromptSpec)
    max_turns: int = Field(default=0, ge=0)

    @field_validator("act")
    @classmethod
    def distinct_ways(cls, value):
        if not value or len(set(value)) != len(value):
            raise ValueError("act must list one or more of tools, code and action, each once")
        return [way for way in ("tools", "code", "action") if way in value]

    @property
    def stateless(self) -> bool:
        """Acting only through action chunks: no transcript, one request per chunk."""
        return self.act == ["action"]

    @model_validator(mode="after")
    def act_requirements(self):
        if len(set(self.delegates)) != len(self.delegates):
            raise ValueError("a role may name each delegation target only once")
        if self.stateless and self.delegates:
            raise ValueError("a stateless action role cannot delegate")
        if "action" in self.act:
            if self.action is None:
                self.action = ActionSpec()
        elif self.action is not None:
            raise ValueError("action settings require action in act")
        if self.initial_observation and self.stateless:
            raise ValueError("a stateless action role always observes; initial_observation applies to agent sessions")
        return self


class Experience(Spec):
    """What a sequence of episodes carries forward."""

    repeat: int = Field(default=1, ge=1, le=1000)
    carry: list[Literal["programs"]] = Field(default_factory=list)
    keep: Literal["success", "always"] = "success"
    stop_on_success: bool = False


class Loop(Spec):
    entry: str = "main"
    episodes: Experience = Field(default_factory=Experience)


class ExecutionSpec(Spec):
    return_mode: Literal["immediate", "background"] = "immediate"
    resource_scheduling: Literal["per-resource", "global-serial"] = "per-resource"
    # None selects the integration's mode (IntegrationSpec.execution_mode).
    mode: Literal["parallel", "replanning"] | None = None


class Inputs(Spec):
    """What the episode gives every role. ``None`` keeps the environment's default.

    ``depth`` is applied when EvoAB starts the environment and checked against
    the description of a connected one.
    """

    depth: bool | None = None
    tools_file: str | None = Field(default=None, min_length=1)


class PolicySettings(Spec):
    """Binding and chunk review for a connected action-model service."""

    binding: str | None = None
    review: bool | None = None


class Reference(Spec):
    title: str
    url: str
    kind: Literal["paper", "code", "project", "doc"] = "paper"


class Recipe(Spec):
    """A complete method: roles, loop and execution, plus presentation metadata."""

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    label: str
    summary: str = ""
    status: Literal["builtin", "reproduction", "experimental"] = "builtin"
    integrations: list[str] | None = None
    references: list[Reference] = Field(default_factory=list)
    inputs: Inputs = Field(default_factory=Inputs)
    policy: PolicySettings = Field(default_factory=PolicySettings)
    roles: dict[str, Role]
    loop: Loop = Field(default_factory=Loop)
    execution: ExecutionSpec = Field(default_factory=ExecutionSpec)

    @model_validator(mode="after")
    def roles_and_loop(self):
        import re
        if not self.roles:
            raise ValueError("a recipe needs at least one role")
        for name in self.roles:
            if not re.fullmatch(ROLE_NAME, name):
                raise ValueError(f"invalid role name {name!r}")
        if self.loop.entry not in self.roles:
            raise ValueError(f"loop.entry names an unknown role {self.loop.entry!r}")
        entry = self.roles[self.loop.entry]
        if "programs" in self.loop.episodes.carry and "code" not in entry.act:
            raise ValueError("carrying programs requires code in the entry role's act")
        reachable = {self.loop.entry}
        frontier = [self.loop.entry]
        while frontier:
            role = self.roles[frontier.pop()]
            for target in role.delegates:
                if target not in self.roles:
                    raise ValueError(f"delegate names an unknown role {target!r}")
                if target == self.loop.entry:
                    raise ValueError("a role cannot delegate back to the loop entry")
                if target not in reachable:
                    reachable.add(target)
                    frontier.append(target)
        if unreachable := sorted(set(self.roles) - reachable):
            raise ValueError(f"roles not reachable from loop.entry through delegate: {unreachable}")
        return self

    @property
    def entry(self) -> Role:
        return self.roles[self.loop.entry]


# -- paths and overrides ------------------------------------------------------


def _segments(path: str) -> list[str]:
    parts = path.split(".")
    if not path or any(not part for part in parts):
        raise ValueError(f"invalid recipe path {path!r}")
    return parts


def get_path(data: dict, path: str) -> Any:
    node: Any = data
    for part in _segments(path):
        if isinstance(node, list):
            node = _list_item(node, part, path)
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            raise ValueError(f"recipe path {path!r} does not exist")
    return node


def _list_item(items: list, part: str, path: str):
    if part.isdigit() and int(part) < len(items):
        return items[int(part)]
    raise ValueError(f"recipe path {path!r} does not exist")


def set_path(data: dict, path: str, value: Any) -> None:
    parts = _segments(path)
    node: Any = data
    for part in parts[:-1]:
        if isinstance(node, list):
            node = _list_item(node, part, path)
        else:
            if not isinstance(node, dict):
                raise ValueError(f"recipe path {path!r} does not exist")
            node = node.setdefault(part, {})
            if node is None:
                raise ValueError(f"recipe path {path!r} does not exist")
    last = parts[-1]
    if isinstance(node, list):
        raise ValueError(f"recipe path {path!r} must end at a field")
    if not isinstance(node, dict):
        raise ValueError(f"recipe path {path!r} does not exist")
    node[last] = value


def parse_value(text: str) -> Any:
    """Read a path override as a YAML 1.2-style scalar or list (``3``, ``true``, ``[3, 15]``, ``low``)."""
    if text == "":
        return ""
    if re_sexagesimal(text):
        return text  # PyYAML would read "3:10" as a base-60 integer.
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def re_sexagesimal(text: str) -> bool:
    import re
    return re.fullmatch(r"[-+]?\d+(:\d+)+(\.\d*)?", text.strip()) is not None


def parse_assignment(text: str) -> tuple[str, str]:
    """Split ``PATH=VALUE``; the value stays raw text until its target type is known."""
    path, sep, value = text.partition("=")
    if not sep or not path.strip():
        raise ValueError(f"--set expects PATH=VALUE, got {text!r}")
    return path.strip(), value


def with_overrides(recipe: Recipe, assignments: dict[str, Any]) -> Recipe:
    """Return a new validated recipe with values replaced at dotted paths.

    Text values are read as YAML (``--set roles.main.act=[tools,action]``).
    """
    if not assignments:
        return recipe
    data = copy.deepcopy(recipe.model_dump(mode="json"))
    for key, value in assignments.items():
        set_path(data, key, parse_value(value) if isinstance(value, str) else value)
    try:
        return Recipe.model_validate(data)
    except ValidationError as error:
        problems = "; ".join(f"{'.'.join(map(str, item['loc'])) or 'recipe'}: {item['msg']}"
                             for item in error.errors())
        raise ValueError(f"invalid recipe override ({', '.join(assignments)}): {problems}") from None


# -- files ---------------------------------------------------------------------


def read_recipe_file(path: str | Path) -> Recipe:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    data = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    # Method directories describe the card next to the recipe; only the recipe is validated here.
    data.pop("card", None)
    try:
        return Recipe.model_validate(data)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def recipe_document(recipe: Recipe) -> str:
    return yaml.safe_dump(recipe.model_dump(mode="json", exclude_defaults=True), sort_keys=False,
                          allow_unicode=True)
