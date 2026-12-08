"""Bind an integration's tool providers to the connected episode."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from evoab.runtime.scheduler import ToolExecutionPolicy
from evoab.tools.toolkit import ToolDef, ToolProvider


@dataclass(frozen=True)
class ToolModule:
    """A provider factory and the policies for its possible operations."""

    name: str
    create: Callable[[Any], ToolProvider | None]
    policies: Mapping[str, ToolExecutionPolicy] = field(default_factory=dict)
    label: str = ""
    description: str = ""
    runtime_prompts: tuple[str, ...] = ()
    compact_prompt_contributions: tuple | None = None


@dataclass(frozen=True)
class BoundModule:
    module: ToolModule
    provider: ToolProvider
    tools: tuple[ToolDef, ...]


@dataclass(frozen=True)
class ToolAssembly:
    """The schemas actually provided by each module in this episode."""

    bindings: tuple[BoundModule, ...]

    @property
    def providers(self) -> tuple[ToolProvider, ...]:
        return tuple(bound.provider for bound in self.bindings)

    @property
    def tools(self) -> list[ToolDef]:
        return [tool for bound in self.bindings for tool in bound.tools]

    @property
    def policies(self) -> dict[str, ToolExecutionPolicy]:
        return {tool.name: bound.module.policies[tool.name] for bound in self.bindings
                for tool in bound.tools if tool.name in bound.module.policies}

    def contributions_for(self, tool_names, style):
        result = []
        for bound in self.bindings:
            if not any(tool.name in tool_names for tool in bound.tools):
                continue
            compact = bound.module.compact_prompt_contributions
            result.extend(compact if style == "compact" and compact is not None
                          else bound.provider.prompt_contributions)
        return tuple(result)


def validate_modules(modules) -> None:
    names, policies = set(), set()
    for module in modules:
        if module.name in names:
            raise ValueError(f"Duplicate tool module: {module.name}")
        names.add(module.name)
        if overlap := policies.intersection(module.policies):
            raise ValueError(f"Duplicate tool policies: {sorted(overlap)}")
        policies.update(module.policies)


def assemble_tools(session: Any, modules: tuple[ToolModule, ...]) -> ToolAssembly:
    validate_modules(modules)
    bindings = []
    for module in modules:
        provider = module.create(session)
        if provider is not None and (definitions := provider.get_tools()):
            bindings.append(BoundModule(module, provider, tuple(definitions)))
    return ToolAssembly(tuple(bindings))
