"""Bind an integration's tool providers to the connected episode."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from evoab.tools.toolkit import ToolDef, ToolProvider


@dataclass(frozen=True)
class ToolModule:
    """A provider factory for a composable tool family."""

    name: str
    create: Callable[[Any], ToolProvider | None]
    label: str = ""
    description: str = ""
    runtime_prompts: tuple[str, ...] = ()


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

    def contributions_for(self, tool_names):
        result = []
        for bound in self.bindings:
            if not any(tool.name in tool_names for tool in bound.tools):
                continue
            result.extend(bound.provider.prompt_contributions)
        return tuple(result)


def validate_modules(modules) -> None:
    names = set()
    for module in modules:
        if module.name in names:
            raise ValueError(f"Duplicate tool module: {module.name}")
        names.add(module.name)


def assemble_tools(session: Any, modules: tuple[ToolModule, ...]) -> ToolAssembly:
    validate_modules(modules)
    bindings = []
    for module in modules:
        provider = module.create(session)
        if provider is not None and (definitions := provider.get_tools()):
            bindings.append(BoundModule(module, provider, tuple(definitions)))
    return ToolAssembly(tuple(bindings))
