"""Turn the Studio agent cards into role definitions for a recipe override."""
from graphlib import CycleError, TopologicalSorter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evoab.recipe.schema import Brain, PromptSpec, Role


class AgentCard(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["planner", "actor"]
    model_preset: str | None = Field(default=None, min_length=1)
    instructions: str = Field(default="", max_length=8192)
    delegate_to: list[int]  # One-based card numbers


def team_roles(cards: list[dict]) -> dict:
    if not isinstance(cards, list) or not cards:
        raise ValueError("Select at least one agent")
    agents = [AgentCard.model_validate(card) for card in cards]
    names = ["main", *(f"{card.role}_{index}" for index, card in enumerate(agents[1:], 2))]
    roles = {}
    delegation = TopologicalSorter()
    for index, card in enumerate(agents):
        numbers = card.delegate_to
        if any(n < 2 or n > len(agents) or n == index + 1 for n in numbers):
            raise ValueError(f"Invalid delegation target for Agent {index + 1}")
        targets = [names[n - 1] for n in dict.fromkeys(numbers)]
        delegation.add(names[index], *targets)
        duty = ("Plan the task and verify results." if card.role == "planner"
                else "Execute the assigned task using the available tools and report the result.")
        instructions = "\n".join(filter(None, (duty, card.instructions.strip())))
        role = Role(description=instructions, prompt=PromptSpec(append=instructions),
                    delegates=targets)
        if card.model_preset:
            role.brain = Brain(model_preset=card.model_preset)
        roles[names[index]] = role
    try:
        delegation.prepare()
    except CycleError as exc:
        raise ValueError("Agent delegation must not form a cycle") from exc
    return {name: role.model_dump(mode="json", exclude_unset=True) for name, role in roles.items()}
