"""Role prompts and model-visible context."""

from .prompt import (
    Prompt,
    PromptBuilder,
    PromptContext,
    PromptContribution,
    TaskPromptBuilder,
    assemble_prompt,
)

TOOL_CONTEXT = "latest_tool_turn"

__all__ = [
    "TOOL_CONTEXT",
    "Prompt",
    "PromptBuilder",
    "PromptContext",
    "PromptContribution",
    "TaskPromptBuilder",
    "assemble_prompt",
]
