"""OpenAI-compatible model client for EvoAB's built-in agent and verifier."""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

from evoab.records.artifacts.usage import normalize_usage
from evoab.runtime.episode import EpisodeControl, EpisodeStopped

INSTALL_HINT = "the agent runtime is not installed; install it with: pip install 'evoab[agent]'"


@dataclass(frozen=True)
class ToolCallItem:
    """One model-emitted function call parsed from a Chat Completions response."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = "{}"
    parse_error: str | None = None


@dataclass(frozen=True)
class Completion:
    """One model completion as EvoAB consumes and records it."""

    content: str = ""
    reasoning: str = ""
    tool_calls: tuple[ToolCallItem, ...] = ()
    finish_reason: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    started_at: float = 0.0
    latency_s: float = 0.0
    error: str | None = None


def resolve_api_credentials(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    verifier: bool = False,
) -> tuple[str | None, str | None]:
    """Resolve OpenAI-compatible base_url and api_key from explicit values or environment."""
    resolved_base = base_url
    if not resolved_base and verifier:
        resolved_base = os.environ.get("EVOAB_VERIFIER_BASE_URL")
    if not resolved_base:
        resolved_base = os.environ.get("EVOAB_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    resolved_base = (resolved_base or "").strip() or None

    resolved_key = api_key
    if not resolved_key and verifier:
        resolved_key = os.environ.get("EVOAB_VERIFIER_API_KEY")
    if not resolved_key:
        resolved_key = os.environ.get("EVOAB_API_KEY") or os.environ.get("OPENAI_API_KEY")
    resolved_key = (resolved_key or "").strip() or None
    return resolved_base, resolved_key


def _parse_tool_call(raw: Any, index: int) -> ToolCallItem:
    call_id = getattr(raw, "id", None) or f"call_{index}"
    fn = getattr(raw, "function", None)
    name = getattr(fn, "name", None) or ""
    raw_args = getattr(fn, "arguments", None)
    if raw_args is None or raw_args == "":
        return ToolCallItem(id=call_id, name=name, arguments={}, raw_arguments="{}")
    if isinstance(raw_args, dict):
        return ToolCallItem(id=call_id, name=name, arguments=raw_args,
                            raw_arguments=json.dumps(raw_args, ensure_ascii=False))
    try:
        parsed = json.loads(raw_args)
        if not isinstance(parsed, dict):
            return ToolCallItem(id=call_id, name=name, raw_arguments=str(raw_args),
                                parse_error="Tool arguments must be a JSON object")
        return ToolCallItem(id=call_id, name=name, arguments=parsed, raw_arguments=str(raw_args))
    except ValueError as exc:
        return ToolCallItem(id=call_id, name=name, raw_arguments=str(raw_args),
                            parse_error=f"Invalid JSON tool arguments: {exc}")


class OpenAIClient:
    """Thin async/sync wrapper around ``openai.AsyncOpenAI`` honoring ``EpisodeControl``."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        control: EpisodeControl | None = None,
        verifier: bool = False,
    ) -> None:
        self.model = model
        self.base_url, resolved_key = resolve_api_credentials(
            base_url=base_url, api_key=api_key, verifier=verifier,
        )
        # Local OpenAI-compatible servers (vLLM, SGLang, Ollama) often accept any non-empty key.
        self._api_key = resolved_key or ("EMPTY" if self.base_url else None)
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.control = control
        self._sdk: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _ensure_sdk(self) -> Any:
        if self._sdk is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as error:
                raise RuntimeError(INSTALL_HINT) from error
            kwargs: dict[str, Any] = {"max_retries": 2}
            if self._api_key is not None:
                kwargs["api_key"] = self._api_key
            if self.base_url is not None:
                kwargs["base_url"] = self.base_url
            self._sdk = AsyncOpenAI(**kwargs)
        return self._sdk

    async def _send(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> Any:
        sdk = self._ensure_sdk()
        params: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            params["tools"] = tools
        if tool_choice is not None:
            params["tool_choice"] = tool_choice
        if self.reasoning_effort is not None:
            params["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None:
            params["temperature"] = self.temperature
        if self.max_tokens is not None:
            params["max_tokens"] = self.max_tokens
        return await sdk.chat.completions.create(**params)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> Completion:
        started = time.time()
        clock = time.perf_counter()
        try:
            if self.control is not None:
                response = await self.control.model_call(
                    self._send, messages=messages, tools=tools, tool_choice=tool_choice,
                )
            else:
                response = await self._send(messages=messages, tools=tools, tool_choice=tool_choice)
        except (EpisodeStopped, asyncio.CancelledError):
            raise
        except Exception as exc:  # noqa: BLE001 - report provider failures cleanly to the run record.
            return Completion(
                finish_reason="error",
                started_at=started,
                latency_s=round(max(0.0, time.perf_counter() - clock), 4),
                error=f"{type(exc).__name__}: {exc}",
            )
        latency = round(max(0.0, time.perf_counter() - clock), 4)
        choice = response.choices[0] if getattr(response, "choices", None) else None
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None) or ""
        reasoning = (
            getattr(message, "reasoning_content", None)
            or getattr(message, "reasoning", None)
            or ""
        )
        raw_calls = getattr(message, "tool_calls", None) or ()
        parsed_calls = tuple(_parse_tool_call(item, i) for i, item in enumerate(raw_calls))
        finish_reason = getattr(choice, "finish_reason", None) or ("tool_calls" if parsed_calls else "stop")
        usage = normalize_usage(getattr(response, "usage", None), requests=1)
        return Completion(
            content=content,
            reasoning=reasoning,
            tool_calls=parsed_calls,
            finish_reason=finish_reason,
            usage=usage,
            started_at=started,
            latency_s=latency,
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> Completion:
        """Synchronous convenience wrapper for single-shot callers such as the verifier."""
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        return self._loop.run_until_complete(self.chat(messages, tools=tools, tool_choice=tool_choice))

    async def aclose(self) -> None:
        if self._sdk is not None:
            sdk, self._sdk = self._sdk, None
            await sdk.close()

    def close(self) -> None:
        if self._loop is not None and not self._loop.is_closed():
            try:
                self._loop.run_until_complete(self.aclose())
            finally:
                self._loop.run_until_complete(self._loop.shutdown_asyncgens())
                self._loop.close()
        elif self._sdk is not None:
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(self.aclose())
            finally:
                loop.close()
