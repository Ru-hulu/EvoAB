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


def _build_tool_call(call_id: str | None, name: str | None, raw_args: Any, index: int) -> ToolCallItem:
    resolved_id = call_id or f"call_{index}"
    resolved_name = name or ""
    if raw_args is None or raw_args == "":
        return ToolCallItem(id=resolved_id, name=resolved_name, arguments={}, raw_arguments="{}")
    if isinstance(raw_args, dict):
        return ToolCallItem(id=resolved_id, name=resolved_name, arguments=raw_args,
                            raw_arguments=json.dumps(raw_args, ensure_ascii=False))
    try:
        parsed = json.loads(raw_args)
        if not isinstance(parsed, dict):
            return ToolCallItem(id=resolved_id, name=resolved_name, raw_arguments=str(raw_args),
                                parse_error="Tool arguments must be a JSON object")
        return ToolCallItem(id=resolved_id, name=resolved_name, arguments=parsed, raw_arguments=str(raw_args))
    except ValueError as exc:
        return ToolCallItem(id=resolved_id, name=resolved_name, raw_arguments=str(raw_args),
                            parse_error=f"Invalid JSON tool arguments: {exc}")


def _parse_tool_call(raw: Any, index: int) -> ToolCallItem:
    fn = getattr(raw, "function", None)
    return _build_tool_call(
        getattr(raw, "id", None),
        getattr(fn, "name", None),
        getattr(fn, "arguments", None),
        index,
    )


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
        extra_body: dict[str, Any] | None = None,
        stream: bool = False,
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
        self.extra_body = dict(extra_body) if extra_body else None
        self.stream = bool(stream) or bool((self.extra_body or {}).get("enable_thinking"))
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

    def _request_params(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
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
        if self.extra_body:
            params["extra_body"] = dict(self.extra_body)
        return params

    async def _send(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> tuple[str, str, tuple[ToolCallItem, ...], str, dict[str, int]]:
        sdk = self._ensure_sdk()
        params = self._request_params(messages=messages, tools=tools, tool_choice=tool_choice)
        if not self.stream:
            response = await sdk.chat.completions.create(**params)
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
            return content, reasoning, parsed_calls, finish_reason, usage

        params["stream"] = True
        params["stream_options"] = {"include_usage": True}
        stream = await sdk.chat.completions.create(**params)
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        call_buffers: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        raw_usage: Any = None
        async for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                raw_usage = chunk.usage
            choices = getattr(chunk, "choices", None) or ()
            if not choices:
                continue
            choice = choices[0]
            if getattr(choice, "finish_reason", None):
                finish_reason = choice.finish_reason
            delta = getattr(choice, "delta", None)
            if delta is None:
                continue
            if text := getattr(delta, "content", None):
                content_parts.append(text)
            if thought := (getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)):
                reasoning_parts.append(thought)
            for raw_tc in getattr(delta, "tool_calls", None) or ():
                idx = getattr(raw_tc, "index", None)
                if idx is None:
                    idx = len(call_buffers)
                slot = call_buffers.setdefault(idx, {"id": None, "name": "", "arguments": []})
                if tc_id := getattr(raw_tc, "id", None):
                    slot["id"] = tc_id
                fn = getattr(raw_tc, "function", None)
                if fn is not None:
                    if fn_name := getattr(fn, "name", None):
                        slot["name"] += fn_name
                    if fn_args := getattr(fn, "arguments", None):
                        slot["arguments"].append(fn_args)
        parsed_calls = tuple(
            _build_tool_call(slot["id"], slot["name"], "".join(slot["arguments"]), idx)
            for idx, slot in sorted(call_buffers.items())
        )
        resolved_finish = finish_reason or ("tool_calls" if parsed_calls else "stop")
        usage = normalize_usage(raw_usage, requests=1)
        return "".join(content_parts), "".join(reasoning_parts), parsed_calls, resolved_finish, usage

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
                content, reasoning, parsed_calls, finish_reason, usage = await self.control.model_call(
                    self._send, messages=messages, tools=tools, tool_choice=tool_choice,
                )
            else:
                content, reasoning, parsed_calls, finish_reason, usage = await self._send(
                    messages=messages, tools=tools, tool_choice=tool_choice,
                )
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
