"""Keep explicit OpenAI token breakdowns through nanobot's per-attempt observer."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
import time
from types import SimpleNamespace

from httpx import AsyncByteStream
from nanobot.llm_usage.types import LLMUsage
from nanobot.providers import factory
from nanobot.providers.fallback_provider import FallbackProvider
from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from nanobot.providers.openai_responses import ResponsesBackend
from nanobot.providers.routing import resolve_provider_route

from evoab.records.artifacts.usage import current_llm_call_scope, normalize_usage, reported_reasoning_counts
from evoab.runtime.episode import EpisodeControl


class EpisodeProvider:
    """Apply the episode lifetime to agent, compaction and stateless model requests."""

    def __init__(self, provider, control: EpisodeControl):
        self._provider, self._control = provider, control

    def __getattr__(self, name):
        return getattr(self._provider, name)

    async def chat_with_retry(self, **kwargs):
        return await self._control.model_call(self._provider.chat_with_retry, **kwargs)

    async def chat_stream_with_retry(self, **kwargs):
        return await self._control.model_call(self._provider.chat_stream_with_retry, **kwargs)


def _field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


@dataclass(frozen=True, slots=True)
class _DetailedUsage(LLMUsage):
    reasoning_tokens: int | None = None
    accounting_complete: bool = True

    def with_timing(self, *, generation_ms, ttft_ms):
        timed = LLMUsage.with_timing(self, generation_ms=generation_ms, ttft_ms=ttft_ms)
        return _DetailedUsage(**asdict(timed), reasoning_tokens=self.reasoning_tokens,
                              accounting_complete=self.accounting_complete)


def _wire_usage(usage, raw):
    if raw is None:
        return usage
    invalid = []
    counts = normalize_usage(raw, requests=1, invalid=invalid)
    has_reasoning = any(count is not None for count in reported_reasoning_counts(raw))
    if invalid or usage is None:
        usage = LLMUsage.reported(input_tokens=counts["input_tokens"], output_tokens=counts["output_tokens"],
                                  total_tokens=counts["total_tokens"], cache_read_tokens=counts["cached_input_tokens"],
                                  cache_write_tokens=counts["cache_write_tokens"])
    if invalid or has_reasoning or usage.total_tokens == 0:
        return _DetailedUsage(**asdict(usage), reasoning_tokens=counts["reasoning_tokens"] if has_reasoning else None,
                              accounting_complete=not invalid)
    return usage


@dataclass
class _WireAttempt:
    started_at_ms: int
    start_ns: int
    finished_ns: int | None = None
    status: int | None = None


@dataclass
class _RequestTrace:
    attempts: list[_WireAttempt] = field(default_factory=list)
    started_ns: int = 0
    finished_ns: int = 0
    run_usage: LLMUsage | None = None


_wire_trace: ContextVar[_RequestTrace | None] = ContextVar("evoab_model_requests", default=None)


@contextmanager
def _track_requests():
    token = _wire_trace.set(_RequestTrace() if current_llm_call_scope() is not None else None)
    try:
        yield
    finally:
        _wire_trace.reset(token)


async def _request_started(request):
    trace = _wire_trace.get()
    if trace is not None and request.method == "POST" and request.url.path.rstrip("/").endswith(("/responses", "/chat/completions")):
        attempt = _WireAttempt(time.time_ns() // 1_000_000, time.monotonic_ns())
        trace.attempts.append(attempt)
        request.extensions["evoab_model_attempt"] = attempt


class _TimedStreamMixin:
    """Time consumption or closure of the existing body without changing its reads."""
    def __init__(self, stream, attempt):
        self.stream = stream
        self.attempt = attempt

    async def __aiter__(self):
        try:
            async for chunk in self.stream:
                yield chunk
        finally:
            self._finish()

    async def aclose(self):
        try:
            await self.stream.aclose()
        finally:
            self._finish()

    def _finish(self):
        if self.attempt.finished_ns is None:
            self.attempt.finished_ns = time.monotonic_ns()


_TIMED_STREAM_TYPES: dict[type, type] = {}


def _wrap_response_stream(stream, attempt):
    """Preserve the response stream's own AsyncByteStream base (httpx or httpx2)."""
    base = next((cls for cls in type(stream).__mro__ if cls.__name__ == "AsyncByteStream"), AsyncByteStream)
    wrapper = _TIMED_STREAM_TYPES.get(base)
    if wrapper is None:
        wrapper = type("_TimedResponseStream", (_TimedStreamMixin, base), {})
        _TIMED_STREAM_TYPES[base] = wrapper
    return wrapper(stream, attempt)


async def _response_headers(response):
    attempt = response.request.extensions.get("evoab_model_attempt")
    if attempt is None:
        return
    attempt.status = response.status_code
    if response.is_closed:
        attempt.finished_ns = time.monotonic_ns()
    else:
        response.stream = _wrap_response_stream(response.stream, attempt)


def physical_run_calls(final):
    """Expand a provider result into the sends observed within the active run."""
    if current_llm_call_scope() is None:
        return
    trace = _wire_trace.get()
    if trace is None:  # Providers without HTTP hooks expose one record per attempt.
        yield final
        return
    if not trace.attempts:
        return
    for prior, following in zip(trace.attempts, trace.attempts[1:]):
        rejected = prior.status is not None and prior.status >= 400
        end = prior.finished_ns if prior.finished_ns is not None else following.start_ns
        yield replace(final, started_at_ms=prior.started_at_ms, duration_ms=max(0, (end - prior.start_ns) // 1_000_000),
                      finish_reason="error", usage=None, error_kind="endpoint_fallback",
                      error_status_code=prior.status if rejected else None)
    last = trace.attempts[-1]
    usage = trace.run_usage
    if usage is not None and usage.timed_requests:
        offset_ms = (last.start_ns - trace.started_ns) // 1_000_000
        usage = replace(usage, ttft_ms=max(0, usage.ttft_ms - offset_ms))
    yield replace(final, started_at_ms=last.started_at_ms, usage=usage,
                  duration_ms=max(0, (trace.finished_ns - last.start_ns) // 1_000_000))


class _Responses(ResponsesBackend):
    async def sdk_request(self, client, body, **options):
        if body.get("stream"):
            return await super().sdk_request(client, body, **options)
        raw_usage = None

        async def create(**kwargs):
            nonlocal raw_usage
            response = await client.responses.create(**kwargs)
            raw_usage = _field(response, "usage")
            return response

        # Leave request building, retries, parsing and conversation state to nanobot.
        result = await super().sdk_request(SimpleNamespace(responses=SimpleNamespace(create=create)), body, **options)
        result.usage = _wire_usage(result.usage, raw_usage)
        return result

    @staticmethod
    async def consume(events, *, on_response_event=None, **options):
        raw_usage = None

        async def observe(event):
            nonlocal raw_usage
            if (usage := _field(event.get("response"), "usage")) is not None:
                raw_usage = usage
            if on_response_event:
                await on_response_event(event)

        result = await ResponsesBackend.consume(events, on_response_event=observe, **options)
        result.usage = _wire_usage(result.usage, raw_usage)
        return result


class _OpenAIProvider(OpenAICompatProvider):
    @classmethod
    def _extract_usage(cls, response):
        # Both Chat Completions and its stream accumulator call this decoder.
        raw = _field(response, "usage")
        try:
            usage = super()._extract_usage(response)
        except (TypeError, ValueError, OverflowError):
            usage = None
        return _wire_usage(usage, raw)

    async def _safe_chat(self, **kwargs):
        with _track_requests():
            return await super()._safe_chat(**kwargs)

    async def _safe_chat_stream(self, **kwargs):
        with _track_requests():
            return await super()._safe_chat_stream(**kwargs)

    async def _ensure_client(self):
        sdk = await super()._ensure_client()
        hooks = sdk._client.event_hooks
        if _request_started not in hooks["request"]:
            hooks["request"].append(_request_started)
            hooks["response"].append(_response_headers)
        return sdk

    def _record_llm_call(self, response, kwargs, *, observer, usage, started_at_ms, started_at_ns, finished_at_ns, stream):
        reported = response.usage
        run_usage = usage
        if isinstance(reported, _DetailedUsage) and reported.total_tokens == 0:
            if not reported.accounting_complete and usage is not None and usage.estimated_tokens:
                run_usage = _DetailedUsage(**asdict(usage), reasoning_tokens=reported.reasoning_tokens,
                                           accounting_complete=False)
            else:
                run_usage = reported.with_timing(generation_ms=response.generation_ms, ttft_ms=response.ttft_ms)
        trace = _wire_trace.get()
        if trace is not None:
            trace.started_ns, trace.finished_ns = started_at_ns, finished_at_ns
            trace.run_usage = run_usage
        result = super()._record_llm_call(response, kwargs, observer=observer, usage=usage, stream=stream,
                                          started_at_ms=started_at_ms, started_at_ns=started_at_ns, finished_at_ns=finished_at_ns)
        if run_usage is not usage:
            result.usage = run_usage
        return result


def make_provider(config, preset):
    """Use the configured nanobot routes and attach breakdowns on compatible leaves."""
    def make_leaf(item):
        setup = resolve_provider_route(config, preset=item)
        if setup.backend != "openai_compat":
            return factory._make_provider_core(config, preset=item)
        settings = setup.provider_config
        provider = _OpenAIProvider(
            api_key=settings.api_key if settings else None, api_base=config.get_api_base(setup.model, preset=item),
            default_model=setup.model, provider_name=setup.provider_name, spec=setup.spec, model_api=setup.model_api,
            extra_headers=factory._provider_extra_headers(setup.spec, settings),
            extra_body=settings.extra_body if settings else None, extra_query=settings.extra_query if settings else None,
            proxy=config.network.resolve_proxy(settings.use_proxy) if settings else None,
        )
        provider._responses = _Responses()
        provider.generation = item.to_generation_settings()
        return provider

    primary = make_leaf(preset)
    fallbacks = factory._resolve_fallback_presets(config, preset)
    if not fallbacks:
        return primary
    return FallbackProvider(primary=primary, fallback_presets=fallbacks, provider_factory=make_leaf,
                            primary_context_window_tokens=preset.context_window_tokens,
                            fallback_preset_names=[item if isinstance(item, str) else None
                                                   for item in config.agents.defaults.fallback_models])
