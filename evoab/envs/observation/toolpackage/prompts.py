"""Hybrid target-prompt resolution: task registry -> VLM / rule auto-extraction."""
from __future__ import annotations

import base64
import json
import os
import re
import time
from typing import Any

import httpx

from evoab.records.artifacts.usage import empty_usage, normalize_usage, record_run_llm_call
from evoab.records.telemetry.logging import get_logger

from .config import AutoPromptConfig, TargetConfig, TargetsConfig
from .contracts import TargetSpec

logger = get_logger("observation.toolpackage.prompts")

# Action verbs, prepositions, quantifiers and generic filler words removed by the rule extractor.
_STOPWORDS = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "its", "their",
    "and", "or", "then", "into", "onto", "in", "on", "at", "to", "from", "of", "for",
    "with", "by", "up", "down", "out", "off", "over", "under", "inside", "outside",
    "between", "next", "near", "beside", "behind", "front", "above", "below", "around",
    "together", "apart", "back", "away", "it", "them", "they", "there", "here",
    "one", "two", "three", "four", "five", "all", "both", "each", "every", "some", "any",
    "first", "second", "third", "last", "other", "another",
    "pick", "place", "put", "stack", "grasp", "grab", "move", "push", "pull", "lift",
    "drop", "open", "close", "turn", "rotate", "pour", "press", "click", "insert",
    "arrange", "sort", "align", "fold", "unfold", "wipe", "clean", "sweep", "hang",
    "take", "bring", "carry", "hold", "set", "make", "keep", "slide", "flip", "stand",
    "upright", "carefully", "gently", "slowly", "neatly", "properly", "robot", "arm",
    "arms", "gripper", "hand", "hands", "left", "right", "top", "bottom", "middle",
    "center", "side", "using", "use", "then", "after", "before", "while", "until",
})

_CLAUSE_SPLIT = re.compile(
    r"\b(?:and|then|into|onto|in|on|at|to|from|with|by|over|under|inside|outside|"
    r"between|next\s+to|near|beside|behind|in\s+front\s+of|above|below|of|for)\b|[,.;:!?()]+",
    re.IGNORECASE,
)

_LEADING_VERBS = re.compile(
    r"^(?:please\s+)?(?:pick\s+up|put\s+down|take\s+out|set\s+down|place|put|stack|"
    r"grasp|grab|move|push|pull|lift|drop|open|close|turn\s+on|turn\s+off|turn|rotate|"
    r"pour|press|insert|arrange|sort|align|fold|wipe|clean|sweep|hang|take|bring|carry|"
    r"hold|slide|flip|stand)\s+",
    re.IGNORECASE,
)


def _singularize_tail(phrase: str) -> str:
    """Keep simple plural nouns usable as SAM3 singular prompts when unambiguous."""
    words = phrase.split()
    if not words:
        return phrase
    tail = words[-1]
    if len(tail) > 4 and tail.endswith("ies"):
        words[-1] = tail[:-3] + "y"
    elif len(tail) > 3 and tail.endswith("s") and not tail.endswith(("ss", "us", "is", "cheese")):
        words[-1] = tail[:-1]
    return " ".join(words)


def extract_prompts_by_rule(instruction: str, *, max_targets: int = 6) -> list[TargetSpec]:
    """Deterministic offline noun-phrase extractor from a task instruction."""
    if not instruction or not instruction.strip():
        return []
    seen: set[str] = set()
    targets: list[TargetSpec] = []
    for raw_clause in _CLAUSE_SPLIT.split(instruction):
        clause = _LEADING_VERBS.sub("", raw_clause.strip())
        tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", clause)]
        while tokens and tokens[0] in _STOPWORDS:
            tokens.pop(0)
        while tokens and tokens[-1] in _STOPWORDS:
            tokens.pop()
        if not tokens:
            continue
        # Drop any remaining pure stopwords inside a short fragment, keeping adjectives + nouns.
        filtered = [tok for tok in tokens if tok not in _STOPWORDS]
        if not filtered:
            continue
        # Cap phrase length to avoid feeding entire sentences into SAM3.
        phrase = _singularize_tail(" ".join(filtered[:4]))
        if not phrase or phrase in seen:
            continue
        seen.add(phrase)
        targets.append(TargetSpec(label=phrase, prompt=phrase, source="auto_rule"))
        if len(targets) >= max_targets:
            break
    return targets


class _VLMPromptParseError(ValueError):
    """Raised when an HTTP 200 VLM response returns malformed target JSON after spending tokens."""

    def __init__(self, message: str, usage_meta: dict[str, Any]):
        super().__init__(message)
        self.usage_meta = usage_meta


def extract_prompts_by_vlm(
    instruction: str,
    config: AutoPromptConfig,
    *,
    first_frame_png: bytes | None = None,
) -> tuple[list[TargetSpec], dict[str, Any]]:
    """Call an OpenAI-compatible VLM/LLM once at episode start and return ``(targets, usage_meta)``."""
    if not config.vlm_base_url or not config.vlm_model:
        raise ValueError("VLM prompt extraction requires vlm_base_url and vlm_model")
    api_key = os.environ.get(config.vlm_api_key_env, "")
    if not api_key:
        raise ValueError(f"Missing VLM credential environment variable: {config.vlm_api_key_env}")

    user_content: list[dict[str, Any]] = [{
        "type": "text",
        "text": (
            f"Robot task instruction: {instruction}\n"
            f"List up to {config.max_targets} distinct physical target objects or receptacles "
            "that a segmentation model (SAM3) should detect in the camera views. "
            "Exclude the robot arms, grippers, table background unless referenced as a target, "
            "and abstract words. Respond ONLY with a JSON object: "
            '{"targets": [{"label": "short_id", "prompt": "concise visual phrase"}]}'
        ),
    }]
    if config.include_first_frame and first_frame_png:
        b64 = base64.b64encode(first_frame_png).decode("ascii")
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })

    url = config.vlm_base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": config.vlm_model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "You extract concise visual detection prompts for robot manipulation."},
            {"role": "user", "content": user_content},
        ],
    }
    started = time.monotonic()
    wall_ms = time.time_ns() // 1_000_000
    raw_usage = None
    try:
        response = httpx.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=config.vlm_timeout_s,
        )
        response.raise_for_status()
        body = response.json()
        raw_usage = body.get("usage") if isinstance(body, dict) else None
    finally:
        record_run_llm_call({"started_at_ms": wall_ms, "duration_ms": (time.monotonic() - started) * 1000,
                             "provider": "openai-compatible", "model": config.vlm_model, "usage": raw_usage})
    try:
        usage_counts = normalize_usage(raw_usage, requests=1)
    except Exception:  # noqa: BLE001 - malformed usage fields must not discard extracted targets
        usage_counts = normalize_usage(None, requests=1)
    meta: dict[str, Any] = {
        "strategy": "vlm",
        "model": config.vlm_model,
        "elapsed_s": round(time.monotonic() - started, 3),
        **usage_counts,
    }
    try:
        content = body["choices"][0]["message"]["content"]
        parsed = _parse_json_object(content)
        items = parsed.get("targets") if isinstance(parsed, dict) else None
        if not isinstance(items, list):
            raise ValueError("VLM response missing 'targets' list")
    except Exception as error:
        raise _VLMPromptParseError(str(error), meta) from error

    seen: set[str] = set()
    result: list[TargetSpec] = []
    for item in items:
        if isinstance(item, str):
            label = prompt = item.strip()
        elif isinstance(item, dict):
            prompt = str(item.get("prompt") or item.get("label") or "").strip()
            label = str(item.get("label") or prompt).strip()
        else:
            continue
        key = prompt.lower()
        if not prompt or key in seen:
            continue
        seen.add(key)
        result.append(TargetSpec(label=label, prompt=prompt, source="auto_vlm"))
        if len(result) >= config.max_targets:
            break
    return result, meta


def _parse_json_object(text: str) -> Any:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    return json.loads(cleaned)


def _from_config(items: list[TargetConfig], *, source: str) -> list[TargetSpec]:
    return [
        TargetSpec(
            label=item.label,
            prompt=item.effective_prompt(),
            mesh_path=item.mesh_path,
            mesh_id=item.mesh_id,
            color=item.color,
            min_score=item.min_score,
            source=source,
        )
        for item in items
    ]


def resolve_targets_with_metadata(
    *,
    task: str,
    instruction: str,
    targets_config: TargetsConfig,
    auto_prompt: AutoPromptConfig,
    first_frame_png: bytes | None = None,
) -> tuple[tuple[TargetSpec, ...], dict[str, Any]]:
    """Resolve episode target prompts and return ``(targets, prompt_usage_metadata)``."""
    if task and task in targets_config.by_task and targets_config.by_task[task]:
        return tuple(_from_config(targets_config.by_task[task], source=f"task_config:{task}")), {
            "strategy": "task_config", **empty_usage(),
        }
    # Also match normalized task basename (e.g. "suite/task_name" -> "task_name").
    short_task = task.rsplit("/", 1)[-1] if task else ""
    if short_task and short_task in targets_config.by_task and targets_config.by_task[short_task]:
        return tuple(_from_config(targets_config.by_task[short_task], source=f"task_config:{short_task}")), {
            "strategy": "task_config", **empty_usage(),
        }
    if targets_config.default:
        return tuple(_from_config(targets_config.default, source="default_config")), {
            "strategy": "default_config", **empty_usage(),
        }
    if not auto_prompt.enabled:
        return (), {"strategy": "disabled", **empty_usage()}

    spent_vlm_meta: dict[str, Any] | None = None
    if auto_prompt.strategy in ("vlm", "hybrid"):
        has_vlm = bool(
            auto_prompt.vlm_base_url
            and auto_prompt.vlm_model
            and os.environ.get(auto_prompt.vlm_api_key_env)
        )
        if has_vlm:
            try:
                extracted, meta = extract_prompts_by_vlm(
                    instruction, auto_prompt, first_frame_png=first_frame_png
                )
                if extracted:
                    return tuple(extracted), meta
                spent_vlm_meta = meta
            except Exception as error:
                if auto_prompt.strategy == "vlm":
                    raise
                if isinstance(error, _VLMPromptParseError):
                    spent_vlm_meta = error.usage_meta
                logger.warning("VLM auto-prompt failed, falling back to rule extractor: %s", error)
        elif auto_prompt.strategy == "vlm":
            raise ValueError(
                "auto_prompt.strategy='vlm' requires vlm_base_url, vlm_model and credential env "
                f"{auto_prompt.vlm_api_key_env}"
            )

    fallback_text = instruction or short_task.replace("_", " ")
    fallback_meta = (
        {**spent_vlm_meta, "strategy": "hybrid_rule_fallback"}
        if spent_vlm_meta is not None
        else {"strategy": "rule", **empty_usage()}
    )
    return tuple(extract_prompts_by_rule(fallback_text, max_targets=auto_prompt.max_targets)), fallback_meta


def resolve_targets(
    *,
    task: str,
    instruction: str,
    targets_config: TargetsConfig,
    auto_prompt: AutoPromptConfig,
    first_frame_png: bytes | None = None,
) -> tuple[TargetSpec, ...]:
    """Resolve episode target prompts: explicit task config -> default -> VLM/rule auto-extraction."""
    targets, _ = resolve_targets_with_metadata(
        task=task,
        instruction=instruction,
        targets_config=targets_config,
        auto_prompt=auto_prompt,
        first_frame_png=first_frame_png,
    )
    return targets
