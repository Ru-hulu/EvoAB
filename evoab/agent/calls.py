"""Image transport encoding, OpenAI tool schema conversion, and round log helpers."""

from __future__ import annotations

import base64
import io
from typing import Any

from evoab.runtime import ToolExecutor

_MODEL_IMAGE_JPEG_QUALITY = 85


def encode_model_image(
    data: bytes,
    mime_type: str = "image/png",
    *,
    quality: int = _MODEL_IMAGE_JPEG_QUALITY,
) -> tuple[bytes, str]:
    """Compress opaque RGB PNG bytes to same-resolution JPEG for model transport.

    Keeping the exact original pixel grid preserves pixel-to-calibration alignment
    for ``locate`` while reducing inline base64 payloads ~5-8x so transport
    budgets never trigger lossy dynamic downscaling.
    """
    if mime_type != "image/png" or not data:
        return data, mime_type
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            if getattr(img, "is_animated", False) is True:
                return data, mime_type
            if "A" in img.getbands() or "transparency" in img.info:
                return data, mime_type
            rgb = img.convert("RGB") if img.mode != "RGB" else img
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            encoded = buf.getvalue()
            if len(encoded) < len(data):
                return encoded, "image/jpeg"
    except Exception:  # noqa: BLE001 - fall back to original bytes on any decode issue.
        pass
    return data, mime_type


def build_image_content_blocks(
    data: bytes,
    mime_type: str,
    name: str = "image",
    caption: str | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI Chat Completions multimodal content blocks for one image."""
    encoded = base64.b64encode(data).decode("ascii")
    label = caption or name
    blocks: list[dict[str, Any]] = []
    if label:
        blocks.append({"type": "text", "text": label})
    blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}})
    return blocks


class ImageInbox:
    """Images returned by tools, delivered as one user message before the next model request.

    Chat Completions tool messages are text-only; gateways flatten image parts in
    them to base64 text, which the model cannot see and which costs ~100k tokens.
    """

    def __init__(self, *, suppress_tools: frozenset[str] = frozenset()):
        self.pending: list[dict[str, Any]] = []
        self.suppress_tools = suppress_tools

    def add(self, call: str, images) -> str:
        if call in self.suppress_tools:
            return "Current camera images are attached in this turn's current_observation."
        for image in images:
            data, mime = encode_model_image(image.data, image.mime_type)
            self.pending += build_image_content_blocks(
                data,
                mime,
                image.name or "image",
                image.caption or f"(from {call}: {image.name or 'camera'})",
            )
        return f"{len(images)} image(s) from this call are attached in the next user message."

    def drain(self) -> list[dict[str, Any]]:
        if not self.pending:
            return []
        blocks, self.pending = self.pending, []
        return [{"role": "user", "content": [{"type": "text", "text": "Images returned by the previous tool calls:"}, *blocks]}]


def openai_tool_schemas(executor: ToolExecutor) -> list[dict[str, Any]]:
    """Convert EvoAB tool specifications into OpenAI Chat Completions tool definitions."""
    tools = []
    for spec in executor.get_tool_schemas():
        tools.append({
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec.get("description") or "",
                "parameters": spec.get("input_schema") or spec.get("parameters") or {"type": "object", "properties": {}},
            },
        })
    return tools


def scrub_content(content: Any) -> Any:
    """Replace inline base64 images before persisting round diagnostics to disk."""
    if isinstance(content, list):
        return [
            {"type": "image", "omitted": True}
            if isinstance(block, dict) and block.get("type") in ("image_url", "image")
            else block
            for block in content
        ]
    return content
