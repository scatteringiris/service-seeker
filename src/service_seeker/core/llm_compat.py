"""Compatibility adapter for OpenAI Chat Completions & Responses API tool calling.

OpenAI GPT-6.x reasoning models (`gpt-6.2-sol`, `gpt-6.3-astra`) require the `/v1/responses`
endpoint for function tools with reasoning enabled. This helper transparently routes `gpt-6*`
tool-calling turns through `client.responses.create(...)` while returning a ChatCompletion-shaped
object (`resp.choices[0].message.content` & `.tool_calls`), so all channel drivers work seamlessly
across GPT-5.x and GPT-6.x models without rewriting their tool schemas or message loops.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


def _convert_messages_to_responses_input(
    messages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    instructions_parts: list[str] = []
    items: list[dict[str, Any]] = []

    for msg in messages:
        role = str(msg.get("role") or "")
        content = msg.get("content")

        if role == "system":
            if isinstance(content, str) and content.strip():
                instructions_parts.append(content.strip())
            continue

        if role == "developer":
            if isinstance(content, str) and content.strip():
                items.append({"role": "developer", "content": content})
            continue

        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": str(msg.get("tool_call_id") or ""),
                    "output": content if isinstance(content, str) else str(content or ""),
                }
            )
            continue

        if role == "assistant":
            if isinstance(content, str) and content.strip():
                items.append({"role": "assistant", "content": content})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                items.append(
                    {
                        "type": "function_call",
                        "call_id": str(tc.get("id") or ""),
                        "name": str(fn.get("name") or ""),
                        "arguments": str(fn.get("arguments") or "{}"),
                    }
                )
            continue

        if role == "user":
            if isinstance(content, list):
                converted_parts: list[dict[str, Any]] = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype == "text":
                        converted_parts.append(
                            {"type": "input_text", "text": str(part.get("text") or "")}
                        )
                    elif ptype == "image_url":
                        img = part.get("image_url")
                        url = img.get("url", "") if isinstance(img, dict) else str(img or "")
                        if url:
                            converted_parts.append({"type": "input_image", "image_url": url})
                if converted_parts:
                    items.append({"role": "user", "content": converted_parts})
            else:
                items.append({"role": "user", "content": str(content or "")})

    return "\n\n".join(instructions_parts), items


def _convert_tools_to_responses_format(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function") or {}
        if not fn.get("name"):
            continue
        converted.append(
            {
                "type": "function",
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return converted


async def create_tool_completion(
    client: Any,
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float | None = None,
    reasoning_effort: str = "low",
) -> Any:
    """Invoke OpenAI tool-calling completion using Responses API for GPT-6.x and Chat Completions otherwise."""
    if (
        model.startswith("gpt-6")
        and not model.startswith("gpt-6-luna")
        and hasattr(client, "responses")
    ):
        instructions, input_items = _convert_messages_to_responses_input(messages)
        resp_tools = _convert_tools_to_responses_format(tools)
        kwargs: dict[str, Any] = {
            "model": model,
            "input": input_items,
            "tools": resp_tools,
            "reasoning": {"effort": reasoning_effort},
        }
        if instructions:
            kwargs["instructions"] = instructions
        resp = await client.responses.create(**kwargs)

        text_parts: list[str] = []
        tool_calls: list[Any] = []
        for out_item in getattr(resp, "output", None) or []:
            otype = getattr(out_item, "type", "")
            if otype == "function_call":
                tool_calls.append(
                    SimpleNamespace(
                        id=str(getattr(out_item, "call_id", "") or ""),
                        type="function",
                        function=SimpleNamespace(
                            name=str(getattr(out_item, "name", "") or ""),
                            arguments=str(getattr(out_item, "arguments", "") or "{}"),
                        ),
                    )
                )
            elif otype == "message":
                for cpart in getattr(out_item, "content", None) or []:
                    if getattr(cpart, "type", "") in ("output_text", "text"):
                        txt = getattr(cpart, "text", "")
                        if txt:
                            text_parts.append(str(txt))

        msg = SimpleNamespace(content="\n".join(text_parts), tool_calls=tool_calls)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    create_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
    }
    if model.startswith(("gpt-6-luna", "gpt-5.6")):
        create_kwargs["reasoning_effort"] = "none"
    elif temperature is not None and not model.startswith("gpt-5"):
        create_kwargs["temperature"] = temperature
    return await client.chat.completions.create(**create_kwargs)
