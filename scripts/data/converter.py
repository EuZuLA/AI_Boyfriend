"""多格式数据转换为 ShareGPT。"""

from __future__ import annotations

from typing import Any

from scripts.data.schema import GPT_ROLE, HUMAN_ROLE, DialogueSample


def from_sharegpt(data: dict[str, Any]) -> DialogueSample:
    return DialogueSample.from_dict(data)


def from_alpaca(data: dict[str, Any]) -> DialogueSample:
    """Alpaca 单轮 instruction/input/output 格式。"""
    instruction = str(data.get("instruction", "")).strip()
    input_text = str(data.get("input", "")).strip()
    output_text = str(data.get("output", "")).strip()

    user_parts = [p for p in [instruction, input_text] if p]
    user_text = "\n".join(user_parts)

    conversations = []
    if user_text:
        conversations.append({"from": HUMAN_ROLE, "value": user_text})
    if output_text:
        conversations.append({"from": GPT_ROLE, "value": output_text})

    metadata = data.get("metadata", {}) or {}
    return DialogueSample(
        conversations=conversations,
        metadata=metadata,
        system=data.get("system"),
        source=data.get("source", "alpaca"),
    )


def from_openai_messages(data: dict[str, Any]) -> DialogueSample:
    """OpenAI messages 格式 [{role, content}, ...]。"""
    role_map = {
        "user": HUMAN_ROLE,
        "assistant": GPT_ROLE,
        "system": "system",
    }
    conversations: list[dict[str, str]] = []
    system_prompt: str | None = None

    for msg in data.get("messages", []):
        role = role_map.get(str(msg.get("role", "")).lower())
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            system_prompt = content
        elif role in {HUMAN_ROLE, GPT_ROLE}:
            conversations.append({"from": role, "value": content})

    return DialogueSample(
        conversations=conversations,
        metadata=data.get("metadata", {}) or {},
        system=system_prompt or data.get("system"),
        source=data.get("source", "openai"),
    )


def to_alpaca(sample: DialogueSample) -> dict[str, Any]:
    conv = sample.normalized_conversations()
    if len(conv) < 2:
        raise ValueError("至少需要一轮 human+gpt 对话")

    result: dict[str, Any] = {
        "instruction": conv[0]["value"],
        "input": "",
        "output": conv[1]["value"],
    }
    if sample.metadata:
        result["metadata"] = sample.metadata
    if sample.system:
        result["system"] = sample.system
    return result


def to_sharegpt(sample: DialogueSample, include_system: bool = True) -> dict[str, Any]:
    result = sample.to_dict()
    if not include_system:
        result.pop("system", None)
    return result


def detect_and_convert(data: dict[str, Any]) -> DialogueSample:
    if "conversations" in data:
        return from_sharegpt(data)
    if "messages" in data:
        return from_openai_messages(data)
    if "instruction" in data and "output" in data:
        return from_alpaca(data)
    raise ValueError("无法识别数据格式，支持 conversations / messages / alpaca")
