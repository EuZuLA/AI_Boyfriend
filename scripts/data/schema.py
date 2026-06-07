"""ShareGPT 数据结构与校验。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


HUMAN_ROLE = "human"
GPT_ROLE = "gpt"
GPT_ALIASES = {"gpt", "assistant", "bot"}


@dataclass
class ValidationError:
    code: str
    message: str


@dataclass
class DialogueSample:
    conversations: list[dict[str, str]]
    metadata: dict[str, Any] = field(default_factory=dict)
    system: str | None = None
    source: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DialogueSample:
        return cls(
            conversations=data.get("conversations", []),
            metadata=data.get("metadata", {}) or {},
            system=data.get("system"),
            source=data.get("source"),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"conversations": self.conversations}
        if self.metadata:
            result["metadata"] = self.metadata
        if self.system:
            result["system"] = self.system
        if self.source:
            result["source"] = self.source
        return result

    def normalized_conversations(self) -> list[dict[str, str]]:
        normalized: list[dict[str, str]] = []
        for turn in self.conversations:
            role = str(turn.get("from", "")).strip().lower()
            value = str(turn.get("value", "")).strip()
            if role in GPT_ALIASES:
                role = GPT_ROLE
            normalized.append({"from": role, "value": value})
        return normalized

    def turn_pairs(self) -> int:
        """human+gpt 交替一轮，返回 human 轮数。"""
        conv = self.normalized_conversations()
        return sum(1 for i, t in enumerate(conv) if t["from"] == HUMAN_ROLE and i % 2 == 0)

    def fingerprint(self) -> str:
        """用于精确去重的文本指纹。"""
        parts: list[str] = []
        for turn in self.normalized_conversations():
            parts.append(f"{turn['from']}:{turn['value']}")
        return "||".join(parts)

    def scene(self) -> str:
        return str(self.metadata.get("scene", "unknown"))


def validate_sample(
    sample: DialogueSample,
    *,
    min_turn_chars: int = 4,
    max_turn_chars: int = 512,
    min_turns: int = 2,
    max_turns: int = 8,
    require_alternate_roles: bool = True,
) -> list[ValidationError]:
    errors: list[ValidationError] = []
    conv = sample.normalized_conversations()

    if not conv:
        errors.append(ValidationError("empty", "conversations 为空"))
        return errors

    human_turns = 0
    for idx, turn in enumerate(conv):
        role = turn["from"]
        value = turn["value"]

        if not value:
            errors.append(ValidationError("empty_value", f"第 {idx + 1} 轮内容为空"))
            continue

        if role not in {HUMAN_ROLE, GPT_ROLE}:
            errors.append(ValidationError("invalid_role", f"第 {idx + 1} 轮角色非法: {role}"))

        if len(value) < min_turn_chars:
            errors.append(
                ValidationError("too_short", f"第 {idx + 1} 轮过短（<{min_turn_chars} 字）")
            )
        if len(value) > max_turn_chars:
            errors.append(
                ValidationError("too_long", f"第 {idx + 1} 轮过长（>{max_turn_chars} 字）")
            )

        if role == HUMAN_ROLE:
            human_turns += 1

        if require_alternate_roles:
            expected = HUMAN_ROLE if idx % 2 == 0 else GPT_ROLE
            if role != expected:
                errors.append(
                    ValidationError(
                        "role_order",
                        f"第 {idx + 1} 轮角色顺序错误，期望 {expected}，实际 {role}",
                    )
                )

    if human_turns < min_turns:
        errors.append(ValidationError("too_few_turns", f"轮数不足（<{min_turns}）"))
    if human_turns > max_turns:
        errors.append(ValidationError("too_many_turns", f"轮数过多（>{max_turns}）"))

    return errors
