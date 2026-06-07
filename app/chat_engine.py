"""对话引擎：加载 LoRA 模型并生成回复。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Generator

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _resolve(path: str | Path) -> str:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return str(p.resolve())


class BoyfriendChatEngine:
    def __init__(self, config_path: str = "configs/chat_config.yaml") -> None:
        config_file = _resolve(config_path)
        with open(config_file, encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        persona_file = _resolve(self.config["persona_file"])
        with open(persona_file, encoding="utf-8") as f:
            persona = yaml.safe_load(f)

        self.system_prompt = (persona.get("system_prompt") or "").strip()
        self.boyfriend_name = persona.get("name", "陆辰")
        self.max_history_turns = int(self.config.get("chat", {}).get("max_history_turns", 6))

        model_args = {
            **_build_model_args(self.config["model"]),
            **self.config.get("generation", {}),
        }

        from llamafactory.chat import ChatModel

        self._model = ChatModel(model_args)

    def _trim_history(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        if self.max_history_turns <= 0:
            return messages
        max_messages = self.max_history_turns * 2
        if len(messages) <= max_messages:
            return messages
        return messages[-max_messages:]

    def chat(self, messages: list[dict[str, str]]) -> str:
        trimmed = self._trim_history(messages)
        responses = self._model.chat(trimmed, system=self.system_prompt)
        if not responses:
            return "（没有生成回复，请重试）"
        return responses[0].response_text.strip()

    def stream_chat(self, messages: list[dict[str, str]]) -> Generator[str, None, None]:
        trimmed = self._trim_history(messages)
        yield from self._model.stream_chat(trimmed, system=self.system_prompt)


def _build_model_args(model_cfg: dict[str, Any]) -> dict[str, Any]:
    args: dict[str, Any] = {}
    for key, value in model_cfg.items():
        if isinstance(value, str) and key.endswith("_path"):
            args[key] = _resolve(value)
        elif isinstance(value, str) and key in {"model_name_or_path", "adapter_name_or_path"}:
            args[key] = _resolve(value)
        else:
            args[key] = value
    return args
