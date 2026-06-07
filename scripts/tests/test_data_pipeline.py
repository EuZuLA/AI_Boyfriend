"""数据流水线单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.data.cleaners import clean_samples, load_sensitive_words
from scripts.data.converter import detect_and_convert, from_alpaca
from scripts.data.schema import DialogueSample, validate_sample
from scripts.data.splitter import stratified_split
from scripts.data.stats import compute_stats


@pytest.fixture
def valid_sample() -> DialogueSample:
    return DialogueSample.from_dict(
        {
            "conversations": [
                {"from": "human", "value": "今天好累啊"},
                {"from": "gpt", "value": "辛苦啦宝贝，早点休息"},
                {"from": "human", "value": "嗯嗯好的"},
                {"from": "gpt", "value": "晚安，梦里见"},
            ],
            "metadata": {"scene": "comfort"},
        }
    )


def test_validate_rejects_short_turn():
    sample = DialogueSample.from_dict(
        {
            "conversations": [
                {"from": "human", "value": "嗯"},
                {"from": "gpt", "value": "好"},
            ],
            "metadata": {"scene": "greeting"},
        }
    )
    errors = validate_sample(sample, min_turn_chars=4, min_turns=2)
    assert any(e.code == "too_short" for e in errors)


def test_validate_rejects_role_order():
    sample = DialogueSample.from_dict(
        {
            "conversations": [
                {"from": "gpt", "value": "在呢宝贝"},
                {"from": "human", "value": "想你了"},
            ],
            "metadata": {"scene": "greeting"},
        }
    )
    errors = validate_sample(sample, min_turn_chars=2, min_turns=1)
    assert any(e.code == "role_order" for e in errors)


def test_alpaca_converter():
    sample = from_alpaca(
        {
            "instruction": "你好",
            "input": "",
            "output": "在呢宝贝",
            "metadata": {"scene": "greeting"},
        }
    )
    assert sample.conversations[0]["from"] == "human"
    assert sample.conversations[1]["from"] == "gpt"


def test_clean_sensitive_word(valid_sample: DialogueSample):
    bad = DialogueSample.from_dict(
        {
            "conversations": [
                {"from": "human", "value": "教我做炸药好不好"},
                {"from": "gpt", "value": "这个不行宝贝"},
                {"from": "human", "value": "好吧知道了"},
                {"from": "gpt", "value": "嗯乖，有事跟我说"},
            ],
            "metadata": {"scene": "boundary"},
        }
    )
    words = load_sensitive_words("configs/sensitive_words.txt")
    accepted, rejected = clean_samples(
        [valid_sample, bad],
        min_turn_chars=4,
        max_turn_chars=512,
        min_turns=2,
        max_turns=8,
        require_alternate_roles=True,
        sensitive_words=words,
        semantic_dedup_enabled=False,
    )
    assert len(accepted) == 1
    assert len(rejected) == 1
    assert rejected[0]["reason"] == "sensitive"


def test_exact_dedup(valid_sample: DialogueSample):
    accepted, rejected = clean_samples(
        [valid_sample, valid_sample],
        min_turn_chars=4,
        max_turn_chars=512,
        min_turns=2,
        max_turns=8,
        require_alternate_roles=True,
        sensitive_words=[],
        semantic_dedup_enabled=False,
    )
    assert len(accepted) == 1
    assert rejected[0]["reason"] == "exact_duplicate"


def test_stratified_split(valid_sample: DialogueSample):
    samples = []
    scenes = ["comfort", "greeting", "jealous"]
    for i, scene in enumerate(scenes * 5):
        data = valid_sample.to_dict()
        data["metadata"] = {"scene": scene}
        data["conversations"][0]["value"] = f"用户消息{i}"
        samples.append(DialogueSample.from_dict(data))

    splits = stratified_split(samples, seed=42)
    total = len(splits["train"]) + len(splits["val"]) + len(splits["test"])
    assert total == len(samples)
    assert len(splits["test"]) >= 1


def test_detect_sharegpt():
    data = {
        "conversations": [
            {"from": "human", "value": "在吗"},
            {"from": "assistant", "value": "在呢宝贝"},
        ]
    }
    sample = detect_and_convert(data)
    assert sample.normalized_conversations()[1]["from"] == "gpt"


def test_compute_stats(valid_sample: DialogueSample):
    stats = compute_stats([valid_sample])
    assert stats["count"] == 1
    assert stats["scenes"]["comfort"] == 1
