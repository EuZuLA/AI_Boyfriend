"""数据清洗与敏感词过滤。"""

from __future__ import annotations

import hashlib
import re
from difflib import SequenceMatcher
from pathlib import Path

from scripts.data.io_utils import resolve_path
from scripts.data.schema import DialogueSample, ValidationError, validate_sample


def load_sensitive_words(path: str | Path) -> list[str]:
    file_path = resolve_path(path)
    if not file_path.exists():
        return []
    words: list[str] = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            words.append(text)
    return words


def contains_sensitive_text(text: str, sensitive_words: list[str]) -> str | None:
    lowered = text.lower()
    for word in sensitive_words:
        if word.lower() in lowered:
            return word
    return None


def check_sensitive(sample: DialogueSample, sensitive_words: list[str]) -> str | None:
    for turn in sample.normalized_conversations():
        hit = contains_sensitive_text(turn["value"], sensitive_words)
        if hit:
            return hit
    if sample.system:
        hit = contains_sensitive_text(sample.system, sensitive_words)
        if hit:
            return hit
    return None


def exact_dedup_key(sample: DialogueSample) -> str:
    return hashlib.md5(sample.fingerprint().encode("utf-8")).hexdigest()


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def semantic_dedup(
    samples: list[DialogueSample],
    threshold: float = 0.95,
) -> tuple[list[DialogueSample], list[tuple[DialogueSample, str]]]:
    """基于文本相似度的轻量语义去重。"""
    kept: list[DialogueSample] = []
    rejected: list[tuple[DialogueSample, str]] = []

    for sample in samples:
        fp = sample.fingerprint()
        duplicate = False
        for existing in kept:
            if similarity(fp, existing.fingerprint()) >= threshold:
                rejected.append((sample, f"语义重复（相似度>={threshold}）"))
                duplicate = True
                break
        if not duplicate:
            kept.append(sample)

    return kept, rejected


def clean_samples(
    samples: list[DialogueSample],
    *,
    min_turn_chars: int,
    max_turn_chars: int,
    min_turns: int,
    max_turns: int,
    require_alternate_roles: bool,
    sensitive_words: list[str],
    exact_dedup: bool = True,
    semantic_dedup_enabled: bool = True,
    semantic_threshold: float = 0.95,
) -> tuple[list[DialogueSample], list[dict]]:
    """清洗样本，返回（通过列表，拒绝记录列表）。"""
    accepted: list[DialogueSample] = []
    rejected: list[dict] = []
    seen_hashes: set[str] = set()

    for idx, sample in enumerate(samples):
        errors = validate_sample(
            sample,
            min_turn_chars=min_turn_chars,
            max_turn_chars=max_turn_chars,
            min_turns=min_turns,
            max_turns=max_turns,
            require_alternate_roles=require_alternate_roles,
        )
        if errors:
            rejected.append(
                {
                    "index": idx,
                    "reason": "validation",
                    "details": [e.message for e in errors],
                    "sample": sample.to_dict(),
                }
            )
            continue

        sensitive_hit = check_sensitive(sample, sensitive_words)
        if sensitive_hit:
            rejected.append(
                {
                    "index": idx,
                    "reason": "sensitive",
                    "details": [f"命中敏感词: {sensitive_hit}"],
                    "sample": sample.to_dict(),
                }
            )
            continue

        if exact_dedup:
            key = exact_dedup_key(sample)
            if key in seen_hashes:
                rejected.append(
                    {
                        "index": idx,
                        "reason": "exact_duplicate",
                        "details": ["精确重复"],
                        "sample": sample.to_dict(),
                    }
                )
                continue
            seen_hashes.add(key)

        accepted.append(sample)

    if semantic_dedup_enabled and accepted:
        accepted, semantic_rejected = semantic_dedup(accepted, threshold=semantic_threshold)
        for sample, reason in semantic_rejected:
            rejected.append(
                {
                    "index": -1,
                    "reason": "semantic_duplicate",
                    "details": [reason],
                    "sample": sample.to_dict(),
                }
            )

    return accepted, rejected


def normalize_whitespace(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_sample(sample: DialogueSample) -> DialogueSample:
    conv = []
    for turn in sample.normalized_conversations():
        conv.append({"from": turn["from"], "value": normalize_whitespace(turn["value"])})
    system = normalize_whitespace(sample.system) if sample.system else None
    return DialogueSample(
        conversations=conv,
        metadata=dict(sample.metadata),
        system=system,
        source=sample.source,
    )
