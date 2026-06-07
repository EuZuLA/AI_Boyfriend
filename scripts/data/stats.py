"""数据集统计报告。"""

from __future__ import annotations

from collections import Counter
from typing import Any

from scripts.data.schema import GPT_ROLE, HUMAN_ROLE, DialogueSample


def compute_stats(samples: list[DialogueSample]) -> dict[str, Any]:
    if not samples:
        return {"count": 0}

    scene_counter: Counter[str] = Counter()
    human_lens: list[int] = []
    gpt_lens: list[int] = []
    turn_counts: list[int] = []

    for sample in samples:
        scene_counter[sample.scene()] += 1
        conv = sample.normalized_conversations()
        turn_counts.append(sum(1 for t in conv if t["from"] == HUMAN_ROLE))
        for turn in conv:
            if turn["from"] == HUMAN_ROLE:
                human_lens.append(len(turn["value"]))
            elif turn["from"] == GPT_ROLE:
                gpt_lens.append(len(turn["value"]))

    def _summary(values: list[int]) -> dict[str, float | int]:
        if not values:
            return {"min": 0, "max": 0, "avg": 0.0}
        return {
            "min": min(values),
            "max": max(values),
            "avg": round(sum(values) / len(values), 2),
        }

    return {
        "count": len(samples),
        "scenes": dict(scene_counter),
        "turns_per_sample": _summary(turn_counts),
        "human_turn_chars": _summary(human_lens),
        "gpt_turn_chars": _summary(gpt_lens),
    }


def format_stats_report(stats: dict[str, Any], title: str = "数据集统计") -> str:
    lines = [f"=== {title} ===", f"样本数: {stats.get('count', 0)}"]

    scenes = stats.get("scenes", {})
    if scenes:
        lines.append("\n场景分布:")
        for scene, count in sorted(scenes.items(), key=lambda x: (-x[1], x[0])):
            lines.append(f"  - {scene}: {count}")

    for key, label in [
        ("turns_per_sample", "每样本轮数"),
        ("human_turn_chars", "用户轮字数"),
        ("gpt_turn_chars", "男友轮字数"),
    ]:
        section = stats.get(key)
        if section:
            lines.append(
                f"\n{label}: min={section['min']}, max={section['max']}, avg={section['avg']}"
            )

    return "\n".join(lines)
