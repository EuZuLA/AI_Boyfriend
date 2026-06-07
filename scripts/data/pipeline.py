"""数据清洗与划分流水线。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.cleaners import clean_samples, load_sensitive_words, normalize_sample
from scripts.data.converter import detect_and_convert, to_sharegpt
from scripts.data.io_utils import load_jsonl, load_yaml, resolve_path, write_jsonl
from scripts.data.schema import DialogueSample
from scripts.data.splitter import stratified_split
from scripts.data.stats import compute_stats, format_stats_report


def load_raw_records(raw_paths: list[str]) -> list[DialogueSample]:
    samples: list[DialogueSample] = []
    for raw_path in raw_paths:
        path = resolve_path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"原始数据不存在: {path}")
        for record in load_jsonl(path):
            sample = detect_and_convert(record)
            samples.append(normalize_sample(sample))
    return samples


def attach_system_prompt(samples: list[DialogueSample], persona_file: str) -> list[DialogueSample]:
    persona = load_yaml(persona_file)
    system_prompt = (persona.get("system_prompt") or "").strip()
    if not system_prompt:
        return samples

    enriched: list[DialogueSample] = []
    for sample in samples:
        if sample.system:
            enriched.append(sample)
        else:
            enriched.append(
                DialogueSample(
                    conversations=sample.conversations,
                    metadata=sample.metadata,
                    system=system_prompt,
                    source=sample.source,
                )
            )
    return enriched


def run_pipeline(config_path: str, raw_files: list[str] | None = None) -> dict:
    config = load_yaml(config_path)
    paths = config.get("paths", {})
    cleaning = config.get("cleaning", {})
    dedup = config.get("dedup", {})
    split_cfg = config.get("split", {})
    output_cfg = config.get("output", {})

    raw_dir = resolve_path(paths.get("raw_dir", "data/raw"))
    processed_dir = resolve_path(paths.get("processed_dir", "data/processed"))
    rejected_dir = resolve_path(paths.get("rejected_dir", "data/processed/rejected"))

    if raw_files:
        raw_paths = [resolve_path(p) for p in raw_files]
    else:
        raw_paths = sorted(raw_dir.glob("*.jsonl"))

    if not raw_paths:
        raise FileNotFoundError(f"未找到原始 jsonl 文件: {raw_dir}")

    samples = load_raw_records([str(p) for p in raw_paths])
    sensitive_words = load_sensitive_words(
        config.get("sensitive_words_file", "configs/sensitive_words.txt")
    )

    accepted, rejected = clean_samples(
        samples,
        min_turn_chars=cleaning.get("min_turn_chars", 4),
        max_turn_chars=cleaning.get("max_turn_chars", 512),
        min_turns=cleaning.get("min_turns", 2),
        max_turns=cleaning.get("max_turns", 8),
        require_alternate_roles=cleaning.get("require_alternate_roles", True),
        sensitive_words=sensitive_words,
        exact_dedup=dedup.get("exact", True),
        semantic_dedup_enabled=dedup.get("semantic", True),
        semantic_threshold=dedup.get("semantic_threshold", 0.95),
    )

    if output_cfg.get("include_system", True):
        persona_file = output_cfg.get("persona_file", "configs/persona.yaml")
        accepted = attach_system_prompt(accepted, persona_file)

    splits = stratified_split(
        accepted,
        train_ratio=split_cfg.get("train_ratio", 0.9),
        val_ratio=split_cfg.get("val_ratio", 0.05),
        test_ratio=split_cfg.get("test_ratio", 0.05),
        seed=split_cfg.get("seed", 42),
        stratify_by=split_cfg.get("stratify_by", "scene"),
    )

    include_system = output_cfg.get("include_system", True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)

    output_files: dict[str, str] = {}
    for split_name, split_samples in splits.items():
        records = [to_sharegpt(s, include_system=include_system) for s in split_samples]
        out_path = processed_dir / f"{split_name}.jsonl"
        write_jsonl(out_path, records)
        output_files[split_name] = str(out_path)

    rejected_path = rejected_dir / "rejected.jsonl"
    write_jsonl(rejected_path, rejected)

    stats_report = {
        "raw_count": len(samples),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "splits": {name: compute_stats(items) for name, items in splits.items()},
    }
    stats_path = processed_dir / "stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_report, f, ensure_ascii=False, indent=2)

    return {
        "output_files": output_files,
        "rejected_file": str(rejected_path),
        "stats_file": str(stats_path),
        "stats_report": stats_report,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="AI男友数据清洗与划分流水线")
    parser.add_argument(
        "--config",
        default="configs/data_config.yaml",
        help="数据配置文件路径",
    )
    parser.add_argument(
        "--input",
        nargs="*",
        help="指定原始 jsonl 文件，默认读取 data/raw/*.jsonl",
    )
    args = parser.parse_args()

    result = run_pipeline(args.config, raw_files=args.input)

    print("清洗完成")
    print(f"  原始: {result['stats_report']['raw_count']}")
    print(f"  通过: {result['stats_report']['accepted_count']}")
    print(f"  拒绝: {result['stats_report']['rejected_count']}")
    print("\n输出文件:")
    for split_name, path in result["output_files"].items():
        print(f"  - {split_name}: {path}")
    print(f"  - rejected: {result['rejected_file']}")
    print(f"  - stats: {result['stats_file']}")

    for split_name, split_stats in result["stats_report"]["splits"].items():
        print()
        print(format_stats_report(split_stats, title=f"{split_name} 集"))


if __name__ == "__main__":
    main()
