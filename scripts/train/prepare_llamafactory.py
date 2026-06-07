"""将 processed 数据导出为 LLaMA-Factory 可读格式。"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.io_utils import load_jsonl, resolve_path, write_jsonl


def export_split(
    source: Path,
    target: Path,
    *,
    strip_metadata: bool = False,
) -> int:
    records = load_jsonl(source)
    if strip_metadata:
        cleaned = []
        for row in records:
            item = {
                "conversations": row["conversations"],
            }
            if row.get("system"):
                item["system"] = row["system"]
            cleaned.append(item)
        records = cleaned
    write_jsonl(target, records)
    return len(records)


def sync_to_llamafactory_repo(target_dir: Path, llamafactory_data_dir: Path) -> None:
    """可选：同步到 third_party/LLaMA-Factory/data/。"""
    if not llamafactory_data_dir.exists():
        return

    for name in ("boyfriend_train.jsonl", "boyfriend_eval.jsonl", "dataset_info.json"):
        src = target_dir / name
        if src.exists():
            shutil.copy2(src, llamafactory_data_dir / name)

    info_path = llamafactory_data_dir / "dataset_info.json"
    if info_path.exists():
        with open(info_path, encoding="utf-8") as f:
            registry = json.load(f)
        with open(target_dir / "dataset_info.json", encoding="utf-8") as f:
            ours = json.load(f)
        registry.update(ours)
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(registry, f, ensure_ascii=False, indent=2)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="准备 LLaMA-Factory 训练数据")
    parser.add_argument(
        "--train",
        default="data/processed/train.jsonl",
        help="训练集路径",
    )
    parser.add_argument(
        "--eval",
        default="data/processed/test.jsonl",
        help="验证集路径（当前 val 为空时用 test）",
    )
    parser.add_argument(
        "--output-dir",
        default="data/llamafactory",
        help="LLaMA-Factory dataset_dir",
    )
    parser.add_argument(
        "--strip-metadata",
        action="store_true",
        help="移除 metadata 字段，仅保留 conversations/system",
    )
    parser.add_argument(
        "--sync-llamafactory",
        action="store_true",
        help="同步到 third_party/LLaMA-Factory/data/",
    )
    args = parser.parse_args()

    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_src = resolve_path(args.train)
    eval_src = resolve_path(args.eval)
    if not train_src.exists():
        raise FileNotFoundError(f"训练集不存在: {train_src}")
    if not eval_src.exists():
        raise FileNotFoundError(f"验证集不存在: {eval_src}")

    train_count = export_split(
        train_src,
        output_dir / "boyfriend_train.jsonl",
        strip_metadata=args.strip_metadata,
    )
    eval_count = export_split(
        eval_src,
        output_dir / "boyfriend_eval.jsonl",
        strip_metadata=args.strip_metadata,
    )

    dataset_info_src = resolve_path("configs/llamafactory/dataset_info.json")
    shutil.copy2(dataset_info_src, output_dir / "dataset_info.json")

    if args.sync_llamafactory:
        sync_to_llamafactory_repo(
            output_dir,
            resolve_path("third_party/LLaMA-Factory/data"),
        )

    print("LLaMA-Factory 数据准备完成")
    print(f"  目录: {output_dir}")
    print(f"  训练集: boyfriend_train.jsonl ({train_count} 条)")
    print(f"  验证集: boyfriend_eval.jsonl ({eval_count} 条)")
    print(f"  注册表: dataset_info.json")


if __name__ == "__main__":
    main()
