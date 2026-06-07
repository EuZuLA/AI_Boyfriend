"""独立校验原始数据文件。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.converter import detect_and_convert
from scripts.data.io_utils import load_jsonl, load_yaml, resolve_path
from scripts.data.schema import DialogueSample, validate_sample


def validate_file(path: str, config_path: str) -> tuple[int, int]:
    config = load_yaml(config_path)
    cleaning = config.get("cleaning", {})
    records = load_jsonl(path)

    ok = 0
    bad = 0
    for idx, record in enumerate(records, start=1):
        try:
            sample: DialogueSample = detect_and_convert(record)
        except ValueError as exc:
            bad += 1
            print(f"[{idx}] 格式错误: {exc}")
            continue

        errors = validate_sample(
            sample,
            min_turn_chars=cleaning.get("min_turn_chars", 4),
            max_turn_chars=cleaning.get("max_turn_chars", 512),
            min_turns=cleaning.get("min_turns", 2),
            max_turns=cleaning.get("max_turns", 8),
            require_alternate_roles=cleaning.get("require_alternate_roles", True),
        )
        if errors:
            bad += 1
            details = "; ".join(e.message for e in errors)
            print(f"[{idx}] 校验失败: {details}")
        else:
            ok += 1

    return ok, bad


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="校验 ShareGPT/Alpaca/OpenAI 数据文件")
    parser.add_argument("--input", required=True, help="jsonl 文件路径")
    parser.add_argument("--config", default="configs/data_config.yaml")
    args = parser.parse_args()

    path = resolve_path(args.input)
    if not path.exists():
        raise SystemExit(f"文件不存在: {path}")

    ok, bad = validate_file(str(path), args.config)
    print(f"\n校验完成: 通过 {ok}, 失败 {bad}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
