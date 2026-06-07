"""一键准备数据并启动 LLaMA-Factory 训练。"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_MARKER = ROOT / "models" / "base" / "Qwen2.5-7B-Instruct" / "config.json"


def ensure_local_model() -> None:
    if MODEL_MARKER.exists():
        return
    raise RuntimeError(
        "本地基座模型未找到: models/base/Qwen2.5-7B-Instruct/\n"
        "请先下载模型（国内推荐 ModelScope）:\n"
        "  .\\scripts\\train\\download_model.ps1\n"
        "或:\n"
        "  python scripts/train/download_model.py --source modelscope"
    )


def find_llamafactory_cli() -> str | None:
    cli = shutil.which("llamafactory-cli")
    if cli:
        return cli

    candidate = ROOT / "third_party" / "LLaMA-Factory" / "src" / "llamafactory" / "cli.py"
    if candidate.exists():
        return f"{sys.executable} {candidate}"
    return None


def run_prepare(strip_metadata: bool, sync: bool) -> None:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train" / "prepare_llamafactory.py"),
    ]
    if strip_metadata:
        cmd.append("--strip-metadata")
    if sync:
        cmd.append("--sync-llamafactory")

    subprocess.run(cmd, cwd=ROOT, check=True)


def run_train(config: str, extra_args: list[str]) -> None:
    cli = find_llamafactory_cli()
    if not cli:
        raise RuntimeError(
            "未找到 llamafactory-cli。请先运行 scripts/train/setup.ps1 或 pip install llamafactory"
        )

    config_path = ROOT / config
    if not config_path.exists():
        raise FileNotFoundError(f"训练配置不存在: {config_path}")

    if " " in cli:
        cmd = cli.split() + ["train", str(config_path), *extra_args]
    else:
        cmd = [cli, "train", str(config_path), *extra_args]

    print("执行命令:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="启动 LLaMA-Factory 训练")
    parser.add_argument(
        "--config",
        default="configs/train/sft_qlora_qwen2.5_7b.yaml",
        help="训练配置文件（默认 Qwen2.5-7B QLoRA）",
    )
    parser.add_argument(
        "--qlora",
        action="store_true",
        help="使用 QLoRA 7B 配置（与默认相同，保留兼容）",
    )
    parser.add_argument(
        "--strip-metadata",
        action="store_true",
        help="导出数据时移除 metadata",
    )
    parser.add_argument(
        "--sync-llamafactory",
        action="store_true",
        help="同步数据到 third_party/LLaMA-Factory/data",
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="跳过数据准备步骤",
    )
    parser.add_argument("extra", nargs="*", help="透传给 llamafactory-cli 的额外参数")
    args = parser.parse_args()

    config = args.config
    if args.qlora:
        config = "configs/train/sft_qlora_qwen2.5_7b.yaml"

    if not args.skip_prepare:
        run_prepare(args.strip_metadata, args.sync_llamafactory)

    ensure_local_model()
    run_train(config, args.extra)


if __name__ == "__main__":
    main()
