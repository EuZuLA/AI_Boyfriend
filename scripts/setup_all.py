"""一键安装：依赖 + 基座模型，克隆后即可对话。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_DIR = ROOT / "models" / "release" / "luchen-lora"
BASE_MARKER = ROOT / "models" / "base" / "Qwen2.5-7B-Instruct" / "config.json"


def run(cmd: list[str]) -> None:
    print("执行:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def install_deps() -> None:
    run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
    run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    run([sys.executable, "-m", "pip", "install", "-r", "requirements-train.txt"])


def ensure_adapter() -> None:
    adapter_file = ADAPTER_DIR / "adapter_model.safetensors"
    if not adapter_file.exists():
        raise FileNotFoundError(
            f"LoRA 权重缺失: {adapter_file}\n"
            "请确认已完整克隆仓库（含 models/release/luchen-lora/）"
        )
    print(f"LoRA 权重就绪: {ADAPTER_DIR}")


def ensure_base_model(source: str) -> None:
    if BASE_MARKER.exists():
        print(f"基座模型已存在: {BASE_MARKER.parent}")
        return
    print("正在下载基座模型（约 14GB，首次需要一些时间）...")
    run(
        [
            sys.executable,
            "scripts/train/download_model.py",
            "--source",
            source,
        ]
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="AI男友一键安装")
    parser.add_argument(
        "--source",
        choices=["modelscope", "huggingface", "auto"],
        default="modelscope",
        help="基座模型下载源",
    )
    parser.add_argument("--skip-deps", action="store_true", help="跳过 pip 安装")
    parser.add_argument("--launch", action="store_true", help="安装完成后启动网页对话")
    args = parser.parse_args()

    print("==> [1/3] 检查 LoRA 权重...")
    ensure_adapter()

    if not args.skip_deps:
        print("==> [2/3] 安装 Python 依赖...")
        install_deps()
    else:
        print("==> [2/3] 跳过依赖安装")

    print("==> [3/3] 检查基座模型...")
    ensure_base_model(args.source)

    print("\n安装完成！启动对话:")
    print("  python start.py")
    print("  或: python app/demo.py")

    if args.launch:
        run([sys.executable, "app/demo.py"])


if __name__ == "__main__":
    main()
