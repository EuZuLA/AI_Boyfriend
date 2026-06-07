"""下载基座模型到本地，避免 HuggingFace 直连超时。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_OUTPUT = ROOT / "models" / "base" / "Qwen2.5-7B-Instruct"


def download_via_modelscope(model_id: str, output_dir: Path) -> Path:
    from modelscope import snapshot_download

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ModelScope] 下载 {model_id} -> {output_dir}")
    path = snapshot_download(model_id, local_dir=str(output_dir))
    return Path(path)


def download_via_huggingface(model_id: str, output_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    output_dir.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ["HF_ENDPOINT"] = endpoint
    print(f"[HuggingFace] 镜像: {endpoint}")
    print(f"[HuggingFace] 下载 {model_id} -> {output_dir}")
    path = snapshot_download(
        repo_id=model_id,
        local_dir=str(output_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    return Path(path)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="下载 Qwen 基座模型到本地")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="模型 ID")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="本地保存目录")
    parser.add_argument(
        "--source",
        choices=["modelscope", "huggingface", "auto"],
        default="auto",
        help="下载源，auto 优先 ModelScope（国内更快）",
    )
    args = parser.parse_args()

    output_dir = Path(args.output)
    if (output_dir / "config.json").exists():
        print(f"模型已存在，跳过下载: {output_dir}")
        return

    sources = []
    if args.source == "auto":
        sources = ["modelscope", "huggingface"]
    else:
        sources = [args.source]

    last_error: Exception | None = None
    for source in sources:
        try:
            if source == "modelscope":
                result = download_via_modelscope(args.model, output_dir)
            else:
                result = download_via_huggingface(args.model, output_dir)
            print(f"\n下载完成: {result}")
            print("训练配置中使用:")
            print(f"  model_name_or_path: {output_dir.as_posix()}")
            return
        except Exception as exc:
            last_error = exc
            print(f"[{source}] 下载失败: {exc}")

    raise SystemExit(f"所有下载源均失败，最后错误: {last_error}")


if __name__ == "__main__":
    main()
