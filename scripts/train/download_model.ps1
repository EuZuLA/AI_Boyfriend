# 下载基座模型（国内推荐 ModelScope，避免 HuggingFace 超时）
# 用法: .\scripts\train\download_model.ps1

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $ProjectRoot

if (Test-Path ".\.venv\Scripts\Activate.ps1") {
    & .\.venv\Scripts\Activate.ps1
}

Write-Host "==> 安装下载依赖..."
pip install modelscope huggingface_hub -q

Write-Host "==> 开始下载 Qwen2.5-7B-Instruct（优先 ModelScope）..."
python scripts/train/download_model.py --source auto

Write-Host ""
Write-Host "下载完成后即可运行: python scripts/train/launch_train.py"
