# AI男友 — LLaMA-Factory 环境安装（Windows PowerShell）
# 用法: .\scripts\train\setup.ps1

$ErrorActionPreference = "Stop"
# setup.ps1 位于 scripts/train/，需向上两级才是项目根目录
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $ProjectRoot

Write-Host "==> 项目目录: $ProjectRoot"

if (-not (Test-Path ".venv")) {
    Write-Host "==> 创建虚拟环境..."
    python -m venv .venv
}

Write-Host "==> 激活虚拟环境并安装依赖..."
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-train.txt

$LfDir = Join-Path $ProjectRoot "third_party\LLaMA-Factory"
if (-not (Test-Path $LfDir)) {
    Write-Host "==> 克隆 LLaMA-Factory..."
    New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot "third_party") | Out-Null
    git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git $LfDir
    if ($LASTEXITCODE -ne 0) {
        Write-Host "警告: git 克隆失败，将尝试 pip install llamafactory"
        pip install -r requirements-train.txt
    }
}

if (Test-Path $LfDir) {
    Write-Host "==> 安装 LLaMA-Factory（可编辑模式）..."
    Push-Location $LfDir
    pip install -e ".[torch,metrics]"
    Pop-Location
} else {
    Write-Host "==> 使用 pip 安装 llamafactory..."
    pip install -r requirements-train.txt
}

Write-Host "==> 准备训练数据..."
python scripts/train/prepare_llamafactory.py --sync-llamafactory

Write-Host ""
Write-Host "安装完成。下一步:"
Write-Host "  QLoRA 训练:   python scripts/train/launch_train.py"
Write-Host "  SwanLab:      先执行 swanlab login 或设置 SWANLAB_API_KEY"
Write-Host "  对话测试:     llamafactory-cli chat configs/train/inference_lora.yaml"
Write-Host "  合并权重:     llamafactory-cli export configs/train/merge_lora.yaml"
