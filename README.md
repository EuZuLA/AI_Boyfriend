# AI 男友 — 本地小模型项目

基于 **Qwen2.5-7B + QLoRA** 的可定制「AI 男友」对话系统。克隆后安装依赖并下载基座模型，即可与 **陆辰** 网页聊天。

## 克隆即用（3 步）

```bash
git clone <你的仓库地址>
cd AI_Boyfriend

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux:    source .venv/bin/activate

python scripts/setup_all.py
python start.py
```

浏览器打开 **http://127.0.0.1:7860** 开始聊天。

> 首次运行会自动下载基座模型（约 **14GB**），国内走 ModelScope，需等待 10–30 分钟。  
> LoRA 微调权重（约 **77MB**）已包含在仓库 `models/release/luchen-lora/` 中。

### 一键安装并启动

```bash
python scripts/setup_all.py --launch
```

## 硬件要求

| 用途 | 显存 |
|------|------|
| 网页对话（4bit） | ≥ 8 GB |
| 自行微调训练 | ≥ 12 GB |

## 仓库包含内容

| 已包含 | 首次自动下载 |
|--------|--------------|
| 代码与配置 | 基座模型 `Qwen2.5-7B-Instruct` |
| 示例对话数据 | |
| LoRA 权重 `models/release/luchen-lora/` | |
| 陆辰角色卡与人设 | |

## 功能概览

- Gradio 网页对话（流式输出、多轮上下文）
- 数据采集与清洗流水线
- LLaMA-Factory QLoRA 微调 + SwanLab 可视化
- 可自行替换 `models/release/luchen-lora/` 或使用新 checkpoint

详细技术说明见 [docs/技术文档.md](docs/技术文档.md)。

## 自行训练（可选）

```bash
python scripts/data/pipeline.py --input data/raw/manual.jsonl
python scripts/train/prepare_llamafactory.py
python scripts/train/launch_train.py
```

训练后将 `configs/chat_config.yaml` 的 `adapter_name_or_path` 改为你的 checkpoint 路径。

## 项目结构

```
AI_Boyfriend/
├── start.py               # 快捷启动对话
├── app/                   # Gradio 网页
├── models/
│   ├── release/luchen-lora/   # 随仓库发布的 LoRA（可直接用）
│   └── base/              # 基座模型（首次自动下载）
├── configs/
│   ├── chat_config.yaml
│   └── persona.yaml
├── data/
└── scripts/
    ├── setup_all.py       # 一键安装
    ├── data/
    └── train/
```

## 常见问题

**Q: 能不能完全不下载 14GB 基座？**  
A: 本地跑 7B 模型必须要有基座权重。若只想快速体验，可考虑后续接入 API 推理服务。

**Q: GitHub 克隆很慢？**  
A: LoRA 约 77MB，可接受；也可用 `git clone --depth 1` 浅克隆。

**Q: 如何换人设？**  
A: 编辑 `configs/persona.yaml` 中的 `system_prompt`。

## 许可证

- 本项目代码：[MIT License](LICENSE)
- 基座模型 [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)：遵循其官方协议
