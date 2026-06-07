"""Gradio 对话界面。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.chat_engine import BoyfriendChatEngine


def _to_llm_messages(history: list[dict[str, str]]) -> list[dict[str, str]]:
    return [{"role": item["role"], "content": item["content"]} for item in history]


def build_demo(engine: BoyfriendChatEngine, config: dict) -> gr.Blocks:
    chat_cfg = config.get("chat", {})
    server_cfg = config.get("server", {})
    title = chat_cfg.get("title", "AI男友")
    description = chat_cfg.get("description", "")

    with gr.Blocks(title=title) as demo:
        gr.Markdown(f"# {title}\n{description}")

        chatbot = gr.Chatbot(
            label="对话",
            height=480,
            type="messages",
            avatar_images=(None, None),
        )
        msg = gr.Textbox(
            label="输入消息",
            placeholder="跟陆辰说点什么吧……",
            lines=2,
        )

        with gr.Row():
            send_btn = gr.Button("发送", variant="primary")
            clear_btn = gr.Button("清空对话")

        gr.Markdown(
            f"**人设**：{engine.boyfriend_name} · 已加载 checkpoint-20\n\n"
            "提示：首次加载模型约需 1–2 分钟，请耐心等待。"
        )

        def respond(user_message: str, history: list[dict[str, str]]):
            if not user_message.strip():
                yield "", history
                return

            history = history or []
            history.append({"role": "user", "content": user_message.strip()})
            history.append({"role": "assistant", "content": ""})

            messages = _to_llm_messages(history[:-1])
            for token in engine.stream_chat(messages):
                history[-1]["content"] += token
                yield "", history

            yield "", history

        msg.submit(respond, [msg, chatbot], [msg, chatbot])
        send_btn.click(respond, [msg, chatbot], [msg, chatbot])
        clear_btn.click(lambda: ([], ""), outputs=[chatbot, msg])

    demo.queue()
    return demo, server_cfg


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="启动 AI男友对话界面")
    parser.add_argument("--config", default="configs/chat_config.yaml")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    import yaml

    with open(ROOT / args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    print("正在加载模型，请稍候……")
    engine = BoyfriendChatEngine(args.config)
    print("模型加载完成，启动界面……")

    demo, server_cfg = build_demo(engine, config)
    demo.launch(
        server_name=args.host or server_cfg.get("host", "127.0.0.1"),
        server_port=args.port or server_cfg.get("port", 7860),
        share=args.share or server_cfg.get("share", False),
    )


if __name__ == "__main__":
    main()
