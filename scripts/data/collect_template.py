"""人工数据采集辅助：生成场景模板与录入空白样本。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.io_utils import load_json, resolve_path, write_jsonl


def blank_dialogue(scene_id: str, turns: int = 4) -> dict:
    conversations = []
    for i in range(turns):
        role = "human" if i % 2 == 0 else "gpt"
        conversations.append({"from": role, "value": ""})
    return {
        "conversations": conversations,
        "metadata": {"scene": scene_id, "intimacy_level": 2, "status": "draft"},
    }


def generate_templates(scenes_file: str, output_file: str, per_scene: int = 2, turns: int = 4) -> int:
    scenes = load_json(scenes_file)
    records = []
    for scene in scenes:
        scene_id = scene["id"]
        for _ in range(per_scene):
            records.append(blank_dialogue(scene_id, turns=turns))

    write_jsonl(output_file, records)
    return len(records)


def append_manual_entry(
    output_file: str,
    scene: str,
    turns: list[tuple[str, str]],
    intimacy_level: int = 2,
) -> None:
    """追加一条人工撰写的对话。

    turns: [("human", "..."), ("gpt", "..."), ...]
    """
    conversations = [{"from": role, "value": text} for role, text in turns]
    record = {
        "conversations": conversations,
        "metadata": {
            "scene": scene,
            "intimacy_level": intimacy_level,
            "status": "manual",
            "created_at": datetime.now().isoformat(timespec="seconds"),
        },
    }

    path = resolve_path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def export_scene_checklist(scenes_file: str, output_file: str) -> None:
    scenes = load_json(scenes_file)
    lines = ["# 数据采集场景清单", ""]
    for scene in scenes:
        lines.append(f"- [ ] **{scene['name']}** (`{scene['id']}`): {scene['description']}")
    path = resolve_path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="人工数据采集模板工具")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="按场景生成空白录入模板")
    gen.add_argument("--scenes", default="data/raw/scenes.json")
    gen.add_argument("--output", default="data/raw/manual_draft.jsonl")
    gen.add_argument("--per-scene", type=int, default=2)
    gen.add_argument("--turns", type=int, default=4)

    checklist = sub.add_parser("checklist", help="导出场景采集清单 markdown")
    checklist.add_argument("--scenes", default="data/raw/scenes.json")
    checklist.add_argument("--output", default="data/raw/scene_checklist.md")

    append = sub.add_parser("append", help="追加一条人工对话")
    append.add_argument("--output", default="data/raw/manual.jsonl")
    append.add_argument("--scene", required=True)
    append.add_argument(
        "--dialogue",
        required=True,
        help='JSON 数组，如 [["human","你好"],["gpt","在呢宝贝"]]',
    )
    append.add_argument("--intimacy", type=int, default=2)

    args = parser.parse_args()

    if args.command == "generate":
        count = generate_templates(args.scenes, args.output, args.per_scene, args.turns)
        print(f"已生成 {count} 条空白模板 -> {resolve_path(args.output)}")
    elif args.command == "checklist":
        export_scene_checklist(args.scenes, args.output)
        print(f"场景清单已导出 -> {resolve_path(args.output)}")
    elif args.command == "append":
        turns = json.loads(args.dialogue)
        append_manual_entry(args.output, args.scene, turns, intimacy_level=args.intimacy)
        print(f"已追加 1 条对话 -> {resolve_path(args.output)}")


if __name__ == "__main__":
    main()
