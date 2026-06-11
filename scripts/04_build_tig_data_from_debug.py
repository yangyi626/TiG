from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tig.prompt_builder import build_prompt, load_template
from tig.relabel import load_action_names, load_action_priority, relabel_sequence
from tig.sft_builder import rationale_template
from tig.state_builder import dumps_jsonl


def read_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(dumps_jsonl(row) + "\n")


def split_episode_files(items: list[dict], seed: int) -> tuple[dict[str, set[str]], bool]:
    eps = sorted({item["episode_file"] for item in items})
    random.Random(seed).shuffle(eps)
    n = len(eps)
    if n < 3:
        # Keep tiny debug runs usable.
        return {"train": set(eps), "dev": set(eps[-1:]), "test": set(eps[-1:])}, True
    train = set(eps[: max(1, int(0.8 * n))])
    dev = set(eps[max(1, int(0.8 * n)) : max(2, int(0.9 * n))])
    test = set(eps[max(2, int(0.9 * n)) :])
    return {"train": train, "dev": dev, "test": test}, False


def apply_relabeling(items: list[dict], priority: dict[str, int], args) -> list[dict]:
    groups = collections.defaultdict(list)
    for item in items:
        groups[(item["episode_file"], item["agent_id"])].append(item)

    relabeled = []
    for key in sorted(groups):
        seq = sorted(groups[key], key=lambda x: x["t"])
        relabeled.extend(
            relabel_sequence(
                seq,
                priority=priority,
                l_fill=args.l_fill,
                l_overwrite=args.l_overwrite,
                min_confidence=args.min_confidence,
            )
        )
    return sorted(relabeled, key=lambda x: (x["episode_file"], x["t"], x["agent_id"]))


def keep_item(item: dict, args) -> bool:
    if args.drop_none and item["gt_action"] == "None":
        return False
    if float(item["gt_action_confidence"]) < args.keep_min_confidence:
        return False
    return True


def make_rows(items: list[dict], candidates: list[str], template: str) -> tuple[list[dict], list[dict], list[dict]]:
    sft_rows = []
    rl_rows = []
    eval_rows = []
    for item in items:
        prompt = build_prompt(item["game_state"], candidates, template)
        gt_action = item["gt_action"]
        common = {
            "sample_id": item["sample_id"],
            "dataset": item["dataset"],
            "episode_file": item["episode_file"],
            "t": item["t"],
            "agent_id": item["agent_id"],
            "gt_action": gt_action,
            "macro_action_confidence": item["gt_action_confidence"],
            "macro_action_source": item["gt_action_source"],
            "macro_action_evidence": item["gt_action_evidence"],
            "future_delta": item.get("future_delta", {}),
        }
        sft_rows.append(
            {
                **common,
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": rationale_template(gt_action)},
                ],
            }
        )
        rl_rows.append({**common, "prompt": prompt})
        eval_rows.append({**common, "prompt": prompt})
    return sft_rows, rl_rows, eval_rows


def label_counts(rows: list[dict]) -> dict[str, int]:
    counts = collections.Counter(row["gt_action"] for row in rows)
    return dict(counts.most_common())


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SFT/RL/eval JSONL from debug TiG-style data.")
    parser.add_argument("--input", required=True, help="debug *_labeled.jsonl")
    parser.add_argument("--output_dir", default="/j02054/workspace/yangyi/TiG/data_tig")
    parser.add_argument("--action_space", default="/j02054/workspace/yangyi/TiG/configs/action_space_mvp.yaml")
    parser.add_argument("--template", default="/j02054/workspace/yangyi/TiG/configs/prompt_template_zh.txt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--l_fill", type=int, default=4)
    parser.add_argument("--l_overwrite", type=int, default=2)
    parser.add_argument("--min_confidence", type=float, default=0.4)
    parser.add_argument("--keep_min_confidence", type=float, default=0.0)
    parser.add_argument("--drop_none", action="store_true")
    args = parser.parse_args()

    items = read_jsonl(args.input)
    priority = load_action_priority(args.action_space)
    candidates = load_action_names(args.action_space)
    template = load_template(args.template)

    relabeled = apply_relabeling(items, priority, args)
    relabeled = [item for item in relabeled if keep_item(item, args)]
    splits, debug_split_overlap = split_episode_files(relabeled, seed=args.seed)

    output_dir = Path(args.output_dir)
    summary = {}
    for split_name, episode_files in splits.items():
        split_items = [item for item in relabeled if item["episode_file"] in episode_files]
        sft_rows, rl_rows, eval_rows = make_rows(split_items, candidates, template)

        if split_name == "train":
            write_jsonl(output_dir / "sft_train.jsonl", sft_rows)
            write_jsonl(output_dir / "rl_train.jsonl", rl_rows)
        elif split_name == "dev":
            write_jsonl(output_dir / "sft_dev.jsonl", sft_rows)
            write_jsonl(output_dir / "rl_dev.jsonl", rl_rows)
        elif split_name == "test":
            write_jsonl(output_dir / "eval_test.jsonl", eval_rows)

        summary[split_name] = {
            "episode_files": sorted(episode_files),
            "num_items": len(split_items),
            "label_counts": label_counts(split_items),
        }

    write_jsonl(
        output_dir / "build_summary.jsonl",
        [{"summary": summary, "debug_split_overlap": debug_split_overlap}],
    )
    if debug_split_overlap:
        print("WARNING: fewer than 3 episode files; dev/test overlap is enabled for debug only.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
