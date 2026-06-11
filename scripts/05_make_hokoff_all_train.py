from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tig.sft_builder import rationale_template
from tig.state_builder import dumps_jsonl


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(dumps_jsonl(row) + "\n")


def as_sft_row(row: dict) -> dict:
    if "messages" in row:
        return row
    prompt = row["prompt"]
    gt_action = row["gt_action"]
    out = dict(row)
    out.pop("prompt", None)
    out["messages"] = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": rationale_template(gt_action)},
    ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge diagnostic train/dev/test splits into an all-train set matching HOKOff's replay-buffer training protocol."
    )
    parser.add_argument("--input_dir", required=True, help="Directory with sft_train/sft_dev/rl_train/rl_dev/eval_test JSONL.")
    parser.add_argument("--output_dir", required=True, help="Output directory for all-train files.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    sft_rows = []
    for name in ["sft_train.jsonl", "sft_dev.jsonl"]:
        sft_rows.extend(read_jsonl(input_dir / name))
    sft_rows.extend(as_sft_row(row) for row in read_jsonl(input_dir / "eval_test.jsonl"))

    rl_rows = []
    for name in ["rl_train.jsonl", "rl_dev.jsonl", "eval_test.jsonl"]:
        rl_rows.extend(read_jsonl(input_dir / name))

    sft_rows = sorted(sft_rows, key=lambda x: (x["episode_file"], x["t"], x["agent_id"]))
    rl_rows = sorted(rl_rows, key=lambda x: (x["episode_file"], x["t"], x["agent_id"]))

    write_jsonl(output_dir / "sft_train.jsonl", sft_rows)
    write_jsonl(output_dir / "rl_train.jsonl", rl_rows)

    counts = collections.Counter(row["gt_action"] for row in rl_rows)
    episode_files = sorted({row["episode_file"] for row in rl_rows})
    summary = {
        "protocol": "hokoff_all_train",
        "note": "All HOKOff replay files are used for training, matching HOKOff offline_train's replay-buffer protocol. Offline macro dev/test should be reported only as diagnostics; official comparison uses HOKOff offline_eval win rate.",
        "source_dir": str(input_dir),
        "num_items": len(rl_rows),
        "num_episode_files": len(episode_files),
        "episode_files": episode_files,
        "label_counts": dict(counts.most_common()),
    }
    write_jsonl(output_dir / "build_summary.jsonl", [{"summary": summary}])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
