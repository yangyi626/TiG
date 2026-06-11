from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tig.state_builder import dumps_jsonl


COPY_KEYS = ["observation_s", "legal_action_s", "action_s", "sub_action_s", "reward_s", "done", "frame_no"]


def load_action_names(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return [item["name"] for item in cfg["actions"]]


def load_macro_labels(path: Path, action_to_id: dict[str, int]) -> dict[str, dict[tuple[int, int], int]]:
    labels: dict[str, dict[tuple[int, int], int]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            action = item["gt_action"]
            if action not in action_to_id:
                raise KeyError(f"Unknown action {action!r} in {path}")
            labels.setdefault(item["episode_file"], {})[(int(item["t"]), int(item["agent_id"]))] = action_to_id[action]
    return labels


def copy_dataset(src: h5py.File, dst: h5py.File, key: str, compression: str | None) -> None:
    kwargs = {}
    if compression and src[key].ndim > 0:
        kwargs["compression"] = compression
        kwargs["chunks"] = True
    dst.create_dataset(key, data=src[key][...], **kwargs)


def build_one_file(
    input_file: Path,
    output_file: Path,
    labels: dict[tuple[int, int], int],
    none_action_id: int,
    compression: str | None,
) -> dict:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(input_file, "r") as src, h5py.File(output_file, "w") as dst:
        for key in COPY_KEYS:
            if key not in src:
                raise KeyError(f"{input_file} missing key {key}")
            copy_dataset(src, dst, key, compression=compression)

        t_steps = int(src["observation_s"].shape[0])
        agent_num = int(src["observation_s"].shape[1])
        macro_action_s = np.full((t_steps, agent_num), none_action_id, dtype=np.int64)
        macro_action_mask_s = np.zeros((t_steps, agent_num), dtype=np.float32)

        used = 0
        for (t, agent_id), action_id in labels.items():
            if t >= t_steps or agent_id >= agent_num:
                continue
            macro_action_s[t, agent_id] = action_id
            macro_action_mask_s[t, agent_id] = 1.0
            used += 1

        dst.create_dataset("macro_action_s", data=macro_action_s, compression=compression, chunks=True)
        dst.create_dataset("macro_action_mask_s", data=macro_action_mask_s, compression=compression, chunks=True)

    return {
        "episode_file": input_file.name,
        "num_labels": len(labels),
        "num_labels_used": used,
        "num_steps": t_steps,
        "agent_num": agent_num,
    }


def iter_hdf5_files(input_dir: Path) -> list[Path]:
    files = sorted(input_dir.glob("*.hdf5"), key=lambda p: (len(p.name), p.name))
    if not files:
        raise FileNotFoundError(f"No hdf5 files under {input_dir}")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Build macro-conditioned BC hdf5 files from HOKOff data and TiG macro labels.")
    parser.add_argument("--input_hdf5_dir", required=True)
    parser.add_argument("--macro_jsonl", required=True, help="SFT/RL JSONL with episode_file/t/agent_id/gt_action.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--action_space", default="/j02054/workspace/yangyi/TiG/configs/action_space_mvp.yaml")
    parser.add_argument("--compression", default="gzip", choices=["gzip", "none"])
    args = parser.parse_args()

    input_dir = Path(args.input_hdf5_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    action_names = load_action_names(Path(args.action_space))
    action_to_id = {name: i for i, name in enumerate(action_names)}
    none_action_id = action_to_id["None"]
    labels_by_file = load_macro_labels(Path(args.macro_jsonl), action_to_id)
    compression = None if args.compression == "none" else args.compression

    summaries = []
    for input_file in tqdm(iter_hdf5_files(input_dir), desc="build macro bc hdf5"):
        labels = labels_by_file.get(input_file.name, {})
        summaries.append(
            build_one_file(
                input_file=input_file,
                output_file=output_dir / input_file.name,
                labels=labels,
                none_action_id=none_action_id,
                compression=compression,
            )
        )

    summary = {
        "input_hdf5_dir": str(input_dir),
        "macro_jsonl": args.macro_jsonl,
        "output_dir": str(output_dir),
        "action_names": action_names,
        "none_action_id": none_action_id,
        "num_files": len(summaries),
        "total_labels": int(sum(x["num_labels"] for x in summaries)),
        "total_labels_used": int(sum(x["num_labels_used"] for x in summaries)),
        "files": summaries,
    }
    with (output_dir / "build_summary.jsonl").open("w", encoding="utf-8") as f:
        f.write(dumps_jsonl({"summary": summary}) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
