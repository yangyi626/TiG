from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tig.action_decoder import decode_action_vector, decode_sub_action_mask, summarize_legal_action_mask
from tig.event_detector import segment_delta_norms, weak_macro_label
from tig.obs_layout import ObsLayout
from tig.state_builder import build_state_summary, dumps_jsonl


REQUIRED_KEYS = {
    "obs": "observation_s",
    "action": "action_s",
    "reward": "reward_s",
    "done": "done",
    "frame_no": "frame_no",
}


def iter_hdf5_files(input_dir: Path) -> list[Path]:
    files = sorted(input_dir.glob("*.hdf5"), key=lambda p: (len(p.name), p.name))
    if not files:
        raise FileNotFoundError(f"No .hdf5 files found under {input_dir}")
    return files


def validate_keys(h5: h5py.File, path: Path) -> None:
    missing = [key for key in REQUIRED_KEYS.values() if key not in h5]
    if missing:
        raise KeyError(f"{path} missing keys: {missing}; available: {list(h5.keys())}")


def convert_file(
    path: Path,
    dataset_name: str,
    layout: ObsLayout,
    out_f,
    stride: int,
    max_steps_per_file: int | None,
) -> int:
    written = 0
    with h5py.File(path, "r") as h5:
        validate_keys(h5, path)
        obs_ds = h5[REQUIRED_KEYS["obs"]]
        actions_ds = h5[REQUIRED_KEYS["action"]]
        rewards_ds = h5[REQUIRED_KEYS["reward"]]
        done_ds = h5[REQUIRED_KEYS["done"]]
        frame_no_ds = h5[REQUIRED_KEYS["frame_no"]]
        sub_action_ds = h5.get("sub_action_s")
        legal_action_ds = h5.get("legal_action_s")

        if obs_ds.ndim != 3 or obs_ds.shape[1] != 3 or obs_ds.shape[2] != layout.obs_dim:
            raise ValueError(f"Unexpected observation_s shape in {path}: {obs_ds.shape}")
        if actions_ds.ndim != 3 or actions_ds.shape[1] != 3 or actions_ds.shape[2] < 5:
            raise ValueError(f"Unexpected action_s shape in {path}: {actions_ds.shape}")

        total_steps = obs_ds.shape[0]
        stop = total_steps if max_steps_per_file is None else min(total_steps, max_steps_per_file)
        episode_file = path.name
        sample_ts = list(range(0, stop, stride))

        obs_arr = obs_ds[: min(total_steps, stop + 1)]
        actions_arr = actions_ds[:stop]
        rewards_arr = rewards_ds[:stop]
        done_arr = done_ds[:stop]
        frame_no_arr = frame_no_ds[:stop]
        sub_action_arr = sub_action_ds[:stop] if sub_action_ds is not None else None
        legal_action_arr = legal_action_ds[:stop] if legal_action_ds is not None else None

        for t in sample_ts:
            obs_t = obs_arr[t]
            obs_prev = obs_arr[t - 1] if t > 0 else None
            obs_next = obs_arr[t + 1] if t + 1 < obs_arr.shape[0] else None
            action_t = actions_arr[t]
            reward_t = rewards_arr[t]
            done_t = bool(done_arr[t, 0])
            frame_no_t = int(frame_no_arr[t, 0])
            sub_action_t = sub_action_arr[t] if sub_action_arr is not None else None
            legal_action_t = legal_action_arr[t] if legal_action_arr is not None else None

            for agent_id in range(obs_ds.shape[1]):
                obs_split = layout.split(obs_t[agent_id])
                prev_obs_split = layout.split(obs_prev[agent_id]) if obs_prev is not None else None
                next_obs_split = layout.split(obs_next[agent_id]) if obs_next is not None else None
                low_action = decode_action_vector(action_t[agent_id])
                low_action_valid_mask = (
                    decode_sub_action_mask(sub_action_t[agent_id]) if sub_action_t is not None else None
                )
                legal_action_counts = (
                    summarize_legal_action_mask(legal_action_t[agent_id]) if legal_action_t is not None else None
                )
                future_delta = segment_delta_norms(obs_split, next_obs_split)
                macro_label = weak_macro_label(
                    low_action,
                    future_delta,
                    sub_action=sub_action_t[agent_id] if sub_action_t is not None else None,
                )
                sample_id = f"{dataset_name}_{path.stem}_t{t:06d}_agent{agent_id}"
                state = build_state_summary(
                    sample_id=sample_id,
                    dataset_name=dataset_name,
                    episode_file=episode_file,
                    frame_no=frame_no_t,
                    t=t,
                    agent_id=agent_id,
                    obs_split=obs_split,
                    prev_obs_split=prev_obs_split,
                )
                item = {
                    "sample_id": sample_id,
                    "dataset": dataset_name,
                    "episode_file": episode_file,
                    "t": int(t),
                    "agent_id": int(agent_id),
                    "frame_no": frame_no_t,
                    "done": done_t,
                    "reward": float(reward_t[agent_id, 0]),
                    "low_action": low_action,
                    "low_action_valid_mask": low_action_valid_mask,
                    "legal_action_counts": legal_action_counts,
                    "macro_action": macro_label.action,
                    "macro_action_confidence": macro_label.confidence,
                    "macro_action_source": macro_label.source,
                    "macro_action_evidence": macro_label.evidence,
                    "future_delta": future_delta,
                    "game_state": state,
                }
                out_f.write(dumps_jsonl(item) + "\n")
                written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert HOKOff HDF5 files to debug TiG-style JSONL.")
    parser.add_argument("--input_dir", required=True, help="Directory containing *.hdf5 files.")
    parser.add_argument("--dataset", required=True, help="Dataset name, e.g. norm_medium.")
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument(
        "--layout",
        default="/j02054/workspace/yangyi/TiG/configs/obs_layout_hok3v3.yaml",
        help="Observation layout YAML.",
    )
    parser.add_argument("--stride", type=int, default=50, help="Sample every N environment steps.")
    parser.add_argument("--max_files", type=int, default=2, help="Limit files for debug conversion. 0 means no limit.")
    parser.add_argument("--max_steps_per_file", type=int, default=2000, help="Limit steps per file. 0 means no limit.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    layout = ObsLayout(args.layout)
    files = iter_hdf5_files(input_dir)
    max_steps_per_file = None if args.max_steps_per_file == 0 else args.max_steps_per_file
    if args.max_files and args.max_files > 0:
        files = files[: args.max_files]

    total = 0
    with output.open("w", encoding="utf-8") as out_f:
        for path in tqdm(files, desc=f"convert {args.dataset}"):
            total += convert_file(
                path=path,
                dataset_name=args.dataset,
                layout=layout,
                out_f=out_f,
                stride=args.stride,
                max_steps_per_file=max_steps_per_file,
            )

    print(f"Wrote {total} samples to {output}")


if __name__ == "__main__":
    main()
