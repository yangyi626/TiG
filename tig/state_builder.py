from __future__ import annotations

import json

import numpy as np


def segment_stats(x) -> dict[str, float]:
    arr = np.asarray(x, dtype=np.float32)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "l2": float(np.linalg.norm(arr)),
        "nonzero_ratio": float((np.abs(arr) > 1e-6).mean()),
    }


def build_state_summary(
    sample_id: str,
    dataset_name: str,
    episode_file: str,
    frame_no: int,
    t: int,
    agent_id: int,
    obs_split: dict[str, np.ndarray],
    prev_obs_split: dict[str, np.ndarray] | None = None,
) -> dict:
    state = {
        "sample_id": sample_id,
        "dataset": dataset_name,
        "episode_file": episode_file,
        "frame_no": int(frame_no),
        "time_step": int(t),
        "agent_id": int(agent_id),
        "obs_summary": {name: segment_stats(value) for name, value in obs_split.items()},
    }

    if prev_obs_split is not None:
        state["delta_summary"] = {
            name: segment_stats(np.asarray(obs_split[name]) - np.asarray(prev_obs_split[name]))
            for name in obs_split
        }
    return state


def dumps_jsonl(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
