from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tig.action_decoder import decode_action_vector
from tig.obs_layout import ObsLayout


SEGMENTS_FOR_DELTA = ["VecFeatureHero", "VecSoldier", "VecOrgan", "VecMonster", "VecCampsWholeInfo"]


def sorted_hdf5_files(input_dir: Path) -> list[Path]:
    files = sorted(input_dir.glob("*.hdf5"), key=lambda p: (len(p.name), p.name))
    if not files:
        raise FileNotFoundError(f"No .hdf5 files under {input_dir}")
    return files


def segment_slices(layout: ObsLayout) -> dict[str, slice]:
    return {seg.name: slice(seg.start, seg.end) for seg in layout.segments}


def delta_norms(seg_slices: dict[str, slice], obs_t, obs_next) -> dict[str, float]:
    cur = np.asarray(obs_t, dtype=np.float32)
    nxt = np.asarray(obs_next, dtype=np.float32)
    return {
        name: float(np.linalg.norm(nxt[seg_slices[name]] - cur[seg_slices[name]]))
        for name in SEGMENTS_FOR_DELTA
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze action ids and segment deltas.")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--layout", default="/j02054/workspace/yangyi/TiG/configs/obs_layout_hok3v3.yaml")
    parser.add_argument("--max_files", type=int, default=2)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--top_k", type=int, default=20)
    args = parser.parse_args()

    layout = ObsLayout(args.layout)
    seg_slices = segment_slices(layout)
    files = sorted_hdf5_files(Path(args.input_dir))[: args.max_files]

    buttons = collections.Counter()
    targets = collections.Counter()
    button_target = collections.Counter()
    by_target = collections.defaultdict(lambda: {name: [] for name in SEGMENTS_FOR_DELTA})
    by_button = collections.defaultdict(lambda: {name: [] for name in SEGMENTS_FOR_DELTA})

    for path in tqdm(files, desc="analyze"):
        with h5py.File(path, "r") as h5:
            stop = h5["observation_s"].shape[0] - 1
            obs = np.asarray(h5["observation_s"][: stop + 1])
            actions = np.asarray(h5["action_s"][:stop])
            for t in range(0, stop, args.stride):
                for agent_id in range(obs.shape[1]):
                    act = decode_action_vector(actions[t, agent_id])
                    button = act["button"]
                    target = act["target"]
                    buttons[button] += 1
                    targets[target] += 1
                    button_target[(button, target)] += 1
                    dns = delta_norms(seg_slices, obs[t, agent_id], obs[t + 1, agent_id])
                    for name, value in dns.items():
                        by_target[target][name].append(value)
                        by_button[button][name].append(value)

    print("\nButtons:")
    for item, count in buttons.most_common(args.top_k):
        print(f"  button={item:>3} count={count}")

    print("\nTargets:")
    for item, count in targets.most_common(args.top_k):
        print(f"  target={item:>3} count={count}")

    print("\nButton/Target pairs:")
    for (button, target), count in button_target.most_common(args.top_k):
        print(f"  button={button:>3} target={target:>3} count={count}")

    print("\nMean deltas by frequent target:")
    for target, count in targets.most_common(args.top_k):
        parts = []
        for name in SEGMENTS_FOR_DELTA:
            values = by_target[target][name]
            parts.append(f"{name}={np.mean(values):.4f}")
        print(f"  target={target:>3} count={count:<6} " + " ".join(parts))

    print("\nMean deltas by frequent button:")
    for button, count in buttons.most_common(args.top_k):
        parts = []
        for name in SEGMENTS_FOR_DELTA:
            values = by_button[button][name]
            parts.append(f"{name}={np.mean(values):.4f}")
        print(f"  button={button:>3} count={count:<6} " + " ".join(parts))


if __name__ == "__main__":
    main()
