from __future__ import annotations

import numpy as np


ACTION_HEADS = {
    "button": 13,
    "move": 25,
    "skill_x": 42,
    "skill_y": 42,
    "target": 39,
}

ACTION_HEAD_ORDER = list(ACTION_HEADS.keys())


def decode_action_vector(action) -> dict[str, int]:
    """Decode HOKOff HoK3v3 action heads.

    Current downloaded files store action_s as shape (T, 3, 5), where the last
    dimension is [button, move, skill_x, skill_y, target].
    """
    a = np.asarray(action)
    if a.ndim == 1 and a.shape[0] >= 5:
        return {
            "button": int(round(float(a[0]))),
            "move": int(round(float(a[1]))),
            "skill_x": int(round(float(a[2]))),
            "skill_y": int(round(float(a[3]))),
            "target": int(round(float(a[4]))),
        }

    total = sum(ACTION_HEADS.values())
    if a.ndim == 1 and a.shape[0] == total:
        out = {}
        offset = 0
        for name, n in ACTION_HEADS.items():
            out[name] = int(np.argmax(a[offset : offset + n]))
            offset += n
        return out

    raise ValueError(f"Unsupported action shape: {a.shape}, dtype={a.dtype}")


def decode_sub_action_mask(sub_action) -> dict[str, int]:
    """Decode HOKOff sub_action_s validity flags for the five action heads."""
    a = np.asarray(sub_action)
    if a.ndim != 1 or a.shape[0] < len(ACTION_HEAD_ORDER):
        raise ValueError(f"Unsupported sub_action shape: {a.shape}, dtype={a.dtype}")
    return {name: int(round(float(a[i]))) for i, name in enumerate(ACTION_HEAD_ORDER)}


def summarize_legal_action_mask(legal_action) -> dict[str, int]:
    """Return active legal-action counts per head without storing the full mask."""
    a = np.asarray(legal_action)
    total = sum(ACTION_HEADS.values())
    if a.ndim != 1 or a.shape[0] != total:
        raise ValueError(f"Unsupported legal_action shape: {a.shape}, dtype={a.dtype}")

    out = {}
    offset = 0
    for name, n in ACTION_HEADS.items():
        out[name] = int(np.asarray(a[offset : offset + n]).sum())
        offset += n
    return out
