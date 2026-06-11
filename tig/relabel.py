from __future__ import annotations

import yaml


def load_action_priority(action_space_path: str) -> dict[str, int]:
    with open(action_space_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {item["name"]: int(item.get("priority", 0)) for item in cfg["actions"]}


def load_action_names(action_space_path: str) -> list[str]:
    with open(action_space_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return [item["name"] for item in cfg["actions"]]


def relabel_sequence(
    items: list[dict],
    priority: dict[str, int],
    l_fill: int = 8,
    l_overwrite: int = 4,
    min_confidence: float = 0.4,
) -> list[dict]:
    """Apply TiG-style backward filling and priority overwrite per sequence.

    items should be sorted by time for one (episode_file, agent_id) sequence.
    This returns shallow-copied items with relabeled macro fields.
    """
    n = len(items)
    candidates: list[list[dict]] = [[] for _ in range(n)]

    for idx, item in enumerate(items):
        action = item.get("macro_action", "None")
        confidence = float(item.get("macro_action_confidence", 0.0))
        if action == "None" or confidence < min_confidence:
            continue

        start = max(0, idx - l_fill)
        for j in range(start, idx + 1):
            candidates[j].append(item)

    out = []
    for idx, item in enumerate(items):
        window_events = []
        for j in range(max(0, idx - l_overwrite), min(n, idx + l_overwrite + 1)):
            window_events.extend(candidates[j])

        new_item = dict(item)
        if not window_events:
            new_item["gt_action"] = "None"
            new_item["gt_action_confidence"] = max(0.3, float(item.get("macro_action_confidence", 0.0)))
            new_item["gt_action_source"] = "relabel_no_event"
            new_item["gt_action_evidence"] = {}
        else:
            best = max(
                window_events,
                key=lambda x: (
                    priority.get(x.get("macro_action", "None"), 0),
                    float(x.get("macro_action_confidence", 0.0)),
                ),
            )
            new_item["gt_action"] = best.get("macro_action", "None")
            new_item["gt_action_confidence"] = float(best.get("macro_action_confidence", 0.0))
            new_item["gt_action_source"] = "relabel_" + best.get("macro_action_source", "unknown")
            new_item["gt_action_evidence"] = best.get("macro_action_evidence", {})
        out.append(new_item)

    return out
