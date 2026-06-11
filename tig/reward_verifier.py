from __future__ import annotations

import re


def parse_answer(text: str) -> str | None:
    match = re.search(r"<answer>(.*?)</answer>", text, flags=re.S)
    if not match:
        return None
    return match.group(1).strip().split(",")[0].strip()


def normalize_action(text: str | None) -> str | None:
    if text is None:
        return None
    return " ".join(text.strip().lower().replace("，", ",").split())


def action_reward(output: str, gt_action: str) -> float:
    return 1.0 if normalize_action(parse_answer(output)) == normalize_action(gt_action) else 0.0
