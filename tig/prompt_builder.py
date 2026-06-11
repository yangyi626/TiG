from __future__ import annotations

import json


def load_template(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_prompt(game_state: dict, candidates: list[str], template: str) -> str:
    state_str = json.dumps(game_state, ensure_ascii=False, indent=2)
    return template.format(
        game_state=state_str,
        action_candidates=", ".join(candidates),
    )
