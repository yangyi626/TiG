from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .action_decoder import decode_sub_action_mask


SEGMENTS_FOR_DELTA = ["VecFeatureHero", "VecSoldier", "VecOrgan", "VecMonster", "VecCampsWholeInfo"]


@dataclass(frozen=True)
class MacroLabel:
    action: str
    confidence: float
    source: str
    evidence: dict

    def to_dict(self) -> dict:
        return asdict(self)


def segment_delta_norms(obs_split: dict, next_obs_split: dict | None) -> dict[str, float]:
    if next_obs_split is None:
        return {name: 0.0 for name in SEGMENTS_FOR_DELTA}
    out = {}
    for name in SEGMENTS_FOR_DELTA:
        cur = np.asarray(obs_split[name], dtype=np.float32)
        nxt = np.asarray(next_obs_split[name], dtype=np.float32)
        out[name] = float(np.linalg.norm(nxt - cur))
    return out


def weak_macro_label(
    action_decoded: dict,
    deltas: dict[str, float],
    sub_action=None,
) -> MacroLabel:
    """Assign a conservative MVP macro label.

    This is intentionally a weak-label heuristic. It does not assume exact
    button/target semantics yet; it uses target presence plus next-step segment
    changes as evidence. Labels with confidence below 0.5 should not be used as
    final training labels without later calibration.
    """
    button = int(action_decoded.get("button", 0))
    target = int(action_decoded.get("target", 0))

    hero = float(deltas.get("VecFeatureHero", 0.0))
    soldier = float(deltas.get("VecSoldier", 0.0))
    organ = float(deltas.get("VecOrgan", 0.0))
    monster = float(deltas.get("VecMonster", 0.0))
    camp = float(deltas.get("VecCampsWholeInfo", 0.0))

    if sub_action is None:
        sub_action_mask = None
        move_valid = button == 2
        skill_valid = active_skill = button not in {0, 1, 2}
        target_valid = target != 0
    else:
        sub_action_mask = decode_sub_action_mask(sub_action)
        move_valid = bool(sub_action_mask["move"])
        skill_valid = bool(sub_action_mask["skill_x"] or sub_action_mask["skill_y"])
        active_skill = bool(skill_valid or sub_action_mask["target"])
        target_valid = bool(sub_action_mask["target"])

    has_target = target_valid and target != 0
    active_button = button not in {0, 1, 2}

    evidence = {
        "button": button,
        "target": target,
        "sub_action_mask": sub_action_mask,
        "move_valid": move_valid,
        "skill_valid": skill_valid,
        "target_valid": target_valid,
        "hero_delta": hero,
        "soldier_delta": soldier,
        "organ_delta": organ,
        "monster_delta": monster,
        "camp_delta": camp,
    }

    # Large structure changes are rare enough to keep as a high-priority weak event.
    if organ >= 0.30 and has_target:
        return MacroLabel("Attack Enemy Tower", 0.45, "weak_organ_delta", evidence)

    # Monster segment spikes are the clearest non-hero signal in the current statistics.
    if monster >= 0.60 and has_target:
        return MacroLabel("Farm Jungle", 0.45, "weak_monster_delta", evidence)

    if soldier >= 0.80 and has_target:
        return MacroLabel("Clear Minions", 0.42, "weak_soldier_delta", evidence)

    if has_target and active_button and active_skill and hero >= 2.20:
        return MacroLabel("Attack Enemy Hero", 0.40, "weak_target_hero_delta", evidence)

    # Button 8 had high soldier/monster deltas in the sample, likely an active skill.
    if button == 8 and (skill_valid or target_valid) and soldier >= 0.80:
        return MacroLabel("Clear Minions", 0.35, "weak_button8_soldier_delta", evidence)

    return MacroLabel("None", 0.30, "weak_no_clear_event", evidence)
