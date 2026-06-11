from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import yaml


@dataclass(frozen=True)
class Segment:
    name: str
    start: int
    end: int
    shape: tuple[int, ...]


class ObsLayout:
    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.obs_dim = int(cfg["obs_dim"])
        self.segments = [
            Segment(
                name=name,
                start=int(item["start"]),
                end=int(item["end"]),
                shape=tuple(int(x) for x in item["shape"]),
            )
            for name, item in cfg["segments"].items()
        ]

    def split(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs = np.asarray(obs)
        if obs.shape[-1] != self.obs_dim:
            raise ValueError(f"Expected obs dim {self.obs_dim}, got {obs.shape[-1]}")

        out = {}
        for seg in self.segments:
            x = obs[..., seg.start : seg.end]
            out[seg.name] = x.reshape(*obs.shape[:-1], *seg.shape)
        return out
