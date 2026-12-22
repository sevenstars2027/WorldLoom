"""Deterministic random streams: one SeedSequence per run, one child stream per module."""
from __future__ import annotations

import numpy as np

STREAMS = (
    "init",
    "perception",
    "adoption",
    "labor",
    "goods",
    "households",
    "finance",
    "resistance",
)


class Rng:
    def __init__(self, seed: int):
        self.seed = int(seed)
        children = np.random.SeedSequence(self.seed).spawn(len(STREAMS))
        self._g = {name: np.random.Generator(np.random.PCG64(c)) for name, c in zip(STREAMS, children)}

    def __getitem__(self, name: str) -> np.random.Generator:
        return self._g[name]
