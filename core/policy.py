"""Policy levers. Values come only from config (base + month-indexed schedule)."""
from __future__ import annotations

import copy


def current_policy(cfg: dict, t: int) -> dict:
    pol = copy.deepcopy(cfg["policy"]["base"])
    for entry in sorted(cfg["policy"].get("schedule", []), key=lambda e: e["from_month"]):
        if t >= int(entry["from_month"]):
            for k, v in entry["set"].items():
                pol[k] = copy.deepcopy(v)
    return pol


def investment_tax_rate(pol: dict, tech_key: str) -> float:
    return float(pol.get("investment_tax", {}).get(tech_key, 0.0))
