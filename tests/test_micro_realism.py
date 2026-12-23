"""Tests for v0.4 enriched individual human decision mechanisms & 8-dimension micro-realism scorecard."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from core import load_config, run
from eval.micro_realism import evaluate_micro_realism

ROOT = Path(__file__).resolve().parents[1]


def _fast_cfg() -> dict:
    cfg = load_config(ROOT / "configs" / "uk_textile_1780_1860.yaml")
    cfg["scale"] = {"workers": 2000, "owners": 200, "regions": 4}
    cfg["initial"]["firms"] = {"A.k0": 50, "B.k0": 100}
    for t in cfg["technologies"]:
        if t["sector"] == "A" and t["key"] == "k1":
            t["learn_c0"] = float(t["learn_c0"]) * 0.25
    return cfg


def test_v04_enriched_human_mechanisms_and_exact_conservation():
    cfg = _fast_cfg()
    w = run(cfg, seed=42, months=240)
    df = pd.DataFrame(w.metrics)

    # Exact 5-ledger integer conservation even with demographic aging, retirement & skill-weighted pay
    for col in ("res_money", "res_loans", "res_goods_max", "res_capital", "res_labor"):
        assert (df[col] == 0).all(), f"Conservation residual non-zero in {col}"

    # Verify individual heterogeneity & empirical mechanisms are active
    assert w.workers.age.min() >= 18.0 and w.workers.age.max() <= 66.0
    assert w.workers.dependents.max() >= 2
    assert 0.55 <= w.workers.present_bias.min() and w.workers.present_bias.max() <= 0.98
    assert (df["hires_referral"].sum() / max(1, df["hires"].sum())) > 0.15

    # 8-dimension micro-realism scorecard evaluates cleanly
    mr = evaluate_micro_realism(df)
    assert mr["total_count"] == 8
    assert mr["composite_score"] >= 80.0
    assert mr["passed_count"] >= 6
