"""Exact integer conservation tests."""
from pathlib import Path

from core import run

CFG = Path(__file__).resolve().parents[1] / "configs" / "m1_abstract.yaml"


def test_conservation_full_600():
    """Full-scale M1 run (8600 agents, 600 months): every residual must be identically 0."""
    w = run(CFG, seed=42, months=600)
    assert len(w.metrics) == 600
    for row in w.metrics:
        assert row["res_money"] == 0
        assert row["res_loans"] == 0
        assert row["res_goods_max"] == 0
        assert row["res_capital"] == 0
        assert row["res_labor"] == 0


def test_conservation_with_policies_resistance_and_table_basket():
    """Conservation holds with all policy levers, resistance and table consumption basket active."""
    overrides = {
        "scale": {"workers": 1500, "owners": 120, "regions": 4},
        "initial": {"firms": {"A.k0": 60, "B.k0": 30}, "gov_cash_months": 1.0},
        "consumption_basket": {
            "kind": "table",
            "brackets": [
                {"max_income_ratio": 0.8, "shares": {"A": 0.35, "B": 0.65}},
                {"max_income_ratio": 1.5, "shares": {"A": 0.25, "B": 0.75}},
                {"max_income_ratio": None, "shares": {"A": 0.15, "B": 0.85}},
            ],
        },
        "resistance": {"enabled": True, "anxiety_threshold": 0.4, "share_threshold": 0.1, "p_event": 0.5},
        "policy": {
            "base": {
                "tax_wage": 0.10,
                "tax_profit": 0.15,
                "min_wage": 50.0,
                "benefit_replacement": 0.30,
                "retrain_stipend": 0.25,
                "retrain_fee": 0.20,
                "ubi": 0.05,
                "investment_tax": {"A.k1": 0.10},
            },
            "schedule": [
                {"from_month": 60, "set": {"benefit_replacement": 0.40, "tax_wage": 0.12}},
            ],
        },
    }
    w = run(CFG, seed=7, months=180, overrides=overrides)
    assert len(w.metrics) == 180
    for row in w.metrics:
        assert row["res_money"] == 0
        assert row["res_loans"] == 0
        assert row["res_goods_max"] == 0
        assert row["res_capital"] == 0
        assert row["res_labor"] == 0
