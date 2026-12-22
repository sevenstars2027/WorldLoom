"""Mechanism smoke tests, ablations, micro-behavior and DuckDB export."""
from pathlib import Path

import duckdb
import pytest

from core import load_config, run, save_duckdb

CFG = Path(__file__).resolve().parents[1] / "configs" / "m1_abstract.yaml"
MED = {
    "scale": {"workers": 2000, "owners": 160, "regions": 4},
    "initial": {"firms": {"A.k0": 80, "B.k0": 40}},
}


def test_adoption_and_old_occupation_decline_emerge_naturally():
    cfg = load_config(CFG, MED)
    for t in cfg["technologies"]:
        t["learn_c0"] = float(t["learn_c0"]) * 0.25
    w = run(cfg, seed=42, months=600)
    pre = w.metrics[119]
    end = w.metrics[-1]
    assert pre["pen_cap_A_k1"] == 0.0
    assert end["pen_cap_A_k1"] > 0.50, f"expected k1 adoption to rise, got {end['pen_cap_A_k1']}"
    assert end["emp_A_k0"] < pre["emp_A_k0"] * 0.50, (
        f"expected A.k0 employment to decline naturally: {pre['emp_A_k0']} -> {end['emp_A_k0']}"
    )
    assert end["productivity_A"] > pre["productivity_A"] * 1.5


def test_no_adoption_without_cost_advantage():
    cfg = load_config(CFG, MED)
    for t in cfg["technologies"]:
        if t["sector"] == "A" and t["key"] == "k1":
            t["theta"] = 0.0
            t["q"] = 1.0
            t["g_perf"] = 0.0
            t["g_cost"] = 0.0
            t["b_learn"] = 0.0
    w = run(cfg, seed=42, months=240)
    assert max(r["pen_cap_A_k1"] for r in w.metrics) == 0.0
    assert sum(r["adoptions"] for r in w.metrics) == 0


@pytest.mark.parametrize("name,extra", [
    ("no_credit_constraint", {"bank": {"ltv_unconstrained": True}}),
    ("no_peer_imitation", {"firm": {"peer_weight": 0.0}}),
    ("frictionless_retrain", {"households": {"retrain": {"frictionless": True}}}),
    ("no_behavior", {"behavior": {"enabled": False}}),
])
def test_ablations_run_and_conserve(name, extra):
    from core import deep_merge
    ov = deep_merge(MED, extra)
    w = run(CFG, seed=11, months=240, overrides=ov)
    assert len(w.metrics) == 240
    assert all(r["res_money"] == 0 and r["res_goods_max"] == 0 and r["res_capital"] == 0 for r in w.metrics)


def test_behavior_creates_precautionary_saving():
    w_on = run(CFG, seed=42, months=300, overrides=MED)
    ov_off = {**MED, "behavior": {"enabled": False}}
    w_off = run(CFG, seed=42, months=300, overrides=ov_off)
    assert w_on.hashes[-1] != w_off.hashes[-1]
    # whenever both high- and low-anxiety workers exist with income, high-anxiety group saves more
    pairs = [
        (r["saving_rate_hi_anx"], r["saving_rate_lo_anx"])
        for r in w_on.metrics[150:]
        if r["saving_rate_hi_anx"] == r["saving_rate_hi_anx"] and r["saving_rate_lo_anx"] == r["saving_rate_lo_anx"]
    ]
    if pairs:
        hi_higher = sum(1 for hi, lo in pairs if hi > lo)
        assert hi_higher > len(pairs) * 0.5


def test_duckdb_export(tmp_path):
    w = run(CFG, seed=9, months=40, overrides=MED)
    db = save_duckdb(tmp_path / "m1.duckdb", w)
    con = duckdb.connect(str(db), read_only=True)
    try:
        n_rows = con.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
        meta = con.execute("SELECT config_hash, seed, months FROM run_meta").fetchone()
    finally:
        con.close()
    assert n_rows == 40
    assert meta == (w.cfg_hash, 9, 40)


def test_internet_opinion_channel_amplifies_and_conserves():
    ov = {
        **MED,
        "channels": {
            "internet": {
                "enabled": True,
                "available_from": 120,
                "ramp_months": 60,
                "reach_start": 0.05,
                "reach_end": 0.80,
                "p_fact": 0.15,
                "w_emotion": 0.8,
                "algo_amp": 2.0,
                "echo_strength": 0.5,
                "distortion": 0.5,
            }
        },
    }
    w_off = run(CFG, seed=42, months=240, overrides=MED)
    w_on = run(CFG, seed=42, months=240, overrides=ov)
    # Exact conservation and determinism hold with internet channel enabled
    assert all(r["res_money"] == 0 and r["res_goods_max"] == 0 and r["res_capital"] == 0 for r in w_on.metrics)
    w_on2 = run(CFG, seed=42, months=240, overrides=ov)
    assert w_on.hashes == w_on2.hashes
    # Before available_from (month 119), trajectories are identical; after, online reach ramps up and shifts emotion/awareness
    assert w_off.hashes[118] == w_on.hashes[118]
    assert w_off.hashes[-1] != w_on.hashes[-1]
    assert w_on.metrics[118]["online_share"] == 0.0
    assert abs(w_on.metrics[180]["online_share"] - 0.80) < 0.02
    assert sum(r["mean_anxiety"] for r in w_on.metrics[120:]) > sum(r["mean_anxiety"] for r in w_off.metrics[120:])
