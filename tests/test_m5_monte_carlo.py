"""Tests for M5 AI long-horizon Monte Carlo engine, conservation, determinism & anti-overfitting."""
from pathlib import Path

import numpy as np
import yaml

from core import load_config, run
from core.global_grid import load_global_config, load_global_table, run_global
from eval.m5_monte_carlo import apply_m5_global_sample, latin_hypercube

ROOT = Path(__file__).resolve().parents[1]


def test_m5_four_tiers_conserve_bounded_and_monotonic_perf():
    with open(ROOT / "configs/m5_ai_projection_2023_2040.yaml", encoding="utf-8") as f:
        m5 = yaml.safe_load(f)
    base_cfg = load_global_config(ROOT / m5["meta"]["base_global_config"])
    table = load_global_table(ROOT / m5["meta"]["table_path"])

    mid_params = {k: 0.5 * (v[0] + v[1]) for k, v in m5["assumptions_block_a"].items()}
    mid_params.update({k: 1.0 for k in m5["epistemic_block_b"]})

    perfs = []
    for tier in m5["self_iteration_tiers"]:
        cfg = apply_m5_global_sample(base_cfg, float(tier["self_iter"]), mid_params, months=204)
        gw = run_global(cfg, table, seed=42, months=204, record_frames=False)
        assert all(r["res_labor"] == 0 for r in gw.history)
        end_p = float(gw.history[-1]["perf_idx"])
        assert np.isfinite(end_p) and 1.0 < end_p <= 250.0
        perfs.append(end_p)
    # Stronger self-iteration produces strictly higher frontier performance index
    assert perfs[0] < perfs[1] < perfs[2] < perfs[3], f"expected monotonic self_iter perf: {perfs}"


def test_m5_branch_replay_bit_exact_determinism():
    with open(ROOT / "configs/m5_ai_projection_2023_2040.yaml", encoding="utf-8") as f:
        m5 = yaml.safe_load(f)
    base_cfg = load_global_config(ROOT / m5["meta"]["base_global_config"])
    table = load_global_table(ROOT / m5["meta"]["table_path"])
    rng = np.random.default_rng(123)
    keys = list(m5["assumptions_block_a"].keys()) + list(m5["epistemic_block_b"].keys())
    bounds = [tuple(m5["assumptions_block_a"][k]) for k in m5["assumptions_block_a"]] + [
        tuple(m5["epistemic_block_b"][k]) for k in m5["epistemic_block_b"]
    ]
    lhs = latin_hypercube(4, bounds, rng)
    params = {k: float(lhs[0, j]) for j, k in enumerate(keys)}

    cfg = apply_m5_global_sample(base_cfg, 0.006, params, months=120)
    gw1 = run_global(cfg, table, seed=300001, months=120, record_frames=False, lean=True)
    gw2 = run_global(cfg, table, seed=300001, months=120, record_frames=True, lean=False)
    assert gw1.state_hash() == gw2.state_hash()
    assert gw1.state_hash() == gw2.history[-1]["state_hash"]


def test_m5_micro_strong_self_iter_conserves_exact_int64():
    cfg = load_config(ROOT / "configs/ai_us_ict_2022_2026.yaml")
    cfg["scale"] = {"workers": 1200, "owners": 100, "regions": 4}
    cfg["initial"]["firms"] = {"A.k0": 30, "B.k0": 50}
    cfg["run"]["months"] = 120
    for t in cfg["technologies"]:
        if t["sector"] == "A" and t["key"] == "k1":
            t["self_iter"] = 0.009
            t["learn_c0"] = float(t["learn_c0"]) * 0.15
    w = run(cfg, seed=77)
    for col in ("res_money", "res_loans", "res_goods_max", "res_capital", "res_labor"):
        assert max(abs(r[col]) for r in w.metrics) == 0
    assert np.isfinite(w.tech.perf_index).all()
    assert float(w.tech.perf_index.max()) <= 250.0


def test_m5_4000_branch_summary_conservation_and_anti_overfitting():
    import json

    sum_p = ROOT / "runs" / "m5_summary.json"
    assert sum_p.exists(), "runs/m5_summary.json missing; run python -m eval.m5_monte_carlo"
    res = json.loads(sum_p.read_text(encoding="utf-8"))
    meta = res["meta"]
    assert meta["total_global_runs"] >= 4000
    assert meta["runs_per_tier"] >= 1000
    assert meta["max_global_conservation_residual"] == 0
    assert meta["max_micro_conservation_residual"] == 0
    # Anti-overfitting proof: core macro outcomes dominated (>=80%) by explicit assumptions over +/-15% calibrated param jitter
    va_map = {r["outcome"]: r for r in res["variance_audit"]}
    for key in ("peak_g_u", "peak_usa_u", "end_g_out", "end_g_adopt", "peak_anx"):
        assert va_map[key]["assumptions_share_pct"] >= 80.0, f"Overfitting risk on {key}: {va_map[key]}"

