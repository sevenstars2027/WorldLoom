"""Tests for M4 Global Coarse-Grid IO/Trade engine, conservation, determinism & micro drill-down."""
from __future__ import annotations

from pathlib import Path

from core import load_config, run
from core.global_grid import build_drilldown_micro_config, load_global_table, run_global

ROOT = Path(__file__).resolve().parents[1]
TABLE_PATH = ROOT / "data" / "global_icio_onet" / "global_icio_13x8.json"
MICRO_BASE = ROOT / "configs" / "uk_textile_1780_1860.yaml"


def _sample_global_cfg() -> dict:
    return {
        "meta": {"name": "test_global", "start_year": 0},
        "run": {"months": 48},
        "tech_wave": {
            "available_from": 1,
            "g_perf": 0.008,
            "g_cost": 0.035,
            "b_learn": 0.08,
            "learn_c0": 1.5,
            "self_iter": 0.0,
        },
        "global_rules": {
            "init_unemp_rate": 0.045,
            "io_damping": 0.72,
            "io_price_passthrough": 0.45,
            "demand_price_elast": 0.70,
            "trade_competitiveness_elast": 0.65,
            "depreciation": 0.005,
            "wage_scale_ref_k_usd": 55.0,
            "wage_payback_elast": 0.45,
            "org_cost_weight": 0.025,
            "payback_median": 36.0,
            "adopt_slope": 2.4,
            "peer_weight": 0.45,
            "p_review": 0.022,
            "adopt_noise": 0.001,
            "worker_tool_speed": 0.045,
            "fire_cap": 0.04,
            "hire_speed": 0.22,
            "retrain_rate": 0.12,
        },
    }


def test_global_table_io_closure_and_confidence_tags():
    table = load_global_table(TABLE_PATH)
    assert table["n_countries"] == 13
    assert table["n_sectors"] == 8
    assert table["n_nodes"] == 104
    assert abs(table["io_closure_residual"]) < 1e-6
    # Spec requirement: O*NET mapped to non-US economies must carry low confidence
    by_iso = {c["iso3"]: c for c in table["countries"]}
    assert by_iso["USA"]["exposure_confidence"] == "high"
    for iso, c in by_iso.items():
        if iso != "USA":
            assert c["exposure_confidence"] == "low", f"{iso} must be tagged low confidence"


def test_global_grid_conservation_determinism_and_io_propagation():
    cfg = _sample_global_cfg()
    gw1 = run_global(cfg, TABLE_PATH, seed=42, months=48)
    gw2 = run_global(cfg, TABLE_PATH, seed=42, months=48)

    assert gw1.hashes == gw2.hashes
    assert all(r["res_labor"] == 0 for r in gw1.history)
    # Adoption advances endogenously and high-exposure ICT_FIN leads physical AGR
    ict_usa = next(n["id"] for n in gw1.nodes_meta if n["key"] == "USA.ICT_FIN")
    agr_ind = next(n["id"] for n in gw1.nodes_meta if n["key"] == "IND.AGR")
    assert gw1.adopt_started[ict_usa] > gw1.adopt_started[agr_ind] * 2.0
    # Propagation attribution finds real upstream/downstream IO links
    props = gw1.top_propagation_sources(next(n["id"] for n in gw1.nodes_meta if n["key"] == "DEU.MFG_H"), k=5)
    assert len(props) >= 3


def test_global_grid_zero_tech_steady_state():
    cfg = _sample_global_cfg()
    cfg["tech_wave"]["available_from"] = 999
    gw = run_global(cfg, TABLE_PATH, seed=42, months=24)
    assert all(r["res_labor"] == 0 for r in gw.history)
    # With no technology shock, global output must remain strictly at baseline 1.000
    assert abs(gw.history[-1]["global_output_idx"] - 1.0) < 1e-6
    assert abs(gw.history[-1]["global_unemp_rate"] - 0.045) < 0.005


def test_global_node_drilldown_to_micro_world_conserves():
    cfg = _sample_global_cfg()
    table = load_global_table(TABLE_PATH)
    base_micro = load_config(MICRO_BASE)
    node_idx = next(n["id"] for n in table["nodes"] if n["key"] == "USA.ICT_FIN")
    m_cfg = build_drilldown_micro_config(base_micro, cfg, table, node_idx, workers=800, months=36)
    w = run(m_cfg, seed=42)
    for row in w.metrics:
        for col in ("res_money", "res_loans", "res_goods_max", "res_capital", "res_labor"):
            assert row[col] == 0
