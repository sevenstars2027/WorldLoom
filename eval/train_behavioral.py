"""Systematic Behavioral Coefficient Trainer & Micro-Human Realism Calibrator (v0.4).

Optimizes universal individual decision coefficients strictly against:
  1. 8 peer-reviewed real-world human micro-behavioral laws (data/micro_benchmarks/benchmarks.yaml)
  2. M2 historical calibration anchor (UK Cotton Weaving 1780-1860)

NEVER peeks at held-out Blind Test C (US Tractors 1910-1960) during training.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from core import deep_merge, load_config, run
from eval.metrics_eval import evaluate_uk_textile
from eval.micro_realism import evaluate_micro_realism

ROOT = Path(__file__).resolve().parents[1]
UK_CFG_PATH = ROOT / "configs" / "uk_textile_1780_1860.yaml"
UK_DATA_DIR = ROOT / "data" / "uk_textile_1780_1860"
CRITERIA_PATH = ROOT / "eval" / "criteria.yaml"


def default_v04_patch() -> dict:
    """Initial literature-anchored v0.4 universal human decision coefficients."""
    return {
        "households": {
            "subsistence_ratio": 0.30,
            "subs_dep_weight": 0.15,
            "mpc_wealth_slope": 0.32,
            "mpc_min": 0.50,
            "mpc_poor_cap": 0.96,
            "cw_wealth_taper": 0.12,
            "demographics_enabled": True,
            "retire_age": 65.0,
            "retrain": {
                "local_belief_weight": 0.65,
                "rel_dep_trigger": 0.25,
                "tenure_cost": 0.65,
                "social_proof_weight": 1.20,
            },
        },
        "labor": {
            "n_referral_cand": 2,
            "p_referral": 0.14,
            "referral_bonus": 0.08,
            "p_interview": 0.56,
            "duration_scar": 0.08,
            "duration_scar_floor": 0.42,
            "discourage_search_drag": 0.30,
            "dep_mobility_drag": 0.38,
            "anx_mobility_push": 0.45,
            "age_switch_premium": 0.07,
            "disp_skill_loss": 0.25,
            "wage_skill_elast": 0.52,
            "upskill_attention_bar": 0.72,
        },
        "behavior": {
            "present_bias_beta": [4.0, 3.5],
            "adaptability_beta": [3.0, 3.0],
            "ref_wage_up": 0.08,
            "ref_wage_down": 0.018,
            "habit_speed": 0.06,
            "dep_buffer_weight": 0.35,
            "discourage_rate": 0.07,
            "a0": 2.10,
            "a_rel_dep": 1.25,
            "a_habit": 0.65,
            "a_discourage": 0.75,
            "chi_consume": 0.35,
            "chi_rel_search": 1.80,
            "tenure_ojs_drag": 0.40,
        },
    }


def _scale_cfg(cfg: dict, worker_scale: float) -> dict:
    if worker_scale >= 0.999:
        return cfg
    c = copy.deepcopy(cfg)
    c["scale"]["workers"] = int(round(c["scale"]["workers"] * worker_scale))
    c["scale"]["owners"] = int(round(c["scale"]["owners"] * worker_scale))
    for k in list(c["initial"]["firms"].keys()):
        c["initial"]["firms"][k] = max(10, int(round(c["initial"]["firms"][k] * worker_scale)))
    for t in c["technologies"]:
        if t["sector"] == "A" and t["key"] == "k1":
            t["learn_c0"] = float(t["learn_c0"]) * worker_scale
    return c


def evaluate_candidate(base_cfg: dict, patch: dict, seed: int = 42, worker_scale: float = 1.0) -> dict:
    cfg = _scale_cfg(deep_merge(base_cfg, patch), worker_scale)
    t0 = time.perf_counter()
    w = run(cfg, seed=seed)
    elapsed = time.perf_counter() - t0
    df = pd.DataFrame(w.metrics)
    ev = evaluate_uk_textile(df, cfg, UK_DATA_DIR, CRITERIA_PATH)
    mr = evaluate_micro_realism(df)

    # Joint objective: 0..100 (micro realism 55% + macro calibration 45%)
    macro_pass = sum(1 for k, v in ev["checks"].items() if k != "all_passed" and v)
    macro_tot = len(ev["checks"]) - 1
    out_mae = ev["pen_out"]["mae_sim"]
    cap_mae = ev["pen_cap"]["mae_sim"]
    t50_err = 0.5 * (ev["pen_out"]["t50_err"] + ev["pen_cap"]["t50_err"])
    macro_fit = (
        60.0 * (macro_pass / macro_tot)
        + 20.0 * max(0.0, 1.0 - (out_mae + cap_mae) / 0.25)
        + 20.0 * max(0.0, 1.0 - t50_err / 10.0)
    )
    if not ev["checks"]["exact_conservation"]:
        macro_fit = 0.0
    joint = 0.55 * mr["composite_score"] + 0.45 * macro_fit
    # Soft preference for historically plausible transition unemployment (3%-22%)
    peak_u = float(df["unemp_rate"].max())
    if peak_u > 0.22:
        joint -= 25.0 * (peak_u - 0.22)
    # Bonus for passing ALL 8 micro laws and ALL 14 macro checks
    if mr["all_passed"]:
        joint += 8.0
    if ev["checks"]["all_passed"]:
        joint += 6.0

    return {
        "joint": round(float(joint), 2),
        "micro_score": mr["composite_score"],
        "micro_passed": mr["passed_count"],
        "micro_total": mr["total_count"],
        "macro_passed": macro_pass,
        "macro_total": macro_tot,
        "out_t50": round(float(ev["pen_out"]["t50_sim"]), 2),
        "out_mae": round(float(out_mae), 4),
        "cap_t50": round(float(ev["pen_cap"]["t50_sim"]), 2),
        "cap_mae": round(float(cap_mae), 4),
        "mean_anx_peak": round(float(df["mean_anxiety"].max()), 3),
        "mean_u_peak": round(float(df["unemp_rate"].max()), 3),
        "elapsed": round(elapsed, 2),
        "ev": ev,
        "mr": mr,
        "patch": patch,
    }


def print_report(res: dict, label: str = "Diagnostic") -> None:
    print(f"\n================ {label} (joint={res['joint']}, {res['elapsed']}s) ================")
    ev, mr = res["ev"], res["mr"]
    failed_m = [k for k, v in ev["checks"].items() if k != "all_passed" and not v]
    print(
        f"MACRO UK Textile: {res['macro_passed']}/{res['macro_total']} "
        f"| out50={res['out_t50']} (obs {ev['pen_out']['t50_obs']:.1f}, MAE={res['out_mae']:.4f}) "
        f"| cap50={res['cap_t50']} (obs {ev['pen_cap']['t50_obs']:.1f}, MAE={res['cap_mae']:.4f}) "
        f"| peakAnx={res['mean_anx_peak']} peakU={100*res['mean_u_peak']:.1f}%"
    )
    if failed_m:
        print(f"  Macro failed: {failed_m}")
    print(f"MICRO 8-Dim Realism: {mr['passed_count']}/{mr['total_count']} (composite={mr['composite_score']}/100)")
    for d in mr["dimensions"]:
        tag = "PASS" if d["passed"] else "FAIL"
        print(f"  [{tag}] {d['score']:5.1f} | {d['key']:32s} | {d['sim_display']} (target: {d['target_display']})")


def _sample_patch(rng: np.random.Generator, base: dict, sigma: float = 1.0) -> dict:
    """Sample a literature-bounded behavioral parameter vector."""
    p = copy.deepcopy(base)

    def draw(cur: float, lo: float, hi: float) -> float:
        if sigma >= 0.99:
            return round(float(rng.uniform(lo, hi)), 4)
        span = (hi - lo) * sigma
        return round(float(np.clip(cur + rng.normal(0.0, span * 0.35), lo, hi)), 4)

    hh = p["households"]
    hh["subsistence_ratio"] = draw(hh["subsistence_ratio"], 0.22, 0.40)
    hh["subs_dep_weight"] = draw(hh["subs_dep_weight"], 0.10, 0.22)
    hh["mpc_wealth_slope"] = draw(hh["mpc_wealth_slope"], 0.22, 0.55)
    hh["mpc_min"] = draw(hh["mpc_min"], 0.40, 0.58)
    hh["cw_wealth_taper"] = draw(hh["cw_wealth_taper"], 0.06, 0.22)
    hh["retrain"]["tenure_cost"] = draw(hh["retrain"]["tenure_cost"], 0.25, 0.75)
    hh["retrain"]["social_proof_weight"] = draw(hh["retrain"]["social_proof_weight"], 0.70, 1.70)
    hh["retrain"]["rel_dep_trigger"] = draw(hh["retrain"]["rel_dep_trigger"], 0.15, 0.36)

    lb = p["labor"]
    lb["p_referral"] = draw(lb["p_referral"], 0.08, 0.22)
    lb["referral_bonus"] = draw(lb["referral_bonus"], 0.04, 0.14)
    lb["p_interview"] = draw(lb["p_interview"], 0.45, 0.72)
    lb["duration_scar"] = draw(lb["duration_scar"], 0.04, 0.14)
    lb["duration_scar_floor"] = draw(lb["duration_scar_floor"], 0.35, 0.55)
    lb["discourage_search_drag"] = draw(lb["discourage_search_drag"], 0.18, 0.45)
    lb["age_switch_premium"] = draw(lb["age_switch_premium"], 0.03, 0.11)
    lb["disp_skill_loss"] = draw(lb["disp_skill_loss"], 0.18, 0.35)
    lb["wage_skill_elast"] = draw(lb["wage_skill_elast"], 0.40, 0.72)
    lb["upskill_attention_bar"] = draw(lb["upskill_attention_bar"], 0.66, 0.78)

    bc = p["behavior"]
    bc["a0"] = draw(bc["a0"], 1.55, 2.50)
    bc["a_rel_dep"] = draw(bc["a_rel_dep"], 0.80, 2.20)
    bc["a_habit"] = draw(bc["a_habit"], 0.40, 1.20)
    bc["a_discourage"] = draw(bc["a_discourage"], 0.40, 1.30)
    bc["chi_consume"] = draw(bc["chi_consume"], 0.25, 0.55)
    bc["chi_rel_search"] = draw(bc["chi_rel_search"], 1.00, 3.20)
    bc["tenure_ojs_drag"] = draw(bc["tenure_ojs_drag"], 0.25, 0.85)
    bc["discourage_rate"] = draw(bc["discourage_rate"], 0.04, 0.14)
    return p


def train(n_explore: int = 24, n_refine: int = 12, seed_opt: int = 2026) -> dict:
    base_cfg = load_config(UK_CFG_PATH)
    rng = np.random.default_rng(seed_opt)

    print(f"Stage 0: Baseline v0.4 default evaluation (full 8,000 scale)...")
    best_full = evaluate_candidate(base_cfg, default_v04_patch(), seed=42, worker_scale=1.0)
    print_report(best_full, "Baseline v0.4 Default")

    print(f"\nStage 1: Exploring {n_explore} literature-bounded behavioral candidates (0.5x scale)...")
    pool = []
    # Include default patch at 0.5x for fair ranking
    r0 = evaluate_candidate(base_cfg, default_v04_patch(), seed=42, worker_scale=0.5)
    pool.append(r0)
    print(f"  [00] joint={r0['joint']:6.2f} micro={r0['micro_passed']}/8 ({r0['micro_score']:5.1f}) macro={r0['macro_passed']}/14 out50={r0['out_t50']}")
    for i in range(1, n_explore + 1):
        cand = _sample_patch(rng, default_v04_patch(), sigma=1.0)
        r = evaluate_candidate(base_cfg, cand, seed=42, worker_scale=0.5)
        pool.append(r)
        print(f"  [{i:02d}] joint={r['joint']:6.2f} micro={r['micro_passed']}/8 ({r['micro_score']:5.1f}) macro={r['macro_passed']}/14 out50={r['out_t50']} cap50={r['cap_t50']}")

    pool.sort(key=lambda x: x["joint"], reverse=True)
    top_seeds = pool[:3]

    print(f"\nStage 2: Local refinement ({n_refine} perturbations around top-3 at 0.5x scale)...")
    for i in range(n_refine):
        parent = top_seeds[i % len(top_seeds)]["patch"]
        cand = _sample_patch(rng, parent, sigma=0.30)
        r = evaluate_candidate(base_cfg, cand, seed=42, worker_scale=0.5)
        pool.append(r)
        print(f"  [R{i+1:02d}] joint={r['joint']:6.2f} micro={r['micro_passed']}/8 ({r['micro_score']:5.1f}) macro={r['macro_passed']}/14 out50={r['out_t50']} cap50={r['cap_t50']}")

    pool.sort(key=lambda x: x["joint"], reverse=True)

    print("\nStage 3: Full-scale (8,000 workers) verification of top 4 candidates...")
    full_cands = [best_full]
    for rank, item in enumerate(pool[:4], 1):
        rf = evaluate_candidate(base_cfg, item["patch"], seed=42, worker_scale=1.0)
        full_cands.append(rf)
        print_report(rf, f"Full-Scale Top-{rank}")

    full_cands.sort(key=lambda x: x["joint"], reverse=True)
    winner = full_cands[0]

    print("\nStage 4: Multi-seed stability verification (seeds=42, 7, 101)...")
    seed_summaries = []
    for sd in (42, 7, 101):
        rs = evaluate_candidate(base_cfg, winner["patch"], seed=sd, worker_scale=1.0)
        seed_summaries.append({
            "seed": sd,
            "joint": rs["joint"],
            "micro_passed": rs["micro_passed"],
            "micro_score": rs["micro_score"],
            "macro_passed": rs["macro_passed"],
            "out_t50": rs["out_t50"],
            "cap_t50": rs["cap_t50"],
        })
        print(f"  seed={sd:3d} -> joint={rs['joint']:6.2f} | micro={rs['micro_passed']}/8 ({rs['micro_score']:5.1f}) | macro={rs['macro_passed']}/14 | out50={rs['out_t50']} cap50={rs['cap_t50']}")

    out_path = ROOT / "runs" / "v04_trained_behavioral.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "winner_patch": winner["patch"],
        "winner_summary": {k: v for k, v in winner.items() if k not in ("ev", "mr", "patch")},
        "micro_dimensions": winner["mr"]["dimensions"],
        "multi_seed": seed_summaries,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved trained behavioral parameters to {out_path}")
    return winner


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", action="store_true", help="Run baseline v0.4 diagnostic only")
    ap.add_argument("--train", action="store_true", help="Run full multi-stage behavioral training")
    ap.add_argument("--explore", type=int, default=20)
    ap.add_argument("--refine", type=int, default=10)
    args = ap.parse_args()
    if args.train:
        train(n_explore=args.explore, n_refine=args.refine)
    else:
        cfg = load_config(UK_CFG_PATH)
        r = evaluate_candidate(cfg, default_v04_patch(), seed=42, worker_scale=1.0)
        print_report(r, "Baseline v0.4 Diagnostic")
