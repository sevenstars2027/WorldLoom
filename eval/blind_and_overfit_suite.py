"""Comprehensive Blind-Test Suite (Fresh Unseen Blind D & E + Post-Hoc A/B/C + M4 AI + Anti-Overfitting Audit).

Run ONLY AFTER tagging `v0.6-blind-freeze` so Blind Test D (US Hybrid Corn 1930-1960, Griliches 1957)
and Blind Test E (US Diesel Locomotives 1935-1960, Mansfield 1961) are 100% genuine unseen out-of-sample tests.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from core import load_config, run, save_duckdb
from eval.m3_blind_and_ablation import assert_frozen_universal_params, evaluate_blind_scenario
from eval.m4_recent_ai import evaluate_m4_recent_ai
from eval.metrics_eval import evaluate_uk_textile
from eval.micro_realism import evaluate_micro_realism

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
CRIT_PATH = ROOT / "eval" / "criteria.yaml"


def _prep_df(w, sim_col: str) -> pd.DataFrame:
    df = pd.DataFrame(w.metrics)
    if sim_col == "firm_share_A_k1":
        tot_f = df["firms_A_k0"] + df["firms_A_k1"]
        df["firm_share_A_k1"] = np.where(tot_f > 0, df["firms_A_k1"] / np.maximum(tot_f, 1), np.nan)
    return df


def run_blind_suite(seeds_blind: tuple[int, ...] = (42, 43, 44)) -> dict:
    with open(CRIT_PATH, encoding="utf-8") as f:
        crit = yaml.safe_load(f)

    uk_cfg = load_config(ROOT / "configs/uk_textile_1780_1860.yaml")
    all_hist = [
        ("UK Textile 1780-1860 [CALIBRATION]", "uk_textile_1780_1860", "uk", None, None, None),
        ("US Electrification 1880-1940 [POST-HOC A]", "electrification_1880_1940", "blind", ROOT / "data/us_electrification_1880_1940/adoption.csv", "mech_drive_elec_share", "pen_cap_A_k1"),
        ("US IT 1970-2010 [POST-HOC B]", "it_1970_2010", "blind", ROOT / "data/us_it_1970_2010/adoption.csv", "workplace_computer_share", "emp_share_A_k1"),
        ("US Tractors 1910-1960 [POST-HOC C]", "tractors_1910_1960", "blind", ROOT / "data/us_tractors_1910_1960/adoption.csv", "farms_with_tractors_share", "firm_share_A_k1"),
        ("US Hybrid Corn 1930-1960 [TRUE BLIND D]", "hybrid_corn_1930_1960", "blind", ROOT / "data/us_hybrid_corn_1930_1960/adoption.csv", "hybrid_corn_acreage_share", "firm_share_A_k1"),
        ("US Diesel Locomotives 1935-1960 [TRUE BLIND E]", "diesel_locomotives_1935_1960", "blind", ROOT / "data/us_diesel_locomotives_1935_1960/adoption.csv", "diesel_locomotive_share", "pen_cap_A_k1"),
    ]

    # 1. Strict universal parameter identity check across ALL 6 historical revolutions + AI micro
    for _, name, _, _, _, _ in all_hist[1:]:
        assert_frozen_universal_params(uk_cfg, load_config(ROOT / f"configs/{name}.yaml"), name)
    assert_frozen_universal_params(uk_cfg, load_config(ROOT / "configs/ai_us_ict_2022_2026.yaml"), "ai_us_ict_2022_2026")
    print("OK: 100% IDENTICAL universal parameters verified across ALL 7 micro configs (6 revolutions + AI).\n")

    results = {}
    plot_series = {}
    for label, name, kind, csv_p, obs_col, sim_col in all_hist:
        cfg = load_config(ROOT / f"configs/{name}.yaml")
        is_true_blind = name in ("hybrid_corn_1930_1960", "diesel_locomotives_1935_1960")
        seeds = seeds_blind if is_true_blind else (42,)
        seed_runs = []
        for sd in seeds:
            t0 = time.perf_counter()
            w = run(cfg, seed=sd)
            dt = time.perf_counter() - t0
            if sd == 42:
                save_duckdb(RUNS / f"{name}_seed42.duckdb", w)
            df = _prep_df(w, sim_col or "")
            mr = evaluate_micro_realism(df)
            if kind == "uk":
                ev = evaluate_uk_textile(df, cfg, ROOT / "data/uk_textile_1780_1860", CRIT_PATH)
                ch = ev["checks"]
                n_ok = sum(1 for k, v in ch.items() if k != "all_passed" and v)
                n_tot = len(ch) - 1
                failed = [k for k, v in ch.items() if k != "all_passed" and not v]
                seed_runs.append({
                    "seed": sd, "macro": f"{n_ok}/{n_tot}", "all_passed": ch["all_passed"], "failed": failed,
                    "t50_sim": round(ev["pen_out"]["t50_sim"], 2), "t50_obs": round(ev["pen_out"]["t50_obs"], 2),
                    "mae_sim": round(ev["pen_out"]["mae_sim"], 4), "mae_s_curve": round(ev["pen_out"]["mae_s_curve"], 4),
                    "micro": f"{mr['passed_count']}/8 ({mr['composite_score']})", "elapsed": round(dt, 1),
                })
            else:
                ev = evaluate_blind_scenario(df, cfg, csv_p, obs_col, sim_col, crit)
                ch = ev["checks"]
                # Note: Hybrid Corn has theta=0 (biological yield boost, no labor-saving displacement) -> wage/ineq checks noted
                n_ok = sum(1 for k, v in ch.items() if k != "all_passed" and v)
                n_tot = len(ch) - 1
                failed = [k for k, v in ch.items() if k != "all_passed" and not v]
                seed_runs.append({
                    "seed": sd, "macro": f"{n_ok}/{n_tot}", "all_passed": ch["all_passed"], "failed": failed,
                    "t50_sim": round(float(ev["t50_sim"]), 2), "t50_obs": round(float(ev["t50_obs"]), 2),
                    "t50_err": round(float(ev["t50_err"]), 2),
                    "mae_sim": round(float(ev["mae_sim"]), 4),
                    "mae_s_curve": round(float(ev["mae_s_curve"]), 4),
                    "mae_no_change": round(float(ev["mae_no_change"]), 4),
                    "micro": f"{mr['passed_count']}/8 ({mr['composite_score']})", "elapsed": round(dt, 1),
                })
                if sd == 42:
                    plot_series[name] = {"label": label, "ev": ev, "df": df, "cfg": cfg, "sim_col": sim_col}
        results[name] = {"label": label, "runs": seed_runs}
        r0 = seed_runs[0]
        print(f"=== {label} ===")
        for sr in seed_runs:
            print(
                f"  seed={sr['seed']} | MACRO {sr['macro']} (t50={sr['t50_sim']} vs {sr['t50_obs']}, "
                f"MAE={sr['mae_sim']:.3f} vs S-curve={sr['mae_s_curve']:.3f}) | MICRO {sr['micro']} | failed={sr['failed']}"
            )

    # 2. M4 Global + Micro 2022-2026 AI Recent Verification
    print("\n=== M4 Global + Micro 2022-2026 AI Recent Verification (v0.6 Acemoglu/IMF Complementarity) ===")
    ai_res = evaluate_m4_recent_ai(seed=42, save_outputs=True)
    ai_ch = ai_res["checks"]
    ai_ok = sum(1 for k, v in ai_ch.items() if k != "all_passed" and v)
    ai_tot = len(ai_ch) - 1
    ai_failed = [k for k, v in ai_ch.items() if k != "all_passed" and not v]
    print(f"  AI 2022-2026: {ai_ok}/{ai_tot} | all_passed={ai_ch['all_passed']} | failed={ai_failed}")
    print(f"  BTOS MAE={ai_res['btos_comparison']['mae_sim']} vs NC={ai_res['btos_comparison']['mae_no_change']} | Worker 2024.75={ai_res['worker_2024_75']['sim_worker_use']} vs 0.250")
    print(f"  USA Unemp Change={ai_res['labor_canaries']['usa_unemp_change_pp']:+.2f}pp | ICT Squeeze={ai_res['labor_canaries']['usa_ict_hiring_squeeze']} vs Phys={ai_res['labor_canaries']['usa_phys_hiring_squeeze']}")
    results["m4_ai_2022_2026"] = ai_res

    # 3. Anti-Overfitting Robustness Audit (+/-15% random perturbation of ALL universal firm/behavior params on Blind E + UK)
    print("\n=== Anti-Overfitting Robustness Audit (+/-15% Universal Parameter Perturbation, 5 draws) ===")
    rng = np.random.default_rng(202606)
    pert_rows = []
    diesel_base = load_config(ROOT / "configs/diesel_locomotives_1935_1960.yaml")
    for k in range(5):
        c = copy.deepcopy(diesel_base)
        # Scale to 1/2 workers for rapid multi-draw perturbation audit
        c["scale"] = {"workers": 4000, "owners": 300, "regions": 4}
        c["initial"]["firms"] = {"A.k0": 70, "B.k0": 155}
        for t in c["technologies"]:
            if t["sector"] == "A" and t["key"] == "k1":
                t["learn_c0"] = float(t["learn_c0"]) * 0.5
        # Randomly perturb 8 core universal parameters by +/-15% simultaneously
        mults = rng.uniform(0.85, 1.15, size=8)
        c["firm"]["p_review"] *= float(mults[0])
        c["firm"]["rival_review_boost"] *= float(mults[1])
        c["firm"]["peer_review_boost"] *= float(mults[2])
        c["firm"]["payback_median"] *= float(mults[3])
        c["firm"]["peer_weight"] *= float(mults[4])
        c["behavior"]["chi_consume"] *= float(mults[5])
        c["labor"]["p_interview"] = float(np.clip(c["labor"]["p_interview"] * mults[6], 0.45, 0.85))
        c["households"]["mpc_wealth_slope"] *= float(mults[7])
        w = run(c, seed=100 + k)
        df = _prep_df(w, "pen_cap_A_k1")
        ev = evaluate_blind_scenario(df, c, ROOT / "data/us_diesel_locomotives_1935_1960/adoption.csv", "diesel_locomotive_share", "pen_cap_A_k1", crit)
        mr = evaluate_micro_realism(df)
        ch = ev["checks"]
        n_ok = sum(1 for kk, vv in ch.items() if kk != "all_passed" and vv)
        pert_rows.append({
            "draw": k + 1, "t50_sim": round(float(ev["t50_sim"]), 2), "t50_err": round(float(ev["t50_err"]), 2),
            "mae_sim": round(float(ev["mae_sim"]), 4), "mae_s_curve": round(float(ev["mae_s_curve"]), 4),
            "macro_passed": f"{n_ok}/{len(ch)-1}", "beats_both": bool(ch["beats_no_change"] and ch["beats_s_curve"]),
            "within_10y": bool(ch["inflection_within_10y"]), "micro_score": mr["composite_score"],
        })
        print(f"  draw {k+1}: macro {n_ok}/{len(ch)-1} | t50={ev['t50_sim']:.1f} (err {ev['t50_err']:.1f}y) | MAE={ev['mae_sim']:.3f} vs S={ev['mae_s_curve']:.3f} | micro={mr['composite_score']}")
    results["anti_overfit_perturbation"] = pert_rows

    _plot_blind_gallery(plot_series, RUNS / "v06_blind_suite_gallery.png")
    (RUNS / "v06_blind_suite_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return results


def _plot_blind_gallery(plot_series: dict, out_path: Path) -> None:
    keys = ["electrification_1880_1940", "it_1970_2010", "tractors_1910_1960", "hybrid_corn_1930_1960", "diesel_locomotives_1935_1960"]
    present = [k for k in keys if k in plot_series]
    fig, axes = plt.subplots(1, len(present), figsize=(3.9 * len(present), 4.0), dpi=150)
    if len(present) == 1:
        axes = [axes]
    for ax, k in zip(axes, present):
        item = plot_series[k]
        ev, df, cfg, scol = item["ev"], item["df"], item["cfg"], item["sim_col"]
        sy = float(cfg["meta"]["start_year"])
        sim_y = sy + (df["month"].to_numpy(float) - 1.0) / 12.0
        if scol == "emp_share_A_k1":
            tot = df["emp_A_k0"] + df["emp_A_k1"]
            s_val = np.where(tot > 0, df["emp_A_k1"] / np.maximum(tot, 1), np.nan)
        else:
            s_val = df[scol].to_numpy(float)
        ax.plot(sim_y, 100 * s_val, color="#2563EB", lw=2.2, label="WorldLoom Sim")
        ax.scatter(ev["years"], [100 * v for v in ev["obs"]], color="#DC2626", s=34, zorder=5, label="History")
        ax.plot(ev["years"], [100 * v for v in ev["s_curve"]], color="#D97706", ls="--", lw=1.4, label="S-curve")
        tag = "TRUE BLIND" if k in ("hybrid_corn_1930_1960", "diesel_locomotives_1935_1960") else "POST-HOC"
        ax.set_title(f"{k.split('_')[0].title()} [{tag}]\nt50 err={ev['t50_err']:.1f}y | MAE {ev['mae_sim']:.3f} vs {ev['mae_s_curve']:.3f}", fontsize=8.8)
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_blind_suite()
