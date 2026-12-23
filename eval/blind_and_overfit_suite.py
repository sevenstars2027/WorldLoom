"""Comprehensive Blind-Test Suite for v0.7-blind-freeze (Gathmann & Schonberg Task-Skill Transfer).

Run ONLY AFTER tagging `v0.7-blind-freeze` so:
- True Blind Test F (US Continuous Casting Steel 1965-1995, AISI/IISI/OTA 1980)
- True Blind Test G (US Genetically Engineered Corn 1995-2012, USDA-ERS/NASS)
are 100% genuine unseen out-of-sample tests across BOTH heavy-industry and compatible innovations.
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


def _run_perturbation_audit(
    cfg_path: Path, csv_path: Path, obs_col: str, sim_col: str, crit: dict, rng: np.random.Generator, label: str
) -> list[dict]:
    base = load_config(cfg_path)
    rows = []
    for k in range(5):
        c = copy.deepcopy(base)
        c["scale"] = {"workers": 4000, "owners": 300, "regions": 4}
        c["initial"]["firms"] = {
            kk: max(20, int(round(vv * 0.5))) for kk, vv in c["initial"]["firms"].items()
        }
        for t in c["technologies"]:
            if t["sector"] == "A" and t["key"] == "k1":
                t["learn_c0"] = float(t["learn_c0"]) * 0.5
        # Simultaneously perturb 9 universal parameters by +/-15% (including skill_transfer_tau)
        mults = rng.uniform(0.85, 1.15, size=9)
        c["firm"]["p_review"] *= float(mults[0])
        c["firm"]["rival_review_boost"] *= float(mults[1])
        c["firm"]["peer_review_boost"] *= float(mults[2])
        c["firm"]["payback_median"] *= float(mults[3])
        c["firm"]["peer_weight"] *= float(mults[4])
        c["behavior"]["chi_consume"] *= float(mults[5])
        c["labor"]["p_interview"] = float(np.clip(c["labor"]["p_interview"] * mults[6], 0.45, 0.85))
        c["households"]["mpc_wealth_slope"] *= float(mults[7])
        c["labor"]["skill_transfer_tau"] *= float(mults[8])
        w = run(c, seed=200 + k)
        df = _prep_df(w, sim_col)
        ev = evaluate_blind_scenario(df, c, csv_path, obs_col, sim_col, crit)
        mr = evaluate_micro_realism(df)
        ch = ev["checks"]
        n_ok = sum(1 for kk, vv in ch.items() if kk != "all_passed" and vv)
        rows.append({
            "scenario": label,
            "draw": k + 1,
            "t50_sim": round(float(ev["t50_sim"]), 2) if not np.isnan(ev["t50_sim"]) else None,
            "t50_obs": round(float(ev["t50_obs"]), 2),
            "t50_err": round(float(ev["t50_err"]), 2) if not np.isnan(ev["t50_err"]) else None,
            "mae_sim": round(float(ev["mae_sim"]), 4),
            "mae_s_curve": round(float(ev["mae_s_curve"]), 4),
            "mae_no_change": round(float(ev["mae_no_change"]), 4),
            "macro_passed": f"{n_ok}/{len(ch)-1}",
            "beats_both": bool(ch["beats_no_change"] and ch["beats_s_curve"]),
            "within_10y": bool(ch["inflection_within_10y"]),
            "micro_score": mr["composite_score"],
        })
        print(
            f"  [{label}] draw {k+1}: macro {n_ok}/{len(ch)-1} | t50={ev['t50_sim']:.1f} vs {ev['t50_obs']:.1f} "
            f"(err {ev['t50_err']:.1f}y) | MAE={ev['mae_sim']:.3f} vs S={ev['mae_s_curve']:.3f} | micro={mr['composite_score']}"
        )
    return rows


def run_blind_suite(seeds_blind: tuple[int, ...] = (42, 43, 44)) -> dict:
    with open(CRIT_PATH, encoding="utf-8") as f:
        crit = yaml.safe_load(f)

    uk_cfg = load_config(ROOT / "configs/uk_textile_1780_1860.yaml")
    all_hist = [
        ("UK Textile 1780-1860 [CALIBRATION]", "uk_textile_1780_1860", "uk", None, None, None),
        ("US Electrification 1880-1940 [POST-HOC A]", "electrification_1880_1940", "blind", ROOT / "data/us_electrification_1880_1940/adoption.csv", "mech_drive_elec_share", "pen_cap_A_k1"),
        ("US IT 1970-2010 [POST-HOC B]", "it_1970_2010", "blind", ROOT / "data/us_it_1970_2010/adoption.csv", "workplace_computer_share", "emp_share_A_k1"),
        ("US Tractors 1910-1960 [POST-HOC C]", "tractors_1910_1960", "blind", ROOT / "data/us_tractors_1910_1960/adoption.csv", "farms_with_tractors_share", "firm_share_A_k1"),
        ("US Hybrid Corn 1930-1960 [POST-HOC D]", "hybrid_corn_1930_1960", "blind", ROOT / "data/us_hybrid_corn_1930_1960/adoption.csv", "hybrid_corn_acreage_share", "firm_share_A_k1"),
        ("US Diesel Locomotives 1935-1960 [POST-HOC E]", "diesel_locomotives_1935_1960", "blind", ROOT / "data/us_diesel_locomotives_1935_1960/adoption.csv", "diesel_locomotive_share", "pen_cap_A_k1"),
        ("US Continuous Casting Steel 1965-1995 [TRUE BLIND F]", "continuous_casting_1965_1995", "blind", ROOT / "data/us_continuous_casting_1965_1995/adoption.csv", "continuous_casting_share", "pen_out_A_k1"),
        ("US GE Corn 1995-2012 [TRUE BLIND G]", "ge_corn_1995_2012", "blind", ROOT / "data/us_ge_corn_1995_2012/adoption.csv", "ge_corn_acreage_share", "firm_share_A_k1"),
    ]

    # 1. Strict universal parameter identity check across ALL 9 micro configs (8 revolutions + AI)
    for _, name, _, _, _, _ in all_hist[1:]:
        assert_frozen_universal_params(uk_cfg, load_config(ROOT / f"configs/{name}.yaml"), name)
    assert_frozen_universal_params(uk_cfg, load_config(ROOT / "configs/ai_us_ict_2022_2026.yaml"), "ai_us_ict_2022_2026")
    print("OK: 100% IDENTICAL universal parameters verified across ALL 9 micro configs (8 revolutions + AI).\n")

    results = {}
    plot_series = {}
    for label, name, kind, csv_p, obs_col, sim_col in all_hist:
        cfg = load_config(ROOT / f"configs/{name}.yaml")
        is_true_blind = name in ("continuous_casting_1965_1995", "ge_corn_1995_2012")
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
                n_ok = sum(1 for k, v in ch.items() if k != "all_passed" and v)
                n_tot = len(ch) - 1
                failed = [k for k, v in ch.items() if k != "all_passed" and not v]
                core_adopt_ok = bool(
                    ch["exact_conservation"]
                    and ch["inflection_within_10y"]
                    and ch["beats_no_change"]
                    and ch["beats_s_curve"]
                    and ch["direction_old_job_decline"]
                    and ch["micro_precautionary_saving"]
                    and ch["micro_reallocation"]
                )
                seed_runs.append({
                    "seed": sd, "macro": f"{n_ok}/{n_tot}", "all_passed": ch["all_passed"],
                    "core_adoption_passed": core_adopt_ok, "failed": failed,
                    "t50_sim": round(float(ev["t50_sim"]), 2) if not np.isnan(ev["t50_sim"]) else None,
                    "t50_obs": round(float(ev["t50_obs"]), 2),
                    "t50_err": round(float(ev["t50_err"]), 2) if not np.isnan(ev["t50_err"]) else None,
                    "mae_sim": round(float(ev["mae_sim"]), 4),
                    "mae_s_curve": round(float(ev["mae_s_curve"]), 4),
                    "mae_no_change": round(float(ev["mae_no_change"]), 4),
                    "end_prod_mult": round(float(ev["end_prod_mult"]), 2),
                    "micro": f"{mr['passed_count']}/8 ({mr['composite_score']})", "elapsed": round(dt, 1),
                })
                if sd == 42:
                    plot_series[name] = {"label": label, "ev": ev, "df": df, "cfg": cfg, "sim_col": sim_col}
        results[name] = {"label": label, "runs": seed_runs}
        print(f"=== {label} ===")
        for sr in seed_runs:
            print(
                f"  seed={sr['seed']} | MACRO {sr['macro']} (t50={sr['t50_sim']} vs {sr['t50_obs']}, "
                f"MAE={sr['mae_sim']:.3f} vs S-curve={sr['mae_s_curve']:.3f}) | MICRO {sr['micro']} | failed={sr['failed']}"
            )

    # 2. M4 Global + Micro 2022-2026 AI Recent Verification
    print("\n=== M4 Global + Micro 2022-2026 AI Recent Verification (v0.7) ===")
    ai_res = evaluate_m4_recent_ai(seed=42, save_outputs=True)
    ai_ch = ai_res["checks"]
    ai_ok = sum(1 for k, v in ai_ch.items() if k != "all_passed" and v)
    ai_tot = len(ai_ch) - 1
    ai_failed = [k for k, v in ai_ch.items() if k != "all_passed" and not v]
    print(f"  AI 2022-2026: {ai_ok}/{ai_tot} | all_passed={ai_ch['all_passed']} | failed={ai_failed}")
    print(f"  BTOS MAE={ai_res['btos_comparison']['mae_sim']} vs NC={ai_res['btos_comparison']['mae_no_change']} | Worker 2024.75={ai_res['worker_2024_75']['sim_worker_use']} vs 0.250")
    print(f"  USA Unemp Change={ai_res['labor_canaries']['usa_unemp_change_pp']:+.2f}pp | ICT Squeeze={ai_res['labor_canaries']['usa_ict_hiring_squeeze']} vs Phys={ai_res['labor_canaries']['usa_phys_hiring_squeeze']}")
    results["m4_ai_2022_2026"] = ai_res

    # 3. Anti-Overfitting Robustness Audit (+/-15% simultaneous random perturbation of 9 universal params)
    print("\n=== Anti-Overfitting Robustness Audit (+/-15% on 9 Universal Params, 5 draws each on Blind F & G) ===")
    rng = np.random.default_rng(202607)
    pert_f = _run_perturbation_audit(
        ROOT / "configs/continuous_casting_1965_1995.yaml",
        ROOT / "data/us_continuous_casting_1965_1995/adoption.csv",
        "continuous_casting_share", "pen_out_A_k1", crit, rng, "Blind F Steel",
    )
    pert_g = _run_perturbation_audit(
        ROOT / "configs/ge_corn_1995_2012.yaml",
        ROOT / "data/us_ge_corn_1995_2012/adoption.csv",
        "ge_corn_acreage_share", "firm_share_A_k1", crit, rng, "Blind G GE Corn",
    )
    results["anti_overfit_perturbation_F"] = pert_f
    results["anti_overfit_perturbation_G"] = pert_g

    _plot_blind_gallery(plot_series, RUNS / "v07_blind_suite_gallery.png")
    (RUNS / "v07_blind_suite_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return results


def _plot_blind_gallery(plot_series: dict, out_path: Path) -> None:
    keys = [
        "electrification_1880_1940",
        "it_1970_2010",
        "tractors_1910_1960",
        "hybrid_corn_1930_1960",
        "diesel_locomotives_1935_1960",
        "continuous_casting_1965_1995",
        "ge_corn_1995_2012",
    ]
    present = [k for k in keys if k in plot_series]
    ncols = 4
    nrows = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 7.6), dpi=150)
    axes_flat = axes.ravel()
    titles = {
        "electrification_1880_1940": "Electrification [POST-HOC A]",
        "it_1970_2010": "IT Computers [POST-HOC B]",
        "tractors_1910_1960": "Tractors [POST-HOC C]",
        "hybrid_corn_1930_1960": "Hybrid Corn [POST-HOC D]",
        "diesel_locomotives_1935_1960": "Diesel Rail [POST-HOC E]",
        "continuous_casting_1965_1995": "Continuous Casting [TRUE BLIND F]",
        "ge_corn_1995_2012": "GE Corn [TRUE BLIND G]",
    }
    for i, ax in enumerate(axes_flat):
        if i >= len(present):
            ax.axis("off")
            continue
        k = present[i]
        item = plot_series[k]
        ev, df, cfg, scol = item["ev"], item["df"], item["cfg"], item["sim_col"]
        sy = float(cfg["meta"]["start_year"])
        sim_y = sy + (df["month"].to_numpy(float) - 1.0) / 12.0
        if scol == "emp_share_A_k1":
            tot = df["emp_A_k0"] + df["emp_A_k1"]
            s_val = np.where(tot > 0, df["emp_A_k1"] / np.maximum(tot, 1), np.nan)
        else:
            s_val = df[scol].to_numpy(float)
        is_tb = k in ("continuous_casting_1965_1995", "ge_corn_1995_2012")
        line_col = "#059669" if is_tb else "#2563EB"
        ax.plot(sim_y, 100 * s_val, color=line_col, lw=2.3, label="WorldLoom Sim")
        ax.scatter(ev["years"], [100 * v for v in ev["obs"]], color="#DC2626", s=34, zorder=5, label="History")
        ax.plot(ev["years"], [100 * v for v in ev["s_curve"]], color="#D97706", ls="--", lw=1.4, label="S-curve")
        t_err_str = f"{ev['t50_err']:.1f}y" if not np.isnan(ev["t50_err"]) else "NaN"
        ax.set_title(
            f"{titles[k]}\nt50 err={t_err_str} | MAE {ev['mae_sim']:.3f} vs S={ev['mae_s_curve']:.3f}",
            fontsize=8.8,
            fontweight="bold" if is_tb else "normal",
        )
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_blind_suite()
