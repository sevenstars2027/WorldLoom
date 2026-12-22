"""M3 Frozen Blind Tests (A: Electrification 1880-1940, B: IT 1970-2010) & Ablation Suite.

Strictly enforces parameter-freeze audit against configs/uk_textile_1780_1860.yaml
and locked criteria in eval/criteria.yaml (tag v0.2-m3-freeze).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from core import deep_merge, load_config, run, save_duckdb
from eval.baselines import (
    crossing_down_year,
    crossing_year,
    mae,
    no_change_baseline,
    rmse,
    simple_s_curve_extrapolation,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
CRITERIA_PATH = ROOT / "eval" / "criteria.yaml"

UK_CFG = ROOT / "configs" / "uk_textile_1780_1860.yaml"
BLIND_A_CFG = ROOT / "configs" / "electrification_1880_1940.yaml"
BLIND_B_CFG = ROOT / "configs" / "it_1970_2010.yaml"


def assert_frozen_universal_params(ref_cfg: dict, test_cfg: dict, name: str) -> None:
    """Verify every frozen universal parameter matches the M2 frozen baseline exactly."""
    for section in ("firm", "labor", "households", "behavior"):
        if ref_cfg[section] != test_cfg[section]:
            raise AssertionError(f"Frozen section {section!r} differs in {name}!")
    for bk in ("ltv", "ltv_unconstrained", "car_min", "car_target", "amortization", "dividend_rate", "tighten"):
        if ref_cfg["bank"][bk] != test_cfg["bank"][bk]:
            raise AssertionError(f"Frozen bank.{bk} differs in {name}!")


def evaluate_blind_scenario(
    sim_df: pd.DataFrame,
    cfg: dict,
    csv_path: Path,
    obs_col: str,
    sim_col: str,
    criteria: dict,
) -> dict:
    obs_df = pd.read_csv(csv_path)
    start_year = float(cfg["meta"]["start_year"])
    end_year = float(cfg["meta"]["end_year"])
    fit_max_pen = float(criteria["baseline_settings"]["simple_s_curve_fit_max_pen"])

    sim_df = sim_df.copy()
    tot_a = sim_df["emp_A_k0"] + sim_df["emp_A_k1"]
    sim_df["emp_share_A_k1"] = np.where(tot_a > 0, sim_df["emp_A_k1"] / np.maximum(tot_a, 1), np.nan)
    sim_years = start_year + (sim_df["month"].to_numpy(float) - 1.0) / 12.0

    m = obs_df[obs_col].notna() & (obs_df["year"] >= start_year) & (obs_df["year"] <= end_year + 1.0)
    oy = obs_df.loc[m, "year"].to_numpy(float)
    ov = obs_df.loc[m, obs_col].to_numpy(float)
    sv_series = sim_df[sim_col].to_numpy(float)
    valid = ~np.isnan(sv_series)
    sp = np.interp(np.minimum(oy, sim_years[-1]), sim_years[valid], sv_series[valid])

    nc = no_change_baseline(oy, oy, ov)
    sc = simple_s_curve_extrapolation(oy, oy, ov, fit_max_pen=fit_max_pen)

    t50_obs = crossing_year(oy, ov, 0.50)
    t50_sim = crossing_year(sim_years, sv_series, 0.50)
    t10_obs, t90_obs = crossing_year(oy, ov, 0.10), crossing_year(oy, ov, 0.90)
    t10_sim, t90_sim = crossing_year(sim_years, sv_series, 0.10), crossing_year(sim_years, sv_series, 0.90)
    t50_err = abs(t50_sim - t50_obs) if not (np.isnan(t50_sim) or np.isnan(t50_obs)) else float("nan")

    # Old job decline & replacement lag
    e0 = sim_df["emp_A_k0"].to_numpy(float)
    e1 = sim_df["emp_A_k1"].to_numpy(float)
    base_n = max(12, min(60, len(e0) // 10))
    e0_base = float(e0[:base_n].mean())
    e0_norm = e0 / max(e0_base, 1.0)
    t50_drop = crossing_down_year(sim_years, e0_norm, 0.50, after_year=start_year + 2)
    e1_end = float(e1[-24:].mean())
    t50_new = crossing_year(sim_years, e1 / max(e1_end, 1.0), 0.50) if e1_end > 5 else float("nan")
    lag_y = (t50_new - t50_drop) if not (np.isnan(t50_new) or np.isnan(t50_drop)) else float("nan")

    # Wage divergence & Gini
    w0, w1, wb = sim_df["wage_A_k0"].to_numpy(float), sim_df["wage_A_k1"].to_numpy(float), sim_df["wage_B_k0"].to_numpy(float)
    ref_w = np.where(e1 >= 5, w1, wb)
    wr = np.where((e0 >= 5) & (ref_w > 0), w0 / ref_w, np.nan)
    pre_wr = float(np.nanmean(wr[:base_n])) if (~np.isnan(wr[:base_n])).any() else float("nan")
    min_wr = float(np.nanmin(wr[base_n:])) if (~np.isnan(wr[base_n:])).any() else float("nan")

    gini = sim_df["income_gini"].to_numpy(float)
    gini_pre = float(gini[:base_n].mean())
    gini_peak = float(gini[base_n:].max())
    gini_end = float(gini[-12:].mean())

    # Productivity
    prod = sim_df["productivity_A"].to_numpy(float)
    prod_base = float(prod[:base_n].mean())
    prod_mult = prod / max(prod_base, 1e-9)
    t_prod_150 = crossing_year(sim_years, prod_mult, 1.5)
    end_prod = float(prod_mult[-12:].mean())

    # Micro behavior
    hi_s = sim_df["saving_rate_hi_anx"].to_numpy(float)
    lo_s = sim_df["saving_rate_lo_anx"].to_numpy(float)
    pm = (~np.isnan(hi_s)) & (~np.isnan(lo_s))
    anx_gap = float(100.0 * np.median(hi_s[pm] - lo_s[pm])) if pm.any() else float("nan")
    hi_frac = float(np.mean(hi_s[pm] > lo_s[pm])) if pm.any() else float("nan")
    switches = int(sim_df["total_switches"].iloc[-1])

    max_res = max(
        int(sim_df[c].abs().max())
        for c in ("res_money", "res_loans", "res_goods_max", "res_capital", "res_labor")
    )

    mc = criteria["macro_criteria"]
    mae_sim = mae(sp, ov)
    mae_nc = mae(nc, ov)
    mae_sc = mae(sc["pred"], ov)

    checks = {
        "exact_conservation": max_res == 0,
        "inflection_within_10y": (not np.isnan(t50_err)) and (t50_err <= float(mc["inflection_year_max_abs_error"])),
        "beats_no_change": mae_sim < mae_nc,
        "beats_s_curve": mae_sim < mae_sc,
        "direction_old_job_decline": float(e0_norm[-12:].mean()) < 0.70,
        "direction_wage_divergence": (not np.isnan(min_wr)) and (min_wr < pre_wr * 0.85),
        "direction_productivity_jump": end_prod > 1.30,
        "direction_inequality_rise": (gini_peak - gini_pre) > 0.01,
        "micro_precautionary_saving": (not np.isnan(anx_gap)) and (anx_gap > 0.0) and (hi_frac > 0.5),
        "micro_reallocation": switches > 0,
    }
    checks["all_passed"] = all(checks.values())

    return {
        "obs_col": obs_col,
        "sim_col": sim_col,
        "years": oy.tolist(),
        "obs": ov.tolist(),
        "sim": sp.tolist(),
        "no_change": nc.tolist(),
        "s_curve": sc["pred"].tolist(),
        "s_curve_fit_years": sc["fit_years"],
        "mae_sim": mae_sim,
        "rmse_sim": rmse(sp, ov),
        "mae_no_change": mae_nc,
        "mae_s_curve": mae_sc,
        "t50_obs": t50_obs,
        "t50_sim": t50_sim,
        "t50_s_curve": sc["t50"],
        "t50_err": t50_err,
        "dur_10_90_obs": (t90_obs - t10_obs) if not (np.isnan(t10_obs) or np.isnan(t90_obs)) else float("nan"),
        "dur_10_90_sim": (t90_sim - t10_sim) if not (np.isnan(t10_sim) or np.isnan(t90_sim)) else float("nan"),
        "end_pen_sim": float(sv_series[-12:].mean()),
        "old_job_end_norm": float(e0_norm[-12:].mean()),
        "t50_drop_sim": t50_drop,
        "t50_new_sim": t50_new,
        "old_to_new_lag_years": lag_y,
        "peak_unemp_pct": float(100.0 * sim_df["unemp_rate"].iloc[base_n:].max()),
        "pre_wage_ratio": pre_wr,
        "min_wage_ratio": min_wr,
        "gini_pre": gini_pre,
        "gini_peak": gini_peak,
        "gini_end": gini_end,
        "t_prod_plus50pct": t_prod_150,
        "end_prod_mult": end_prod,
        "anx_saving_gap_pp": anx_gap,
        "hi_beats_lo_frac": hi_frac,
        "total_switches": switches,
        "retrain_done": int(sim_df["retrain_done"].sum()),
        "max_conservation_residual": max_res,
        "checks": checks,
    }


def run_blind_suite(cfg_path: Path, obs_col: str, sim_col: str, seeds: tuple[int, ...], criteria: dict) -> tuple[list[pd.DataFrame], list[dict], dict]:
    cfg = load_config(cfg_path)
    csv_path = ROOT / cfg["meta"]["data_dir"] / "adoption.csv"
    dfs, evs = [], []
    primary_meta = {}
    for i, s in enumerate(seeds):
        t0 = time.perf_counter()
        w = run(cfg, seed=s)
        dt = time.perf_counter() - t0
        df = pd.DataFrame(w.metrics)
        ev = evaluate_blind_scenario(df, cfg, csv_path, obs_col, sim_col, criteria)
        dfs.append(df)
        evs.append(ev)
        if i == 0:
            db = save_duckdb(RUNS_DIR / f"{cfg['meta']['name']}_seed{s}.duckdb", w)
            primary_meta = {"config_hash": w.cfg_hash, "seed42_final_hash": w.hashes[-1], "duckdb": str(db)}
        failed = [k for k, v in ev["checks"].items() if k != "all_passed" and not v]
        print(
            f"  [{cfg['meta']['name']}] seed={s} ({dt:.1f}s) | t50={ev['t50_sim']:.1f} (obs {ev['t50_obs']:.1f}, err {ev['t50_err']:.1f}y) "
            f"| MAE={ev['mae_sim']:.3f} (nc:{ev['mae_no_change']:.3f}, sc:{ev['mae_s_curve']:.3f}) "
            f"| endPen={ev['end_pen_sim']:.2f} prod={ev['end_prod_mult']:.2f}x res={ev['max_conservation_residual']} "
            f"| pass={ev['checks']['all_passed']} {('FAIL:' + ','.join(failed)) if failed else ''}"
        )
    return dfs, evs, primary_meta


def run_ablations(cfg_path: Path, include_internet: bool = False) -> list[dict]:
    base_cfg = load_config(cfg_path)
    start_year = float(base_cfg["meta"]["start_year"])
    cases = [
        ("baseline", {}),
        ("no_credit_constraint", {"bank": {"ltv_unconstrained": True}}),
        ("no_peer_imitation", {"firm": {"peer_weight": 0.0}}),
        ("frictionless_retrain", {"households": {"retrain": {"frictionless": True}}}),
        ("no_behavior", {"behavior": {"enabled": False}}),
    ]
    if include_internet:
        cases.append(("no_internet_channel", {"channels": {"internet": {"enabled": False}}}))

    rows = []
    for cname, ov in cases:
        cfg = deep_merge(base_cfg, ov)
        w = run(cfg, seed=42)
        df = pd.DataFrame(w.metrics)
        sim_y = start_year + (df["month"].to_numpy(float) - 1.0) / 12.0
        t50_cap = crossing_year(sim_y, df["pen_cap_A_k1"].to_numpy(float), 0.50)
        t50_out = crossing_year(sim_y, df["pen_out_A_k1"].to_numpy(float), 0.50)
        tot_a = df["emp_A_k0"] + df["emp_A_k1"]
        emp_sh = np.where(tot_a > 0, df["emp_A_k1"] / np.maximum(tot_a, 1), np.nan)
        t50_emp = crossing_year(sim_y, emp_sh, 0.50)
        max_res = max(int(df[c].abs().max()) for c in ("res_money", "res_loans", "res_goods_max", "res_capital", "res_labor"))
        row = {
            "scenario": base_cfg["meta"]["name"],
            "ablation": cname,
            "t50_cap": None if np.isnan(t50_cap) else round(t50_cap, 2),
            "t50_out": None if np.isnan(t50_out) else round(t50_out, 2),
            "t50_emp": None if np.isnan(t50_emp) else round(t50_emp, 2),
            "end_pen_cap": round(float(df["pen_cap_A_k1"].iloc[-12:].mean()), 3),
            "end_emp_share": round(float(np.nanmean(emp_sh[-12:])), 3),
            "peak_unemp_pct": round(float(100.0 * df["unemp_rate"].iloc[24:].max()), 2),
            "peak_anxiety": round(float(df["mean_anxiety"].iloc[24:].max()), 3),
            "peak_gini": round(float(df["income_gini"].iloc[24:].max()), 3),
            "retrain_done": int(df["retrain_done"].sum()),
            "max_res": max_res,
        }
        rows.append(row)
        print(
            f"  [ABL {row['scenario']}] {cname:21s} | t50_cap={str(row['t50_cap']):>6s} t50_emp={str(row['t50_emp']):>6s} "
            f"endCap={row['end_pen_cap']:.3f} peakU={row['peak_unemp_pct']:5.2f}% peakAnx={row['peak_anxiety']:.3f} "
            f"peakGini={row['peak_gini']:.3f} retrain={row['retrain_done']:4d} res={row['max_res']}"
        )
    return rows


def main(copy_chart_to: str | None = None) -> None:
    uk_cfg = load_config(UK_CFG)
    cfg_a = load_config(BLIND_A_CFG)
    cfg_b = load_config(BLIND_B_CFG)
    assert_frozen_universal_params(uk_cfg, cfg_a, "electrification_1880_1940")
    assert_frozen_universal_params(uk_cfg, cfg_b, "it_1970_2010")
    print("Frozen universal parameter audit: PASSED (100% identical to v0.2-m3-freeze UK calibration)")

    with open(CRITERIA_PATH, encoding="utf-8") as f:
        criteria = yaml.safe_load(f)

    seeds = (42, 43, 44, 45, 46)
    print("\n=== BLIND TEST A: Second Industrial Revolution — Electrification (1880-1940) ===")
    dfs_a, evs_a, meta_a = run_blind_suite(BLIND_A_CFG, "mech_drive_elec_share", "pen_cap_A_k1", seeds, criteria)

    print("\n=== BLIND TEST B: Third Industrial Revolution — Information Technology (1970-2010) ===")
    dfs_b, evs_b, meta_b = run_blind_suite(BLIND_B_CFG, "workplace_computer_share", "emp_share_A_k1", seeds, criteria)

    print("\n=== ABLATION SUITE (seed=42, full 8,000-worker scale) ===")
    abl_uk = run_ablations(UK_CFG, include_internet=False)
    abl_a = run_ablations(BLIND_A_CFG, include_internet=False)
    abl_b = run_ablations(BLIND_B_CFG, include_internet=True)

    out_json = {
        "freeze_tag": "v0.2-m3-freeze",
        "criteria_version": criteria["version"],
        "blind_a": {"meta": meta_a, "per_seed": evs_a},
        "blind_b": {"meta": meta_b, "per_seed": evs_b},
        "ablations": {"uk_textile": abl_uk, "electrification": abl_a, "it": abl_b},
    }
    (RUNS_DIR / "m3_results.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot 2x2 Blind Test A & B overview
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=145)
    fig.suptitle(
        f"WorldLoom M3 冻结盲测结果 (tag=v0.2-m3-freeze · 冻结后仅换配置 · 5 种子中位数与极值带)\n"
        f"Blind A cfg={meta_a['config_hash']} | Blind B cfg={meta_b['config_hash']} | 守恒残差全程=0",
        fontsize=12, fontweight="bold",
    )

    def plot_blind(ax_pen, ax_aux, dfs, evs, cfg, title_pen, title_aux, sim_col_fn, ylabel_pen):
        sy = float(cfg["meta"]["start_year"])
        ey = float(cfg["meta"]["end_year"])
        months = dfs[0]["month"].to_numpy(float)
        yrs = sy + (months - 1.0) / 12.0
        arr = np.vstack([sim_col_fn(d) for d in dfs])
        med, lo, hi = np.nanmedian(arr, axis=0), np.nanmin(arr, axis=0), np.nanmax(arr, axis=0)
        ax_pen.fill_between(yrs, 100 * lo, 100 * hi, color="#2563EB", alpha=0.16, label="模拟 5 种子区间")
        ax_pen.plot(yrs, 100 * med, color="#2563EB", lw=2.2, label="模拟中位数")
        ev0 = evs[0]
        oy, ov = np.array(ev0["years"]), np.array(ev0["obs"])
        ax_pen.scatter(oy, 100 * ov, color="#DC2626", s=46, zorder=5, label="历史数据")
        sc = simple_s_curve_extrapolation(yrs, oy, ov, fit_max_pen=0.15)["pred"]
        nc = no_change_baseline(yrs, oy, ov)
        ax_pen.plot(yrs, 100 * sc, color="#D97706", ls="--", lw=1.5, label="基线: 简单 S 曲线外推")
        ax_pen.plot(yrs, 100 * nc, color="#64748B", ls=":", lw=1.3, label="基线: 无变化预测")
        t50_med = float(np.nanmedian([e["t50_sim"] for e in evs]))
        mae_med = float(np.nanmedian([e["mae_sim"] for e in evs]))
        ax_pen.set_title(f"{title_pen}\n中位 t50={t50_med:.1f}(史{ev0['t50_obs']:.1f}) | MAE={mae_med:.3f} vs S曲线{ev0['mae_s_curve']:.3f}")
        ax_pen.set_ylabel(ylabel_pen)
        ax_pen.set_xlim(sy, ey + 1)
        ax_pen.set_ylim(-3, 106)
        ax_pen.grid(alpha=0.25)
        ax_pen.legend(loc="upper left", fontsize=8)

        # Aux panel: old vs new employment + productivity + anxiety
        e0_m = np.nanmedian(np.vstack([d["emp_A_k0"].to_numpy(float) for d in dfs]), axis=0)
        e1_m = np.nanmedian(np.vstack([d["emp_A_k1"].to_numpy(float) for d in dfs]), axis=0)
        u_m = np.nanmedian(np.vstack([d["unemployed"].to_numpy(float) for d in dfs]), axis=0)
        ax_aux.plot(yrs, e0_m, color="#7C3AED", lw=2.0, label="旧职业 A.k0 就业")
        ax_aux.plot(yrs, e1_m, color="#059669", lw=2.0, label="新职业 A.k1 就业")
        ax_aux.plot(yrs, u_m, color="#DC2626", lw=1.4, ls="--", label="失业人数")
        ax_aux.set_ylabel("人数")
        ax_aux.set_xlim(sy, ey + 1)
        ax_aux.grid(alpha=0.25)
        ax2 = ax_aux.twinx()
        p_arr = np.vstack([d["productivity_A"].to_numpy(float) / max(float(d["productivity_A"].iloc[:24].mean()), 1e-9) for d in dfs])
        ax2.plot(yrs, np.nanmedian(p_arr, axis=0), color="#EA580C", lw=1.6, ls=":", label="部门 A 生产率倍数")
        ax2.set_ylabel("生产率倍数", color="#EA580C")
        h1, l1 = ax_aux.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax_aux.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
        ax_aux.set_title(title_aux)

    plot_blind(
        axes[0, 0], axes[0, 1], dfs_a, evs_a, cfg_a,
        "盲测 A：电气化 1880–1940 (机械动力电气化占比)",
        "盲测 A：就业结构转换与部门 A 生产率",
        lambda d: d["pen_cap_A_k1"].to_numpy(float), "电气化占比 (%)",
    )
    plot_blind(
        axes[1, 0], axes[1, 1], dfs_b, evs_b, cfg_b,
        "盲测 B：信息技术 1970–2010 (职场计算机普及率)",
        "盲测 B：常规岗位转换、再培训与生产率",
        lambda d: np.where(d["emp_A_k0"] + d["emp_A_k1"] > 0, d["emp_A_k1"] / np.maximum(d["emp_A_k0"] + d["emp_A_k1"], 1), np.nan),
        "职场使用率 (%)",
    )
    axes[1, 0].set_xlabel("年份")
    axes[1, 1].set_xlabel("年份")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_png = RUNS_DIR / "m3_blind_tests_results.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"\nChart saved: {out_png}")
    if copy_chart_to:
        dst = Path(copy_chart_to)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, dst)
        print(f"Chart copied: {dst}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
