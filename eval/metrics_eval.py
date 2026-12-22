"""Comprehensive historical & micro-behavior evaluation for WorldLoom runs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .baselines import (
    crossing_down_year,
    crossing_year,
    mae,
    no_change_baseline,
    rmse,
    simple_s_curve_extrapolation,
)


def load_uk_textile_data(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    d = Path(data_dir)
    adopt = pd.read_csv(d / "weaving_adoption.csv")
    wages = pd.read_csv(d / "wages_and_productivity.csv")
    with open(d / "manifest.yaml", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    return adopt, wages, manifest


def sim_at_years(sim_df: pd.DataFrame, start_year: float, col: str, target_years: np.ndarray) -> np.ndarray:
    """Sample simulated monthly series at given calendar years via linear interpolation."""
    sim_years = start_year + (sim_df["month"].to_numpy(dtype=np.float64) - 1.0) / 12.0
    vals = sim_df[col].to_numpy(dtype=np.float64)
    # Handle NaNs cleanly
    valid = ~np.isnan(vals)
    if valid.sum() < 2:
        return np.full(len(target_years), np.nan)
    return np.interp(target_years, sim_years[valid], vals[valid], left=np.nan, right=np.nan)


def evaluate_uk_textile(
    sim_df: pd.DataFrame,
    cfg: dict,
    data_dir: str | Path,
    criteria_path: str | Path,
) -> dict:
    """Evaluate a simulation run against UK 1780-1860 textile historical data and micro benchmarks."""
    adopt, wages, _ = load_uk_textile_data(data_dir)
    with open(criteria_path, encoding="utf-8") as f:
        criteria = yaml.safe_load(f)

    start_year = float(cfg["meta"].get("start_year", 1780))
    end_year = float(cfg["meta"].get("end_year", 1860))
    fit_max_pen = float(criteria["baseline_settings"]["simple_s_curve_fit_max_pen"])
    sim_years = start_year + (sim_df["month"].to_numpy(dtype=np.float64) - 1.0) / 12.0

    # Restrict historical rows to simulation window [start_year, end_year + 1]
    ad_win = adopt[(adopt["year"] >= start_year) & (adopt["year"] <= end_year + 1.0)].copy()
    wg_win = wages[(wages["year"] >= start_year) & (wages["year"] <= end_year + 1.0)].copy()

    # ------------------------------------------------- 1. Penetration (output share & employment/unit share)
    sim_df = sim_df.copy()
    tot_a_emp = sim_df["emp_A_k0"] + sim_df["emp_A_k1"]
    sim_df["emp_share_A_k1"] = np.where(tot_a_emp > 0, sim_df["emp_A_k1"] / np.maximum(tot_a_emp, 1), np.nan)

    def eval_pen(obs_col: str, sim_col: str) -> dict:
        m = ad_win[obs_col].notna()
        oy = ad_win.loc[m, "year"].to_numpy(dtype=np.float64)
        ov = ad_win.loc[m, obs_col].to_numpy(dtype=np.float64)
        # Clip eval year to max simulated year (e.g., 1861 return evaluated at 1860 end)
        oy_clip = np.minimum(oy, sim_years[-1])
        sp = sim_at_years(sim_df, start_year, sim_col, oy_clip)
        nc = no_change_baseline(oy, oy, ov)
        sc = simple_s_curve_extrapolation(oy, oy, ov, fit_max_pen=fit_max_pen)

        t50_obs = crossing_year(oy, ov, 0.50)
        t50_sim = crossing_year(sim_years, sim_df[sim_col].to_numpy(dtype=np.float64), 0.50)
        t10_obs, t90_obs = crossing_year(oy, ov, 0.10), crossing_year(oy, ov, 0.90)
        t10_sim = crossing_year(sim_years, sim_df[sim_col].to_numpy(dtype=np.float64), 0.10)
        t90_sim = crossing_year(sim_years, sim_df[sim_col].to_numpy(dtype=np.float64), 0.90)

        # Max annual slope (5-year window on sim, consecutive obs on history)
        obs_slopes = np.diff(ov) / np.maximum(np.diff(oy), 1e-6)
        sv = sim_df[sim_col].to_numpy(dtype=np.float64)
        if len(sv) > 60:
            sim_slopes = (sv[60:] - sv[:-60]) / 5.0
            max_slope_sim = float(np.max(sim_slopes))
        else:
            max_slope_sim = float("nan")

        return {
            "years": oy.tolist(),
            "obs": ov.tolist(),
            "sim": sp.tolist(),
            "no_change": nc.tolist(),
            "s_curve": sc["pred"].tolist(),
            "s_curve_fit_years": sc["fit_years"],
            "mae_sim": mae(sp, ov),
            "rmse_sim": rmse(sp, ov),
            "mae_no_change": mae(nc, ov),
            "mae_s_curve": mae(sc["pred"], ov),
            "t50_obs": t50_obs,
            "t50_sim": t50_sim,
            "t50_s_curve": sc["t50"],
            "t50_err": abs(t50_sim - t50_obs) if not (np.isnan(t50_sim) or np.isnan(t50_obs)) else float("nan"),
            "dur_10_90_obs": (t90_obs - t10_obs) if not (np.isnan(t10_obs) or np.isnan(t90_obs)) else float("nan"),
            "dur_10_90_sim": (t90_sim - t10_sim) if not (np.isnan(t10_sim) or np.isnan(t90_sim)) else float("nan"),
            "max_slope_obs": float(np.max(obs_slopes)) if len(obs_slopes) else float("nan"),
            "max_slope_sim": max_slope_sim,
        }

    pen_cap = eval_pen("loom_share_power", "emp_share_A_k1")   # workstation/unit share (apples-to-apples with loom count share)
    pen_out = eval_pen("output_share_power", "pen_out_A_k1")   # output share (apples-to-apples with cloth output share)

    # ------------------------------------------------- 2. Old-job decline & transition lag
    # Historical handloom decline from its 1820 peak (1820-1860)
    hl_m = ad_win["handloom_weavers_gb"].notna() & (ad_win["year"] >= 1820)
    hl_y = ad_win.loc[hl_m, "year"].to_numpy(dtype=np.float64)
    hl_raw = ad_win.loc[hl_m, "handloom_weavers_gb"].to_numpy(dtype=np.float64)
    hl_norm = hl_raw / hl_raw[0]  # 1820 peak = 1.0

    emp0 = sim_df["emp_A_k0"].to_numpy(dtype=np.float64)
    # Normalize simulated A.k0 employment to its 1800-1820 steady pre-displacement average
    base_mask = (sim_years >= max(start_year + 5, 1800)) & (sim_years <= 1820)
    emp0_base = float(emp0[base_mask].mean()) if base_mask.any() else float(emp0[:12].mean())
    emp0_norm_series = emp0 / max(emp0_base, 1.0)
    sim_hl_norm = np.interp(np.minimum(hl_y, sim_years[-1]), sim_years, emp0_norm_series)
    nc_hl = no_change_baseline(hl_y, hl_y, hl_norm)

    t_old_drop20 = crossing_down_year(sim_years, emp0_norm_series, 0.80, after_year=1800)
    t_old_drop50_sim = crossing_down_year(sim_years, emp0_norm_series, 0.50, after_year=1800)
    t_old_drop50_obs = crossing_down_year(hl_y, hl_norm, 0.50, after_year=1820)

    # Old-job decline to new-job replacement lag: years from A.k0 falling 50% until A.k1 reaches 50% of final level
    emp1 = sim_df["emp_A_k1"].to_numpy(dtype=np.float64)
    emp1_end = float(emp1[-24:].mean())
    emp1_norm = emp1 / max(emp1_end, 1.0)
    t_new_gain50 = crossing_year(sim_years, emp1_norm, 0.50)
    u_ser = sim_df["unemp_rate"].to_numpy(dtype=np.float64)
    post_shock = sim_years >= 1815
    u_post = u_ser[post_shock]
    y_post = sim_years[post_shock]
    peak_i = int(np.argmax(u_post)) if len(u_post) else 0
    peak_u_year = float(y_post[peak_i]) if len(y_post) else float("nan")
    peak_u_val = float(u_post[peak_i]) if len(u_post) else float("nan")
    job_lag_years = (t_new_gain50 - t_old_drop50_sim) if not (np.isnan(t_new_gain50) or np.isnan(t_old_drop50_sim)) else float("nan")

    old_job = {
        "years": hl_y.tolist(),
        "obs_norm": hl_norm.tolist(),
        "sim_norm": sim_hl_norm.tolist(),
        "no_change": nc_hl.tolist(),
        "mae_sim": mae(sim_hl_norm, hl_norm),
        "mae_no_change": mae(nc_hl, hl_norm),
        "t50_drop_obs": t_old_drop50_obs,
        "t50_drop_sim": t_old_drop50_sim,
        "t20_drop_sim": t_old_drop20,
        "t50_new_gain_sim": t_new_gain50,
        "peak_unemp_year": peak_u_year,
        "peak_unemp_rate": peak_u_val,
        "old_to_new_job_lag_years": job_lag_years,
    }

    # ------------------------------------------------- 3. Wage & income divergence
    wr_m = wg_win["wage_ratio_hl_to_fac"].notna()
    wr_y = wg_win.loc[wr_m, "year"].to_numpy(dtype=np.float64)
    wr_obs = wg_win.loc[wr_m, "wage_ratio_hl_to_fac"].to_numpy(dtype=np.float64)
    # Simulated ratio: A.k0 wage / (A.k1 wage if active else B.k0 wage)
    w_ak0 = sim_df["wage_A_k0"].to_numpy(dtype=np.float64)
    w_ak1 = sim_df["wage_A_k1"].to_numpy(dtype=np.float64)
    w_bk0 = sim_df["wage_B_k0"].to_numpy(dtype=np.float64)
    e_ak0 = sim_df["emp_A_k0"].to_numpy(dtype=np.float64)
    e_ak1 = sim_df["emp_A_k1"].to_numpy(dtype=np.float64)
    ref_w = np.where(e_ak1 >= 5, w_ak1, w_bk0)
    w_ratio_sim_ser = np.where((e_ak0 >= 5) & (ref_w > 0), w_ak0 / ref_w, np.nan)
    # Sample at observed years (nearest valid within +/- 2 years if A.k0 still exists)
    valid_wr = ~np.isnan(w_ratio_sim_ser)
    wr_sim = np.interp(wr_y, sim_years[valid_wr], w_ratio_sim_ser[valid_wr], left=np.nan, right=np.nan) if valid_wr.sum() >= 2 else np.full(len(wr_y), np.nan)
    nc_wr = no_change_baseline(wr_y, wr_y, wr_obs)

    pre_wr = float(np.nanmean(w_ratio_sim_ser[(sim_years >= 1800) & (sim_years <= 1815)])) if valid_wr.any() else float("nan")
    min_wr = float(np.nanmin(w_ratio_sim_ser[sim_years >= 1815])) if (valid_wr & (sim_years >= 1815)).any() else float("nan")

    gini_ser = sim_df["income_gini"].to_numpy(dtype=np.float64)
    gini_pre = float(gini_ser[(sim_years >= 1795) & (sim_years <= 1815)].mean())
    gini_peak = float(gini_ser[sim_years >= 1815].max())
    gini_end = float(gini_ser[-12:].mean())

    wages_eval = {
        "years": wr_y.tolist(),
        "obs_ratio": wr_obs.tolist(),
        "sim_ratio": wr_sim.tolist(),
        "no_change": nc_wr.tolist(),
        "mae_sim": mae(wr_sim, wr_obs),
        "mae_no_change": mae(nc_wr, wr_obs),
        "sim_pre_ratio": pre_wr,
        "sim_min_ratio": min_wr,
        "gini_pre": gini_pre,
        "gini_peak": gini_peak,
        "gini_end": gini_end,
        "gini_rise": gini_peak - gini_pre,
    }

    # ------------------------------------------------- 4. Productivity timing & multiple
    prod_ser = sim_df["productivity_A"].to_numpy(dtype=np.float64)
    prod_base = float(prod_ser[(sim_years >= 1790) & (sim_years <= 1810)].mean())
    prod_mult_ser = prod_ser / max(prod_base, 1e-9)
    pm_m = wg_win["weaving_prod_ratio"].notna()
    pm_y = wg_win.loc[pm_m, "year"].to_numpy(dtype=np.float64)
    pm_obs = wg_win.loc[pm_m, "weaving_prod_ratio"].to_numpy(dtype=np.float64)
    pm_sim = np.interp(pm_y, sim_years, prod_mult_ser)
    t_prod_150 = crossing_year(sim_years, prod_mult_ser, 1.5)
    t_prod_200 = crossing_year(sim_years, prod_mult_ser, 2.0)

    productivity_eval = {
        "years": pm_y.tolist(),
        "obs_mult": pm_obs.tolist(),
        "sim_mult": pm_sim.tolist(),
        "t_prod_plus50pct": t_prod_150,
        "t_prod_2x": t_prod_200,
        "end_mult": float(prod_mult_ser[-12:].mean()),
        "price_A_drop_pct": float(100.0 * (1.0 - sim_df["price_A"].iloc[-12:].mean() / sim_df["price_A"].iloc[120:240].mean())),
    }

    # ------------------------------------------------- 5. Micro-behavior validation
    hi_s = sim_df["saving_rate_hi_anx"].to_numpy(dtype=np.float64)
    lo_s = sim_df["saving_rate_lo_anx"].to_numpy(dtype=np.float64)
    pair_m = (~np.isnan(hi_s)) & (~np.isnan(lo_s))
    anx_saving_gap_pp = float(100.0 * np.median(hi_s[pair_m] - lo_s[pair_m])) if pair_m.any() else float("nan")
    hi_beats_lo_frac = float(np.mean(hi_s[pair_m] > lo_s[pair_m])) if pair_m.any() else float("nan")

    # Precautionary saving slope: employed saving rate (weighted avg of hi/lo or lo_s/hi_s) vs unemployment rate
    # Use worker_saving_rate vs unemp_rate over transition window where unemp varies
    trans = (sim_years >= 1810) & (sim_years <= 1855)
    u_tr = u_ser[trans]
    # Approximate employed saving rate cleanly from saving_rate_hi_anx / lo_s or hi_s when available, else worker_saving_rate
    anx_tr = sim_df["mean_anxiety"].to_numpy(dtype=np.float64)[trans]
    sav_emp_tr = np.where(pair_m[trans], 0.5 * (hi_s[trans] + lo_s[trans]),
                          np.where(~np.isnan(lo_s[trans]), lo_s[trans], sim_df["worker_saving_rate"].to_numpy(dtype=np.float64)[trans]))
    if np.std(u_tr) > 1e-4:
        slope_sav_u = float(np.polyfit(u_tr, sav_emp_tr, 1)[0])
    else:
        slope_sav_u = float("nan")
    if np.std(anx_tr) > 1e-4:
        slope_sav_anx = float(np.polyfit(anx_tr, sav_emp_tr, 1)[0])
    else:
        slope_sav_anx = float("nan")

    switches_total = int(sim_df["total_switches"].iloc[-1])
    retrain_total = int(sim_df["retrain_done"].sum())
    micro_eval = {
        "anx_saving_gap_pp": anx_saving_gap_pp,
        "hi_beats_lo_frac": hi_beats_lo_frac,
        "saving_slope_on_unemp": slope_sav_u,           # Mody et al. (2012) benchmark ~ +0.30 pp/pp
        "saving_slope_on_anxiety": slope_sav_anx,
        "total_switches": switches_total,
        "retrain_completed": retrain_total,
        "end_unemp_rate": float(u_ser[-12:].mean()),
        "end_reemployment_proxy": float(1.0 - u_ser[-12:].mean()),
    }

    # ------------------------------------------------- 6. Conservation & criteria scorecard
    max_res = max(
        int(sim_df[c].abs().max())
        for c in ("res_money", "res_loans", "res_goods_max", "res_capital", "res_labor")
    )
    mc = criteria["macro_criteria"]
    mic = criteria["micro_criteria"]
    checks = {
        "exact_conservation": max_res == 0,
        "inflection_cap_within_10y": (not np.isnan(pen_cap["t50_err"])) and (pen_cap["t50_err"] <= mc["inflection_year_max_abs_error"]),
        "inflection_out_within_10y": (not np.isnan(pen_out["t50_err"])) and (pen_out["t50_err"] <= mc["inflection_year_max_abs_error"]),
        "pen_cap_beats_no_change": pen_cap["mae_sim"] < pen_cap["mae_no_change"],
        "pen_cap_beats_s_curve": pen_cap["mae_sim"] < pen_cap["mae_s_curve"],
        "pen_out_beats_no_change": pen_out["mae_sim"] < pen_out["mae_no_change"],
        "pen_out_beats_s_curve": pen_out["mae_sim"] < pen_out["mae_s_curve"],
        "old_job_beats_no_change": old_job["mae_sim"] < old_job["mae_no_change"],
        "direction_old_job_decline": float(emp0_norm_series[-12:].mean()) < 0.30,
        "direction_wage_divergence": (not np.isnan(min_wr)) and (min_wr < pre_wr * 0.75),
        "direction_productivity_jump": productivity_eval["end_mult"] > 2.0,
        "direction_inequality_rise": wages_eval["gini_rise"] > 0.01,
        "micro_precautionary_saving": (not np.isnan(anx_saving_gap_pp)) and (anx_saving_gap_pp > 0.0) and (hi_beats_lo_frac > 0.5),
        "micro_reallocation": switches_total > 0,
    }
    checks["all_passed"] = all(checks.values())

    return {
        "pen_cap": pen_cap,
        "pen_out": pen_out,
        "old_job": old_job,
        "wages": wages_eval,
        "productivity": productivity_eval,
        "micro": micro_eval,
        "max_conservation_residual": max_res,
        "checks": checks,
    }
