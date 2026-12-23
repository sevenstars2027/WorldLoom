"""M4 Frozen-Rule Recent AI Verification (2022.9 - 2026.9) & Multi-Era Comparison Report.

Evaluates BOTH:
  1. 104-node Global Coarse-Grid (13 economies x 8 ISIC sectors) with OECD ICIO/trade propagation
  2. 8,000-agent Frozen v0.4 Micro-Sandbox (US ICT/Finance/Professional Services)

Against published 2022-2026 real-world empirical data (U.S. Census BTOS, Bick-Blandin-Deming 2024,
Stanford HAI 2025, Eloundou et al. 2024, IMF Cazzaniga et al. 2024, Brynjolfsson et al. 2025).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core import load_config, run, save_duckdb
from core.global_grid import load_global_config, load_global_table, run_global
from eval.baselines import mae, no_change_baseline
from eval.m3_blind_and_ablation import assert_frozen_universal_params

ROOT = Path(__file__).resolve().parents[1]
GLOBAL_CFG_PATH = ROOT / "configs" / "global_ai_2022_2026.yaml"
MICRO_AI_CFG_PATH = ROOT / "configs" / "ai_us_ict_2022_2026.yaml"
UK_REF_CFG_PATH = ROOT / "configs" / "uk_textile_1780_1860.yaml"
TABLE_PATH = ROOT / "data" / "global_icio_onet" / "global_icio_13x8.json"
OBS_CSV = ROOT / "data" / "ai_2022_2026" / "adoption_and_signals.csv"
RUNS_DIR = ROOT / "runs"


def evaluate_m4_recent_ai(seed: int = 42, save_outputs: bool = True) -> dict:
    # 1. Verify strict universal-parameter freeze between UK v0.4 and US AI micro config
    uk_cfg = load_config(UK_REF_CFG_PATH)
    ai_micro_cfg = load_config(MICRO_AI_CFG_PATH)
    assert_frozen_universal_params(uk_cfg, ai_micro_cfg, "ai_us_ict_2022_2026")

    global_cfg = load_global_config(GLOBAL_CFG_PATH)
    table = load_global_table(TABLE_PATH)
    obs = pd.read_csv(OBS_CSV)

    # 2. Run 104-node Global Coarse Grid (48 months: 2022.9 -> 2026.9)
    t0 = time.perf_counter()
    gw = run_global(global_cfg, table, seed=seed)
    t_global = time.perf_counter() - t0

    # 3. Run 8,000-agent Frozen v0.4 Micro-Sandbox (48 months: 2022.9 -> 2026.9)
    t1 = time.perf_counter()
    mw = run(ai_micro_cfg, seed=seed)
    t_micro = time.perf_counter() - t1
    df_micro = pd.DataFrame(mw.metrics)

    if save_outputs:
        save_duckdb(RUNS_DIR / f"ai_us_ict_2022_2026_seed{seed}.duckdb", mw)

    start_y = float(global_cfg["meta"]["start_year"])
    sim_years = np.array([start_y + (r["month"] - 1) / 12.0 for r in gw.history])

    # Extract USA aggregate & sector series from GlobalWorld
    usa_idx = next(i for i, c in enumerate(gw.countries) if c["iso3"] == "USA")
    usa_all_firm = np.array([r["countries"][usa_idx]["adopt_firm"] for r in gw.history])
    usa_all_active = np.array([r["countries"][usa_idx]["adopt_active"] for r in gw.history])
    usa_all_worker = np.array([r["countries"][usa_idx]["worker_use"] for r in gw.history])
    usa_unemp = np.array([r["countries"][usa_idx]["unemp_rate"] for r in gw.history])

    # Track per-sector USA end-of-window adoption & hiring squeeze
    usa_ict_id = next(n["id"] for n in gw.nodes_meta if n["key"] == "USA.ICT_FIN")
    usa_con_id = next(n["id"] for n in gw.nodes_meta if n["key"] == "USA.CON")
    usa_agr_id = next(n["id"] for n in gw.nodes_meta if n["key"] == "USA.AGR")

    # Re-extract USA.ICT_FIN trajectory from frames (stride=1 for 48m!)
    fr_years = np.array([start_y + (fr["m"] - 1) / 12.0 for fr in gw.frames])
    usa_ict_firm = np.array([fr["nodes_adopt"][usa_ict_id] for fr in gw.frames])
    usa_con_firm = np.array([fr["nodes_adopt"][usa_con_id] for fr in gw.frames])
    usa_agr_firm = np.array([fr["nodes_adopt"][usa_agr_id] for fr in gw.frames])

    # Compare against U.S. Census BTOS all-firms observations
    m_all = obs["btos_us_all_firms"].notna()
    oy_all = obs.loc[m_all, "year"].to_numpy(float)
    ov_all = obs.loc[m_all, "btos_us_all_firms"].to_numpy(float)
    sim_at_btos = np.interp(oy_all, sim_years, usa_all_firm)
    nc_btos = no_change_baseline(oy_all, oy_all, ov_all)
    mae_btos_sim = mae(sim_at_btos, ov_all)
    mae_btos_nc = mae(nc_btos, ov_all)

    # Compare against BTOS Information + Professional Services leader observations
    m_ict = obs["btos_us_ict_prof_firms"].notna()
    oy_ict = obs.loc[m_ict, "year"].to_numpy(float)
    ov_ict = obs.loc[m_ict, "btos_us_ict_prof_firms"].to_numpy(float)
    sim_at_ict = np.interp(oy_ict, fr_years, usa_ict_firm)
    mae_ict_sim = mae(sim_at_ict, ov_ict)

    # Compare against Bick-Blandin-Deming 2024.75 worker weekly work adoption
    worker_sim_24 = float(np.interp(2024.75, sim_years, usa_all_worker))
    firm_active_24 = float(np.interp(2024.75, sim_years, usa_all_active))

    # Cross-country AE vs EM exposure & adoption gradient (IMF Cazzaniga et al. 2024)
    last_c = gw.history[-1]["countries"]
    ae_adopt = float(np.mean([last_c[i]["adopt_firm"] for i, c in enumerate(gw.countries) if c["group"] == "AE"]))
    em_adopt = float(np.mean([last_c[i]["adopt_firm"] for i, c in enumerate(gw.countries) if c["group"] == "EM"]))
    non_us_low_conf = all(c["exposure_confidence"] == "low" for c in gw.countries if c["iso3"] != "USA")

    # Early labor-market check ("Canaries in the Coal Mine", Brynjolfsson et al. 2025)
    usa_u_chg_pp = float(100.0 * (usa_unemp[-1] - usa_unemp[0]))
    ict_squeeze = float(gw.hiring_squeeze[usa_ict_id])
    phys_squeeze = float(0.5 * (gw.hiring_squeeze[usa_con_id] + gw.hiring_squeeze[usa_agr_id]))

    # Micro-sandbox checks
    micro_max_res = max(int(df_micro[c].abs().max()) for c in ("res_money", "res_loans", "res_goods_max", "res_capital", "res_labor"))
    global_max_res = max(int(r["res_labor"]) for r in gw.history)
    micro_pen_end = float(df_micro["pen_cap_A_k1"].iloc[-1])
    micro_u_end = float(df_micro["unemp_rate"].iloc[-1])
    micro_anx_peak = float(df_micro["mean_anxiety"].max())

    # IO/trade spillover verification on major trade hubs
    io_spill_mag = float(np.mean(np.abs(gw.io_cost_shock) + np.abs(gw.io_demand_shock)))
    deu_mfg_props = gw.top_propagation_sources(next(n["id"] for n in gw.nodes_meta if n["key"] == "DEU.MFG_H"), k=4)
    ind_ict_props = gw.top_propagation_sources(next(n["id"] for n in gw.nodes_meta if n["key"] == "IND.ICT_FIN"), k=4)

    # Pre-registered M4 Recent Check Criteria
    checks = {
        "exact_conservation_global_and_micro": (global_max_res == 0) and (micro_max_res == 0),
        "btos_all_firms_beats_no_change": bool(mae_btos_sim < mae_btos_nc),
        "btos_all_firms_monotonic_and_band": bool(usa_all_firm[-1] > usa_all_firm[0] and 0.10 <= usa_all_firm[-1] <= 0.45),
        "ict_leads_overall_and_physical": bool(
            usa_ict_firm[-1] >= 1.5 * usa_all_firm[-1]
            and usa_ict_firm[-1] >= 3.0 * max(usa_con_firm[-1], usa_agr_firm[-1], 1e-6)
        ),
        "worker_adoption_leads_firm_integration_2024": bool(worker_sim_24 > firm_active_24),
        "imf_ae_leads_em_and_low_conf_tagged": bool(ae_adopt > em_adopt and non_us_low_conf),
        "canaries_no_mass_crash_but_ict_squeeze": bool(abs(usa_u_chg_pp) < 4.5 and ict_squeeze > phys_squeeze * 2.0),
        "io_trade_propagation_active": bool(io_spill_mag > 1e-4 and len(deu_mfg_props) >= 3),
    }
    checks["all_passed"] = all(checks.values())

    result = {
        "frozen_tag": "v0.5-m4-freeze",
        "seed": seed,
        "global_cfg_hash": gw.cfg_hash,
        "global_final_hash": gw.hashes[-1],
        "micro_cfg_hash": mw.cfg_hash,
        "micro_final_hash": mw.hashes[-1],
        "elapsed_global_s": round(t_global, 3),
        "elapsed_micro_s": round(t_micro, 2),
        "checks": checks,
        "btos_comparison": {
            "years": oy_all.tolist(),
            "obs_all_firms": ov_all.tolist(),
            "sim_all_firms": [round(float(x), 4) for x in sim_at_btos],
            "no_change": [round(float(x), 4) for x in nc_btos],
            "mae_sim": round(float(mae_btos_sim), 4),
            "mae_no_change": round(float(mae_btos_nc), 4),
            "ict_years": oy_ict.tolist(),
            "obs_ict_prof": ov_ict.tolist(),
            "sim_ict_prof": [round(float(x), 4) for x in sim_at_ict],
            "mae_ict": round(float(mae_ict_sim), 4),
        },
        "worker_2024_75": {
            "obs_weekly_work": 0.250,
            "sim_worker_use": round(worker_sim_24, 4),
            "sim_firm_active": round(firm_active_24, 4),
        },
        "cross_country": {
            "ae_mean_adopt_end": round(ae_adopt, 4),
            "em_mean_adopt_end": round(em_adopt, 4),
            "non_us_all_low_confidence": non_us_low_conf,
            "countries_end": last_c,
        },
        "labor_canaries": {
            "usa_unemp_change_pp": round(usa_u_chg_pp, 2),
            "usa_ict_hiring_squeeze": round(ict_squeeze, 3),
            "usa_phys_hiring_squeeze": round(phys_squeeze, 3),
            "micro_us_ict_pen_end": round(micro_pen_end, 4),
            "micro_us_ict_unemp_end": round(micro_u_end, 4),
            "micro_us_ict_anx_peak": round(micro_anx_peak, 3),
        },
        "io_spillovers": {
            "mean_io_shock": round(io_spill_mag, 5),
            "deu_mfg_h_top_sources": deu_mfg_props,
            "ind_ict_fin_top_sources": ind_ict_props,
        },
    }

    if save_outputs:
        _plot_m4_verification(sim_years, usa_all_firm, usa_all_worker, fr_years, usa_ict_firm, usa_con_firm, obs, last_c, gw.countries, RUNS_DIR / "m4_ai_2022_2026_verification.png")
        (RUNS_DIR / "m4_recent_ai_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    return result


def _plot_m4_verification(sim_y, usa_all, usa_worker, fr_y, usa_ict, usa_con, obs, last_c, countries, out_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=150)

    # Panel 1: US Firm & Worker AI Adoption vs BTOS + Bick-Blandin-Deming
    ax = axes[0]
    ax.plot(sim_y, 100 * usa_all, color="#2563EB", lw=2.3, label="Sim: US All Firms")
    ax.plot(fr_y, 100 * usa_ict, color="#7C3AED", lw=2.2, label="Sim: US ICT/Finance/Prof")
    ax.plot(sim_y, 100 * usa_worker, color="#059669", lw=1.8, ls="--", label="Sim: US Worker Tool Use")
    ax.plot(fr_y, 100 * usa_con, color="#64748B", lw=1.5, ls=":", label="Sim: US Construction")
    m1 = obs["btos_us_all_firms"].notna()
    ax.scatter(obs.loc[m1, "year"], 100 * obs.loc[m1, "btos_us_all_firms"], color="#DC2626", s=46, zorder=5, label="Census BTOS All Firms")
    m2 = obs["btos_us_ict_prof_firms"].notna()
    ax.scatter(obs.loc[m2, "year"], 100 * obs.loc[m2, "btos_us_ict_prof_firms"], color="#EA580C", marker="D", s=50, zorder=5, label="Census BTOS Info+Prof")
    m3 = obs["worker_genai_weekly_us"].notna()
    ax.scatter(obs.loc[m3, "year"], 100 * obs.loc[m3, "worker_genai_weekly_us"], color="#059669", marker="^", s=60, zorder=5, label="BBD 2024 Worker Weekly")
    ax.set_title("U.S. AI Adoption: Sim vs 2022–2026 Reality")
    ax.set_xlabel("Year")
    ax.set_ylabel("Adoption (%)")
    ax.set_ylim(0, 55)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="upper left")

    # Panel 2: Cross-Country Adoption (AE vs EM, Low-Confidence Flagged)
    ax2 = axes[1]
    order = np.argsort([c["adopt_firm"] for c in last_c])
    names = [f"{countries[i]['iso3']}{'' if countries[i]['exposure_confidence']=='high' else '*'}" for i in order]
    vals = [100 * last_c[i]["adopt_firm"] for i in order]
    cols = ["#2563EB" if countries[i]["group"] == "AE" else ("#EA580C" if countries[i]["group"] == "EM" else "#64748B") for i in order]
    ax2.barh(names, vals, color=cols)
    ax2.set_title("2026 End Firm AI Adoption (*=Low O*NET Conf)")
    ax2.set_xlabel("Firm Adoption (%)")
    ax2.grid(axis="x", alpha=0.25)

    # Panel 3: Country Anxiety vs Entry-Level Hiring Squeeze
    ax3 = axes[2]
    for i, cm in enumerate(last_c):
        col = "#2563EB" if countries[i]["group"] == "AE" else ("#EA580C" if countries[i]["group"] == "EM" else "#64748B")
        ax3.scatter(100 * cm["hiring_squeeze"], cm["anxiety"], s=max(45, countries[i]["gdp_bn_usd"] / 80), color=col, alpha=0.82, edgecolors="#0f172a", lw=0.6)
        ax3.annotate(countries[i]["iso3"], (100 * cm["hiring_squeeze"], cm["anxiety"]), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
    ax3.set_title("2026 Hiring Squeeze vs Anxiety (Bubble=GDP)")
    ax3.set_xlabel("Entry Hiring Squeeze Index (%)")
    ax3.set_ylabel("Mean Anxiety")
    ax3.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    res = evaluate_m4_recent_ai(seed=42, save_outputs=True)
    ch = res["checks"]
    n_ok = sum(1 for k, v in ch.items() if k != "all_passed" and v)
    n_tot = len(ch) - 1
    print(f"\n=== M4 Frozen-Rule 2022-2026 AI Recent Verification ({res['frozen_tag']}) ===")
    print(f"PASSED: {n_ok}/{n_tot} | all_passed={ch['all_passed']} | global={res['elapsed_global_s']}s | micro={res['elapsed_micro_s']}s")
    for k, v in ch.items():
        if k != "all_passed":
            print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("\nBTOS All Firms:", res["btos_comparison"])
    print("Worker 2024.75:", res["worker_2024_75"])
    print("AE vs EM:", res["cross_country"]["ae_mean_adopt_end"], "vs", res["cross_country"]["em_mean_adopt_end"])
    print("Labor Canaries:", res["labor_canaries"])
    print("DEU.MFG_H Top IO Sources:", res["io_spillovers"]["deu_mfg_h_top_sources"])
