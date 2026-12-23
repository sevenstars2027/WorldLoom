"""8-Dimension Real-World Human Micro-Fidelity Scorecard for WorldLoom v0.4.

Measures individual simulated workers directly against 8 peer-reviewed empirical
behavioral laws documented in `data/micro_benchmarks/benchmarks.yaml`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

BENCH_PATH = Path(__file__).resolve().parents[1] / "data" / "micro_benchmarks" / "benchmarks.yaml"


def _band_score(val: float, lo: float, hi: float) -> float:
    """Smooth [0..1] score: 1.0 inside [lo, hi], smoothly decaying outside."""
    if np.isnan(val):
        return 0.0
    if lo <= val <= hi:
        return 1.0
    span = max(hi - lo, abs(lo), 1e-6)
    dist = (lo - val) if val < lo else (val - hi)
    return float(max(0.0, 1.0 - dist / span))


def _min_score(val: float, lo: float, scale: float) -> float:
    if np.isnan(val):
        return 0.0
    if val >= lo:
        return 1.0
    return float(max(0.0, 1.0 - (lo - val) / max(scale, 1e-6)))


def evaluate_micro_realism(df: pd.DataFrame, bench_path: str | Path = BENCH_PATH) -> dict:
    """Evaluate 8 real-world micro-behavioral laws directly from monthly simulation metrics."""
    with open(bench_path, encoding="utf-8") as f:
        bench = yaml.safe_load(f)
    tgt = bench["micro_validation_targets"]

    # Skip initial warm-up year (first 12 months) when computing steady/transition micro laws
    d = df.iloc[12:].copy() if len(df) > 24 else df.copy()

    # 1. MPC wealth gradient (Hand-to-Mouth bottom 25% vs Wealthy top 25%)
    q1 = d["mpc_q1"].to_numpy(float) if "mpc_q1" in d else np.array([np.nan])
    q4 = d["mpc_q4"].to_numpy(float) if "mpc_q4" in d else np.array([np.nan])
    pm = (~np.isnan(q1)) & (~np.isnan(q4))
    mpc_q1_med = float(np.median(q1[pm])) if pm.any() else float("nan")
    mpc_q4_med = float(np.median(q4[pm])) if pm.any() else float("nan")
    mpc_gap_pp = float(100.0 * np.median(q1[pm] - q4[pm])) if pm.any() else float("nan")
    b1 = tgt["mpc_wealth_gradient"]
    pass_mpc = (
        (not np.isnan(mpc_gap_pp))
        and (b1["gap_pp_band"][0] <= mpc_gap_pp <= b1["gap_pp_band"][1])
        and (b1["bottom_q_band"][0] <= mpc_q1_med <= b1["bottom_q_band"][1])
    )
    score_mpc = 0.65 * _band_score(mpc_gap_pp, *b1["gap_pp_band"]) + 0.35 * _band_score(mpc_q1_med, *b1["bottom_q_band"])

    # 2. Precautionary saving under anxiety (Mody et al. 2012)
    hi_s = d["saving_rate_hi_anx"].to_numpy(float)
    lo_s = d["saving_rate_lo_anx"].to_numpy(float)
    am = (~np.isnan(hi_s)) & (~np.isnan(lo_s))
    anx_gap_pp = float(100.0 * np.median(hi_s[am] - lo_s[am])) if am.any() else float("nan")
    hi_beats = float(np.mean(hi_s[am] > lo_s[am])) if am.any() else float("nan")
    b2 = tgt["precautionary_saving_unemployment_slope"]
    pass_prec = (
        (not np.isnan(anx_gap_pp))
        and (anx_gap_pp >= float(b2["hi_vs_lo_anx_gap_pp_min"]))
        and (hi_beats >= float(b2["hi_beats_lo_frac_min"]))
    )
    score_prec = 0.5 * _min_score(anx_gap_pp, float(b2["hi_vs_lo_anx_gap_pp_min"]), 3.0) + 0.5 * _min_score(hi_beats, float(b2["hi_beats_lo_frac_min"]), 0.35)

    # 3. Age gradient in occupational mobility & retraining (Kambourov & Manovskii 2008)
    if "switches_young" in d and "pop_young" in d:
        sw_y = float(d["switches_young"].sum())
        sw_o = float(d["switches_old"].sum())
        pop_y = max(float(d["pop_young"].mean()), 1.0)
        pop_o = max(float(d["pop_old"].mean()), 1.0)
        rate_y = sw_y / pop_y
        rate_o = sw_o / pop_o
        age_ratio = (rate_y / rate_o) if rate_o > 1e-9 else (float("inf") if rate_y > 0 else float("nan"))
    else:
        rate_y = rate_o = age_ratio = float("nan")
    b3 = tgt["age_mobility_ratio"]
    pass_age = (not np.isnan(age_ratio)) and (b3["young_to_older_ratio_band"][0] <= age_ratio <= b3["young_to_older_ratio_band"][1])
    score_age = _band_score(min(age_ratio, 12.0) if not np.isnan(age_ratio) else float("nan"), *b3["young_to_older_ratio_band"])

    # 4. Unemployment duration dependence (Kroft et al. 2013; Krueger & Mueller 2016)
    if "pool_short_u" in d and "pool_long_u" in d:
        ps = float(d["pool_short_u"].sum())
        pl = float(d["pool_long_u"].sum())
        hs = float(d["hires_short_u"].sum())
        hl = float(d["hires_long_u"].sum())
        haz_s = hs / ps if ps >= 10 else float("nan")
        haz_l = hl / pl if pl >= 10 else float("nan")
        dur_ratio = (haz_l / haz_s) if (not np.isnan(haz_s) and not np.isnan(haz_l) and haz_s > 1e-6) else float("nan")
    else:
        haz_s = haz_l = dur_ratio = float("nan")
    b4 = tgt["unemployment_duration_dependence"]
    pass_dur = (not np.isnan(dur_ratio)) and (b4["long_to_short_hazard_ratio_band"][0] <= dur_ratio <= b4["long_to_short_hazard_ratio_band"][1])
    score_dur = _band_score(dur_ratio, *b4["long_to_short_hazard_ratio_band"])

    # 5. Social-network job referral share (Ioannides & Datcher Loury 2004; Topa 2011)
    if "hires_referral" in d:
        tot_h = float(d["hires"].sum())
        ref_share = float(d["hires_referral"].sum()) / tot_h if tot_h > 0 else float("nan")
    else:
        ref_share = float("nan")
    b5 = tgt["social_network_referral_share"]
    pass_ref = (not np.isnan(ref_share)) and (b5["referral_hire_share_band"][0] <= ref_share <= b5["referral_hire_share_band"][1])
    score_ref = _band_score(ref_share, *b5["referral_hire_share_band"])

    # 6. Peer relative deprivation (Card et al. 2012; Fehr & Schmidt 1999)
    if "anx_below_peer" in d and "ojs_below_peer" in d:
        ab = d["anx_below_peer"].to_numpy(float)
        aa = d["anx_above_peer"].to_numpy(float)
        ma = (~np.isnan(ab)) & (~np.isnan(aa))
        peer_anx_gap = float(np.median(ab[ma] - aa[ma])) if ma.any() else float("nan")
        ob = d["ojs_below_peer"].to_numpy(float)
        oa = d["ojs_above_peer"].to_numpy(float)
        mo = (~np.isnan(ob)) & (~np.isnan(oa)) & (oa > 1e-9)
        peer_ojs_ratio = float(np.median(ob[mo] / oa[mo])) if mo.any() else float("nan")
    else:
        peer_anx_gap = peer_ojs_ratio = float("nan")
    b6 = tgt["peer_relative_deprivation"]
    pass_peer = (
        (not np.isnan(peer_anx_gap)) and (peer_anx_gap >= float(b6["anx_gap_below_vs_above_peer_min"]))
        and (not np.isnan(peer_ojs_ratio)) and (peer_ojs_ratio >= float(b6["ojs_ratio_below_vs_above_peer_min"]))
    )
    score_peer = (
        0.5 * _min_score(peer_anx_gap, float(b6["anx_gap_below_vs_above_peer_min"]), 0.04)
        + 0.5 * _min_score(peer_ojs_ratio, float(b6["ojs_ratio_below_vs_above_peer_min"]), 0.25)
    )

    # 7. Tenure status-quo inertia (Topel 1991; Samuelson & Zeckhauser 1988)
    if "switches_low_ten" in d and "pop_low_ten" in d:
        sw_lt = float(d["switches_low_ten"].sum())
        sw_ht = float(d["switches_high_ten"].sum())
        pop_lt = max(float(d["pop_low_ten"].mean()), 1.0)
        pop_ht = max(float(d["pop_high_ten"].mean()), 1.0)
        r_lt = sw_lt / pop_lt
        r_ht = sw_ht / pop_ht
        ten_ratio = (r_lt / r_ht) if r_ht > 1e-9 else (float("inf") if r_lt > 0 else float("nan"))
    else:
        ten_ratio = float("nan")
    b7 = tgt["tenure_status_quo_inertia"]
    pass_ten = (not np.isnan(ten_ratio)) and (ten_ratio >= float(b7["low_to_high_tenure_switch_ratio_min"]))
    score_ten = _min_score(min(ten_ratio, 10.0) if not np.isnan(ten_ratio) else float("nan"), float(b7["low_to_high_tenure_switch_ratio_min"]), 0.6)

    # 8. Displaced worker earnings scarring & reemployment (Jacobson-LaLonde-Sullivan 1993; BLS 2024)
    if "disp_reemp_count" in d and float(d["disp_reemp_count"].sum()) >= 10:
        disp_n = float(d["disp_reemp_count"].sum())
        mean_ratio = float(d["disp_wage_ratio_sum"].sum()) / disp_n
        disp_loss = 1.0 - mean_ratio
    else:
        disp_n = 0.0
        disp_loss = float("nan")
    end_reemp = float(1.0 - d["unemp_rate"].iloc[-24:].mean())
    b8 = tgt["displaced_worker_reemployment_rate"]
    pass_disp = (
        (not np.isnan(disp_loss))
        and (b8["initial_wage_loss_band"][0] <= disp_loss <= b8["initial_wage_loss_band"][1])
        and (b8["reemp_rate_band"][0] <= end_reemp <= 0.995)
    )
    score_disp = 0.65 * _band_score(disp_loss, *b8["initial_wage_loss_band"]) + 0.35 * _band_score(end_reemp, b8["reemp_rate_band"][0], 0.995)

    dimensions = [
        {
            "key": "mpc_wealth_gradient",
            "name": "MPC 财富梯度 (月光族 vs 富裕户)",
            "sim_display": f"底25%={100*mpc_q1_med:.1f}% vs 顶25%={100*mpc_q4_med:.1f}% (差 {mpc_gap_pp:+.1f}pp)" if not np.isnan(mpc_gap_pp) else "无数据",
            "target_display": "差值 +10 ~ +55 pp",
            "source": "Carroll et al. (2017, QE); Kaplan et al. (2014)",
            "value": mpc_gap_pp,
            "score": round(100.0 * score_mpc, 1),
            "passed": bool(pass_mpc),
        },
        {
            "key": "precautionary_saving",
            "name": "焦虑预防性储蓄 (高焦虑 vs 平稳)",
            "sim_display": f"中位差 {anx_gap_pp:+.2f}pp ({100*hi_beats:.0f}%月成立)" if not np.isnan(anx_gap_pp) else "无数据",
            "target_display": "差值 ≥ +1.0pp 且 ≥ 65%月",
            "source": "Mody, Ohnsorge & Sandri (2012, IMF ER)",
            "value": anx_gap_pp,
            "score": round(100.0 * score_prec, 1),
            "passed": bool(pass_prec),
        },
        {
            "key": "age_mobility_ratio",
            "name": "年龄转行梯度 (青年 <35 vs 中老年 ≥45)",
            "sim_display": f"{age_ratio:.2f}×" if not np.isnan(age_ratio) else "无数据",
            "target_display": "1.6× ~ 8.0×",
            "source": "Kambourov & Manovskii (2008, IER); Neal (1999)",
            "value": age_ratio,
            "score": round(100.0 * score_age, 1),
            "passed": bool(pass_age),
        },
        {
            "key": "unemployment_duration_dependence",
            "name": "失业时长瘢痕 (长失 ≥6月 / 短失 ≤3月)",
            "sim_display": f"再就业比 {dur_ratio:.2f} (长{100*haz_l:.1f}% vs 短{100*haz_s:.1f}%)" if not np.isnan(dur_ratio) else "样本不足",
            "target_display": "比率 0.20 ~ 0.88",
            "source": "Kroft et al. (2013, QJE); Krueger & Mueller (2016, JPE)",
            "value": dur_ratio,
            "score": round(100.0 * score_dur, 1),
            "passed": bool(pass_dur),
        },
        {
            "key": "social_network_referral_share",
            "name": "社交网络内推入职占比",
            "sim_display": f"{100*ref_share:.1f}%" if not np.isnan(ref_share) else "无数据",
            "target_display": "18% ~ 58%",
            "source": "Ioannides & Datcher Loury (2004, JEL); Topa (2011)",
            "value": ref_share,
            "score": round(100.0 * score_ref, 1),
            "passed": bool(pass_ref),
        },
        {
            "key": "peer_relative_deprivation",
            "name": "同辈相对剥夺 (低于朋友均薪)",
            "sim_display": f"焦虑差 {peer_anx_gap:+.3f} · 在职求职 {peer_ojs_ratio:.2f}×" if not np.isnan(peer_anx_gap) else "无数据",
            "target_display": "焦虑差 ≥ +0.02 且求职 ≥ 1.10×",
            "source": "Card, Mas, Moretti & Saez (2012, AER); Fehr & Schmidt (1999)",
            "value": peer_ojs_ratio,
            "score": round(100.0 * score_peer, 1),
            "passed": bool(pass_peer),
        },
        {
            "key": "tenure_status_quo_inertia",
            "name": "工龄现状偏差 (短工龄 / 长工龄转行比)",
            "sim_display": f"{ten_ratio:.2f}×" if not np.isnan(ten_ratio) else "无数据",
            "target_display": "≥ 1.30×",
            "source": "Topel (1991, JPE); Samuelson & Zeckhauser (1988)",
            "value": ten_ratio,
            "score": round(100.0 * score_ten, 1),
            "passed": bool(pass_ten),
        },
        {
            "key": "displaced_worker_scarring",
            "name": "受裁员冲击工资瘢痕与再就业",
            "sim_display": f"初期降薪 {100*disp_loss:.1f}% (n={int(disp_n)}) · 就业率 {100*end_reemp:.1f}%" if not np.isnan(disp_loss) else f"样本不足 (n={int(disp_n)})",
            "target_display": "降薪 3% ~ 45% 且就业率 ≥ 55%",
            "source": "Jacobson, LaLonde & Sullivan (1993, AER); BLS (2024)",
            "value": disp_loss,
            "score": round(100.0 * score_disp, 1),
            "passed": bool(pass_disp),
        },
    ]

    passed_count = sum(1 for item in dimensions if item["passed"])
    composite = float(np.mean([item["score"] for item in dimensions]))
    return {
        "composite_score": round(composite, 1),
        "passed_count": passed_count,
        "total_count": len(dimensions),
        "all_passed": passed_count == len(dimensions),
        "dimensions": dimensions,
        "raw": {
            "mpc_q1": mpc_q1_med,
            "mpc_q4": mpc_q4_med,
            "mpc_gap_pp": mpc_gap_pp,
            "anx_gap_pp": anx_gap_pp,
            "hi_beats_lo_frac": hi_beats,
            "age_mobility_ratio": age_ratio,
            "duration_hazard_ratio": dur_ratio,
            "referral_share": ref_share,
            "peer_anx_gap": peer_anx_gap,
            "peer_ojs_ratio": peer_ojs_ratio,
            "tenure_switch_ratio": ten_ratio,
            "disp_wage_loss": disp_loss,
            "end_reemployment": end_reemp,
        },
    }
