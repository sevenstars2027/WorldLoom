"""TRUE BLIND TEST C (run strictly once AFTER tag v0.3-m3-posthoc-freeze):
US Agricultural Tractor Mechanization (1910-1960), evaluated against USDA Census farm adoption share.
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

from core import load_config, run, save_duckdb
from eval.baselines import no_change_baseline, simple_s_curve_extrapolation
from eval.m3_blind_and_ablation import (
    UK_CFG,
    assert_frozen_universal_params,
    evaluate_blind_scenario,
    run_ablations,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
CRITERIA_PATH = ROOT / "eval" / "criteria.yaml"
BLIND_C_CFG = ROOT / "configs" / "tractors_1910_1960.yaml"


def main(copy_chart_to: str | None = None) -> None:
    uk_cfg = load_config(UK_CFG)
    cfg_c = load_config(BLIND_C_CFG)
    assert_frozen_universal_params(uk_cfg, cfg_c, "tractors_1910_1960")
    print("Frozen universal parameter audit for Blind Test C: PASSED")

    with open(CRITERIA_PATH, encoding="utf-8") as f:
        criteria = yaml.safe_load(f)

    csv_path = ROOT / cfg_c["meta"]["data_dir"] / "adoption.csv"
    seeds = (42, 43, 44, 45, 46)
    dfs, evs = [], []
    meta_c = {}

    print("\n=== TRUE BLIND TEST C: US Agricultural Tractors (1910-1960) ===")
    for i, s in enumerate(seeds):
        t0 = time.perf_counter()
        w = run(cfg_c, seed=s)
        dt = time.perf_counter() - t0
        df = pd.DataFrame(w.metrics)
        # Share of farms (firms) using tractors matches USDA Census "% of farms reporting tractors"
        tot_f = df["firms_A_k0"] + df["firms_A_k1"]
        df["firm_share_A_k1"] = np.where(tot_f > 0, df["firms_A_k1"] / np.maximum(tot_f, 1), np.nan)
        ev = evaluate_blind_scenario(df, cfg_c, csv_path, "farms_with_tractors_share", "firm_share_A_k1", criteria)
        dfs.append(df)
        evs.append(ev)
        if i == 0:
            db = save_duckdb(RUNS_DIR / "tractors_1910_1960_seed42.duckdb", w)
            meta_c = {"config_hash": w.cfg_hash, "seed42_final_hash": w.hashes[-1], "duckdb": str(db)}
        failed = [k for k, v in ev["checks"].items() if k != "all_passed" and not v]
        print(
            f"  [tractors_1910_1960] seed={s} ({dt:.1f}s) | t50={ev['t50_sim']:.1f} (obs {ev['t50_obs']:.1f}, err {ev['t50_err']:.1f}y) "
            f"| MAE={ev['mae_sim']:.3f} (nc:{ev['mae_no_change']:.3f}, sc:{ev['mae_s_curve']:.3f}) "
            f"| endPen={ev['end_pen_sim']:.2f} minW={ev['min_wage_ratio']:.2f} prod={ev['end_prod_mult']:.2f}x res={ev['max_conservation_residual']} "
            f"| pass={ev['checks']['all_passed']} {('FAIL:' + ','.join(failed)) if failed else ''}"
        )

    print("\n=== ABLATION SUITE FOR BLIND TEST C (seed=42) ===")
    abl_c = run_ablations(BLIND_C_CFG, include_internet=False)

    out_json = {
        "freeze_tag": "v0.3-m3-posthoc-freeze",
        "criteria_version": criteria["version"],
        "blind_c": {"meta": meta_c, "per_seed": evs},
        "ablations_c": abl_c,
    }
    (RUNS_DIR / "m3_blind_c_results.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot Blind Test C
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=145)
    sy, ey = 1910.0, 1960.0
    yrs = sy + (dfs[0]["month"].to_numpy(float) - 1.0) / 12.0
    arr = np.vstack([d["firm_share_A_k1"].to_numpy(float) for d in dfs])
    med, lo, hi = np.nanmedian(arr, axis=0), np.nanmin(arr, axis=0), np.nanmax(arr, axis=0)

    ev0 = evs[0]
    oy, ov = np.array(ev0["years"]), np.array(ev0["obs"])
    sc = simple_s_curve_extrapolation(yrs, oy, ov, fit_max_pen=0.15)["pred"]
    nc = no_change_baseline(yrs, oy, ov)
    t50_med = float(np.nanmedian([e["t50_sim"] for e in evs]))
    mae_med = float(np.nanmedian([e["mae_sim"] for e in evs]))

    ax1.fill_between(yrs, 100 * lo, 100 * hi, color="#2563EB", alpha=0.16, label="模拟 5 种子区间")
    ax1.plot(yrs, 100 * med, color="#2563EB", lw=2.3, label="模拟中位数 (农场采用率)")
    ax1.scatter(oy, 100 * ov, color="#DC2626", s=50, zorder=5, label="USDA 农业普查历史数据 (1935 缺失)")
    ax1.plot(yrs, 100 * sc, color="#D97706", ls="--", lw=1.6, label="基线: 简单 S 曲线外推")
    ax1.plot(yrs, 100 * nc, color="#64748B", ls=":", lw=1.4, label="基线: 无变化预测")
    ax1.set_title(f"真盲测 C：美国农业拖拉机 (1910–1960)\n中位 t50={t50_med:.1f}(史{ev0['t50_obs']:.1f}) | MAE={mae_med:.3f} vs S曲线{ev0['mae_s_curve']:.3f}")
    ax1.set_xlabel("年份")
    ax1.set_ylabel("拥有拖拉机的农场占比 (%)")
    ax1.set_xlim(sy, ey + 1)
    ax1.set_ylim(-3, 105)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.2)

    e0_m = np.nanmedian(np.vstack([d["emp_A_k0"].to_numpy(float) for d in dfs]), axis=0)
    e1_m = np.nanmedian(np.vstack([d["emp_A_k1"].to_numpy(float) for d in dfs]), axis=0)
    ax2.plot(yrs, e0_m, color="#7C3AED", lw=2.0, label="畜力农业 A.k0 就业")
    ax2.plot(yrs, e1_m, color="#059669", lw=2.0, label="机械化农业 A.k1 就业")
    ax2.set_xlabel("年份")
    ax2.set_ylabel("人数")
    ax2.set_xlim(sy, ey + 1)
    ax2.grid(alpha=0.25)
    ax2r = ax2.twinx()
    p_arr = np.vstack([d["productivity_A"].to_numpy(float) / max(float(d["productivity_A"].iloc[:24].mean()), 1e-9) for d in dfs])
    ax2r.plot(yrs, np.nanmedian(p_arr, axis=0), color="#EA580C", lw=1.7, ls="--", label="农业劳动生产率倍数")
    ax2r.set_ylabel("劳动生产率倍数 (1910=1.0)", color="#EA580C")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.2)
    ax2.set_title(f"农业就业结构转型与生产率跃升\ncfg={meta_c['config_hash']} | 守恒残差=0")

    fig.suptitle("WorldLoom 真盲测 C：美国农业机械化 (tag=v0.3-m3-posthoc-freeze · 冻结后单次盲跑)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_png = RUNS_DIR / "m3_blind_c_tractors.png"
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
