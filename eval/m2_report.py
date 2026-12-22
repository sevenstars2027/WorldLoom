"""Run M2 UK Textile 1780-1860 calibration evaluation across multiple seeds, save DuckDB & plot overlay."""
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

from core import load_config, run, save_duckdb
from eval.baselines import no_change_baseline, simple_s_curve_extrapolation
from eval.metrics_eval import evaluate_uk_textile, load_uk_textile_data

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs" / "uk_textile_1780_1860.yaml"
DATA_DIR = ROOT / "data" / "uk_textile_1780_1860"
CRITERIA_PATH = ROOT / "eval" / "criteria.yaml"
RUNS_DIR = ROOT / "runs"


def main(copy_chart_to: str | None = None, seeds: tuple[int, ...] = (42, 43, 44, 45, 46)) -> None:
    cfg = load_config(CFG_PATH)
    start_year = float(cfg["meta"]["start_year"])
    adopt, wages, _ = load_uk_textile_data(DATA_DIR)

    dfs: list[pd.DataFrame] = []
    evals: list[dict] = []
    primary_world = None
    t0_all = time.perf_counter()

    for i, s in enumerate(seeds):
        t0 = time.perf_counter()
        w = run(cfg, seed=s)
        dt = time.perf_counter() - t0
        df = pd.DataFrame(w.metrics)
        ev = evaluate_uk_textile(df, cfg, DATA_DIR, CRITERIA_PATH)
        dfs.append(df)
        evals.append(ev)
        if i == 0:
            primary_world = w
            db_path = save_duckdb(RUNS_DIR / f"uk_textile_1780_1860_seed{s}.duckdb", w)
        pc, po, oj, wg, pr = ev["pen_cap"], ev["pen_out"], ev["old_job"], ev["wages"], ev["productivity"]
        print(
            f"seed={s} ({dt:.1f}s) | out50={po['t50_sim']:.1f} (err {po['t50_err']:.1f}y) maeO={po['mae_sim']:.3f} "
            f"| cap50={pc['t50_sim']:.1f} (err {pc['t50_err']:.1f}y) maeC={pc['mae_sim']:.3f} "
            f"| hl50={oj['t50_drop_sim']:.1f} maeH={oj['mae_sim']:.3f} "
            f"| wMAE={wg['mae_sim']:.3f} prod={pr['end_mult']:.1f}x | res={ev['max_conservation_residual']} | pass={ev['checks']['all_passed']}"
        )

    total_dt = time.perf_counter() - t0_all
    print(f"\nCompleted {len(seeds)} full-scale runs in {total_dt:.1f}s | config_hash={primary_world.cfg_hash} | DuckDB={db_path}")

    # Save structured summary JSON for reporting
    summary = {
        "config_hash": primary_world.cfg_hash,
        "seeds": list(seeds),
        "seed42_final_hash": primary_world.hashes[-1],
        "per_seed": evals,
    }
    summary_path = RUNS_DIR / "m2_uk_textile_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compute 5-seed median & min/max envelopes for plotting
    months = dfs[0]["month"].to_numpy(dtype=np.float64)
    years = start_year + (months - 1.0) / 12.0

    def stack(col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.vstack([d[col].to_numpy(dtype=np.float64) for d in dfs])
        return np.nanmedian(arr, axis=0), np.nanmin(arr, axis=0), np.nanmax(arr, axis=0)

    def stack_fn(fn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.vstack([fn(d) for d in dfs])
        return np.nanmedian(arr, axis=0), np.nanmin(arr, axis=0), np.nanmax(arr, axis=0)

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=145)
    fig.suptitle(
        f"WorldLoom M2 校准验证：第一次工业革命 · 英国棉纺织业 (1780–1860)\n"
        f"config={primary_world.cfg_hash} | seeds={list(seeds)} (5 种子中位数与极值带) | 8,000 工人 + 600 厂主 | 守恒残差=0",
        fontsize=12, fontweight="bold",
    )

    # Panel 1: Output share penetration vs history & baselines
    ax = axes[0, 0]
    med, lo, hi = stack("pen_out_A_k1")
    ax.fill_between(years, 100 * lo, 100 * hi, color="#2563EB", alpha=0.16, label="模拟 5 种子区间")
    ax.plot(years, 100 * med, color="#2563EB", lw=2.2, label="模拟中位数 (产量渗透率)")
    m_o = adopt["output_share_power"].notna() & (adopt["year"] <= 1861)
    oy, ov = adopt.loc[m_o, "year"].to_numpy(float), adopt.loc[m_o, "output_share_power"].to_numpy(float)
    ax.scatter(oy, 100 * ov, color="#DC2626", s=46, zorder=5, label="历史数据 (Wood/Bythell/Allen)")
    sc_o = simple_s_curve_extrapolation(years, oy, ov, fit_max_pen=0.15)
    nc_o = no_change_baseline(years, oy, ov)
    ax.plot(years, 100 * sc_o["pred"], color="#D97706", ls="--", lw=1.5, label="基线: 简单 S 曲线外推")
    ax.plot(years, 100 * nc_o, color="#64748B", ls=":", lw=1.3, label="基线: 无变化预测")
    ev0 = evals[0]
    ax.set_title(f"动力织机产量渗透率 | 模拟 MAE={ev0['pen_out']['mae_sim']:.3f} vs S曲线 {ev0['pen_out']['mae_s_curve']:.3f}")
    ax.set_ylabel("渗透率 (%)")
    ax.set_xlim(1780, 1862)
    ax.set_ylim(-3, 106)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)

    # Panel 2: Loom / workstation share penetration vs history & baselines
    ax = axes[0, 1]
    med, lo, hi = stack_fn(lambda d: np.where(d["emp_A_k0"] + d["emp_A_k1"] > 0, d["emp_A_k1"] / np.maximum(d["emp_A_k0"] + d["emp_A_k1"], 1), np.nan))
    ax.fill_between(years, 100 * lo, 100 * hi, color="#059669", alpha=0.16, label="模拟 5 种子区间")
    ax.plot(years, 100 * med, color="#059669", lw=2.2, label="模拟中位数 (机台/工人份额)")
    m_c = adopt["loom_share_power"].notna() & (adopt["year"] <= 1861)
    cy, cv = adopt.loc[m_c, "year"].to_numpy(float), adopt.loc[m_c, "loom_share_power"].to_numpy(float)
    ax.scatter(cy, 100 * cv, color="#DC2626", s=46, zorder=5, label="历史数据 (Baines/议会普查)")
    sc_c = simple_s_curve_extrapolation(years, cy, cv, fit_max_pen=0.15)
    nc_c = no_change_baseline(years, cy, cv)
    ax.plot(years, 100 * sc_c["pred"], color="#D97706", ls="--", lw=1.5, label="基线: 简单 S 曲线外推")
    ax.plot(years, 100 * nc_c, color="#64748B", ls=":", lw=1.3, label="基线: 无变化预测")
    ax.set_title(f"动力织机台数占比 | 模拟 MAE={ev0['pen_cap']['mae_sim']:.3f} vs S曲线 {ev0['pen_cap']['mae_s_curve']:.3f}")
    ax.set_ylabel("占比 (%)")
    ax.set_xlim(1780, 1862)
    ax.set_ylim(-3, 106)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)

    # Panel 3: Handloom weaver natural decline (1820=100%)
    ax = axes[1, 0]
    def norm_ak0(d):
        e = d["emp_A_k0"].to_numpy(float)
        bm = (years >= 1800) & (years <= 1820)
        return e / max(float(e[bm].mean()), 1.0)
    med, lo, hi = stack_fn(norm_ak0)
    ax.fill_between(years, 100 * lo, 100 * hi, color="#7C3AED", alpha=0.16, label="模拟 5 种子区间")
    ax.plot(years, 100 * med, color="#7C3AED", lw=2.2, label="模拟中位数 (旧职业 A.k0 指数)")
    m_h = adopt["handloom_weavers_gb"].notna() & (adopt["year"] >= 1820) & (adopt["year"] <= 1861)
    hy = adopt.loc[m_h, "year"].to_numpy(float)
    hv = adopt.loc[m_h, "handloom_weavers_gb"].to_numpy(float)
    hv = hv / hv[0]
    ax.scatter(hy, 100 * hv, color="#DC2626", s=46, zorder=5, label="历史手工织工数 (1820=100%, Wood/Allen)")
    ax.axhline(100.0, color="#64748B", ls=":", lw=1.2, label="基线: 无变化预测")
    ax.set_title(f"手工织工自然衰落 (无规则特判) | MAE={ev0['old_job']['mae_sim']:.3f} vs 无变化 {ev0['old_job']['mae_no_change']:.3f}")
    ax.set_xlabel("年份")
    ax.set_ylabel("就业指数 (峰值=100%)")
    ax.set_xlim(1780, 1862)
    ax.set_ylim(-5, 125)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)

    # Panel 4: Relative wage collapse & productivity / Gini
    ax = axes[1, 1]
    def rel_wage(d):
        w0 = d["wage_A_k0"].to_numpy(float)
        w1 = d["wage_A_k1"].to_numpy(float)
        wb = d["wage_B_k0"].to_numpy(float)
        e0 = d["emp_A_k0"].to_numpy(float)
        e1 = d["emp_A_k1"].to_numpy(float)
        ref = np.where(e1 >= 5, w1, wb)
        return np.where((e0 >= 5) & (ref > 0), w0 / ref, np.nan)
    med_w, lo_w, hi_w = stack_fn(rel_wage)
    ax.fill_between(years, lo_w, hi_w, color="#0891B2", alpha=0.16)
    ax.plot(years, med_w, color="#0891B2", lw=2.0, label="模拟相对工资 (旧职业/参照职业)")
    m_w = wages["wage_ratio_hl_to_fac"].notna()
    wy, wv = wages.loc[m_w, "year"].to_numpy(float), wages.loc[m_w, "wage_ratio_hl_to_fac"].to_numpy(float)
    ax.scatter(wy, wv, color="#DC2626", s=42, zorder=5, label="历史工资比 (手工/工厂, Wood 1910)")
    ax.set_ylabel("相对工资比", color="#0891B2")
    ax.set_xlabel("年份")
    ax.set_xlim(1780, 1862)
    ax.set_ylim(0, 1.35)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    def prod_mult(d):
        p = d["productivity_A"].to_numpy(float)
        base_p = float(p[(years >= 1790) & (years <= 1810)].mean())
        return p / max(base_p, 1e-9)
    med_p, _, _ = stack_fn(prod_mult)
    ax2.plot(years, med_p, color="#EA580C", lw=1.7, ls="--", label="模拟部门 A 生产率倍数")
    m_p = wages["weaving_prod_ratio"].notna()
    ax2.scatter(wages.loc[m_p, "year"], wages.loc[m_p, "weaving_prod_ratio"], color="#EA580C", marker="^", s=50, zorder=5, label="历史生产率倍数 (Baines/Allen)")
    ax2.set_ylabel("劳动生产率倍数 (1780=1.0)", color="#EA580C")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6)
    ax.set_title(f"工资分化与劳动生产率跃升 | 期末生产率 {ev0['productivity']['end_mult']:.1f}×")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = RUNS_DIR / "m2_uk_textile_validation.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Chart saved: {out_png}")
    if copy_chart_to:
        dst = Path(copy_chart_to)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, dst)
        print(f"Chart copied: {dst}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
