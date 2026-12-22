"""Run M1 placeholder baseline, save DuckDB, print summary & plot uncalibrated schematic."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import run, save_duckdb

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "m1_abstract.yaml"
RUNS = ROOT / "runs"


def main(copy_chart_to: str | None = None) -> None:
    t0 = time.perf_counter()
    w = run(CFG, seed=42, months=600)
    elapsed = time.perf_counter() - t0
    db_path = save_duckdb(RUNS / "m1_placeholder_seed42.duckdb", w)

    print(f"Full M1 run (8,000 workers + 600 owners, 600 months): {elapsed:.2f}s")
    print(f"config_hash={w.cfg_hash}  seed={w.seed}  final_state_hash={w.hashes[-1][:16]}")
    print(f"DuckDB saved: {db_path}")

    max_res = {
        k: max(abs(r[k]) for r in w.metrics)
        for k in ("res_money", "res_loans", "res_goods_max", "res_capital", "res_labor")
    }
    print(f"Max conservation residuals across all 600 months: {max_res}")
    print()
    hdr = (f"{'M':>4} {'PenCap':>7} {'PenOut':>7} {'EmpAk0':>7} {'EmpAk1':>7} {'EmpBk0':>7} "
           f"{'Unemp%':>7} {'W_Ak0':>7} {'W_Ak1':>7} {'P_A':>7} {'ProdA':>6} {'Gini':>6} {'Anx':>5}")
    print(hdr)
    for m in (1, 119, 120, 180, 240, 300, 360, 480, 600):
        r = w.metrics[m - 1]
        print(f"{r['month']:4d} {r['pen_cap_A_k1']:7.3f} {r['pen_out_A_k1']:7.3f} "
              f"{r['emp_A_k0']:7d} {r['emp_A_k1']:7d} {r['emp_B_k0']:7d} "
              f"{100*r['unemp_rate']:6.2f}% {r['wage_A_k0']:7.1f} {r['wage_A_k1']:7.1f} "
              f"{r['price_A']:7.1f} {r['productivity_A']:6.2f} {r['income_gini']:6.3f} {r['mean_anxiety']:5.3f}")

    # Plot schematic (explicitly marked UNCALIBRATED / PLACEHOLDER)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    months = np.array([r["month"] for r in w.metrics])
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=140)
    fig.suptitle(
        f"WorldLoom M1 占位参数示意图（未校准 · 非历史数据）\n"
        f"config={w.cfg_hash} | seed={w.seed} | 8,000 workers + 600 owners | 600 months ({elapsed:.1f}s)",
        fontsize=12, fontweight="bold",
    )

    # 1. Penetration & productivity
    ax = axes[0, 0]
    ax.plot(months, [100 * r["pen_cap_A_k1"] for r in w.metrics], label="k1 产能渗透率 (%)", lw=2)
    ax.plot(months, [100 * r["pen_out_A_k1"] for r in w.metrics], label="k1 产量渗透率 (%)", lw=1.6, ls="--")
    ax.axvline(120, color="gray", ls=":", lw=1, label="k1 可用时点 (m=120)")
    ax.set_title("部门 A 新技术渗透率")
    ax.set_ylabel("渗透率 (%)")
    ax.set_ylim(-3, 105)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5)

    ax2 = ax.twinx()
    ax2.plot(months, [r["productivity_A"] for r in w.metrics], color="tab:green", alpha=0.75, lw=1.4, label="部门 A 劳动生产率")
    ax2.set_ylabel("劳动生产率 (单位/人·月)", color="tab:green")
    ax2.tick_params(axis="y", labelcolor="tab:green")

    # 2. Employment by occupation
    ax = axes[0, 1]
    ax.plot(months, [r["emp_A_k0"] for r in w.metrics], label="A.k0 (旧技术) 就业", lw=2)
    ax.plot(months, [r["emp_A_k1"] for r in w.metrics], label="A.k1 (新技术) 就业", lw=2)
    ax.plot(months, [r["emp_B_k0"] for r in w.metrics], label="B.k0 (其他部门) 就业", lw=1.6)
    ax.plot(months, [r["unemployed"] for r in w.metrics], label="失业人数", lw=1.4, ls="--", color="tab:red")
    ax.plot(months, [r["training"] for r in w.metrics], label="再培训人数", lw=1.2, ls=":", color="tab:purple")
    ax.axvline(120, color="gray", ls=":", lw=1)
    ax.set_title("各职业就业、失业与再培训")
    ax.set_ylabel("人数")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    # 3. Wages & prices
    ax = axes[1, 0]
    w_ak0 = [r["wage_A_k0"] if r["emp_A_k0"] > 0 else np.nan for r in w.metrics]
    w_ak1 = [r["wage_A_k1"] if r["emp_A_k1"] > 0 else np.nan for r in w.metrics]
    w_bk0 = [r["wage_B_k0"] if r["emp_B_k0"] > 0 else np.nan for r in w.metrics]
    ax.plot(months, w_ak0, label="A.k0 平均工资", lw=1.8)
    ax.plot(months, w_ak1, label="A.k1 平均工资", lw=1.8)
    ax.plot(months, w_bk0, label="B.k0 平均工资", lw=1.5)
    ax.plot(months, [r["price_A"] for r in w.metrics], label="A 部门价格", lw=1.4, ls="--", color="tab:brown")
    ax.plot(months, [r["price_B"] for r in w.metrics], label="B 部门价格", lw=1.2, ls=":", color="tab:gray")
    ax.axvline(120, color="gray", ls=":", lw=1)
    ax.set_title("各职业工资与部门价格")
    ax.set_xlabel("月份")
    ax.set_ylabel("货币单位")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    # 4. Emotion, inequality & micro saving gap
    ax = axes[1, 1]
    ax.plot(months, [r["mean_anxiety"] for r in w.metrics], label="平均焦虑 (0-1)", lw=1.8, color="tab:red")
    ax.plot(months, [r["mean_threat"] for r in w.metrics], label="平均技术威胁感", lw=1.5, color="tab:orange")
    ax.plot(months, [r["income_gini"] for r in w.metrics], label="收入基尼系数", lw=1.6, color="tab:blue")
    ax.axvline(120, color="gray", ls=":", lw=1)
    ax.set_title("个体情绪与收入分化")
    ax.set_xlabel("月份")
    ax.set_ylabel("指数 (0-1)")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = RUNS / "m1_placeholder_curves.png"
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
