"""WorldLoom M1 Observatory (Streamlit + ECharts)."""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import World, config_hash, deep_merge, load_config, run, save_duckdb, step
from core.perception import regional_tech_share
from ui.echarts import render_chart

CONFIGS_DIR = ROOT / "configs"
RUNS_DIR = ROOT / "runs"
CORE_DIR = ROOT / "core"

PALETTE = ["#2563EB", "#EA580C", "#059669", "#DC2626", "#7C3AED", "#0891B2", "#CA8A04", "#475569"]

st.set_page_config(
    page_title="WorldLoom · M1 验收观测台",
    page_icon="🧵",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
  .banner-uncal {
    background: #FFFBEB; border: 1px solid #F59E0B; border-left: 5px solid #D97706;
    border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; color: #78350F; font-size: 0.92rem;
  }
  .kpi-ok { color: #059669; font-weight: 700; }
  .kpi-bad { color: #DC2626; font-weight: 700; }
  [data-testid="stMetricValue"] { font-size: 1.55rem !important; }
</style>
""", unsafe_allow_html=True)


def _load_duckdb_run(path: Path) -> dict | None:
    if not path.exists():
        return None
    con = duckdb.connect(str(path), read_only=True)
    try:
        df = con.execute("SELECT * FROM metrics ORDER BY month").fetchdf()
        meta = con.execute("SELECT config_hash, seed, months, config_json FROM run_meta").fetchone()
    finally:
        con.close()
    cfg = json.loads(meta[3])
    return {
        "name": "基线",
        "df": df,
        "cfg": cfg,
        "cfg_hash": meta[0],
        "seed": int(meta[1]),
        "months": int(meta[2]),
        "final_hash": str(df["state_hash"].iloc[-1]) if len(df) else "",
        "elapsed": None,
        "source": str(path),
    }


def _execute_run(cfg: dict, seed: int, months: int, name: str) -> dict:
    t0 = time.perf_counter()
    w = run(cfg, seed=seed, months=months)
    elapsed = time.perf_counter() - t0
    df = pd.DataFrame(w.metrics)
    return {
        "name": name,
        "df": df,
        "cfg": cfg,
        "cfg_hash": w.cfg_hash,
        "seed": w.seed,
        "months": months,
        "final_hash": w.hashes[-1] if w.hashes else "",
        "elapsed": elapsed,
        "source": "live",
    }


@st.cache_data(show_spinner="正在重演至指定月份以生成个体快照...")
def _snapshot_at_month(cfg_json: str, seed: int, target_month: int) -> dict:
    cfg = json.loads(cfg_json)
    w = World(cfg, seed)
    for _ in range(target_month):
        step(w)
    W, F, T = w.workers, w.firms, w.tech
    share = regional_tech_share(w)
    k1_idx = T.index.get("A.k1", 1 if T.n > 1 else 0)
    reg_rows = []
    for r in range(w.n_regions):
        mr = W.region == r
        emp_r = (W.status == 1) & mr
        unemp_r = (W.status == 0) & mr
        tr_r = (W.status == 2) & mr
        fr = F.alive & (F.region == r)
        reg_rows.append({
            "地区": f"地区 {r}",
            "工人数": int(mr.sum()),
            "在职": int(emp_r.sum()),
            "失业率(%)": round(100.0 * unemp_r.sum() / max(1, emp_r.sum() + unemp_r.sum()), 2),
            "再培训": int(tr_r.sum()),
            "存活厂商": int(fr.sum()),
            "A.k1 渗透率(%)": round(100.0 * float(share[r, k1_idx]), 2),
            "平均焦虑": round(float(W.anxiety[mr].mean()), 3),
            "平均技术威胁": round(float(W.threat[mr].mean()), 3),
            "集体抵制强度": round(float(w.resistance[r]), 3),
        })

    # Anxiety histogram (10 bins 0..1)
    hist, edges = np.histogram(W.anxiety, bins=np.linspace(0.0, 1.0, 11))
    labels = [f"{edges[i]:.1f}-{edges[i+1]:.1f}" for i in range(len(hist))]

    # Sample 24 deterministic workers covering different statuses/occupations
    status_map = {0: "失业", 1: "在职", 2: "再培训"}
    sample_idx = np.linspace(0, W.n - 1, min(30, W.n), dtype=int)
    w_rows = []
    for i in sample_idx:
        fr_u = float((W.status[W.friends[i]] == 0).mean())
        aware_keys = [T.key[k] for k in range(T.n) if W.aware[i, k]]
        w_rows.append({
            "工人ID": int(i),
            "地区": int(W.region[i]),
            "职业": T.key[int(W.occ[i])],
            "状态": status_map[int(W.status[i])],
            "现金": round(float(W.cash[i] / w.cents), 1),
            "当月工资": round(float(W.wage[i] / w.cents), 1),
            "参照工资": round(float(W.w_ref[i] / w.cents), 1),
            "保留工资": round(float(W.res_wage[i] / w.cents), 1),
            "朋友失业率(%)": round(100.0 * fr_u, 1),
            "感知威胁": round(float(W.threat[i]), 3),
            "主观失业风险": round(float(W.risk_job[i]), 3),
            "焦虑": round(float(W.anxiety[i]), 3),
            "乐观度": round(float(W.optimism[i]), 2),
            "知晓技术": ", ".join(aware_keys),
            "转行次数": int(W.switches[i]),
        })
    return {
        "month": target_month,
        "state_hash": w.hashes[-1] if w.hashes else "",
        "regions": pd.DataFrame(reg_rows),
        "anx_hist_labels": labels,
        "anx_hist_counts": [int(x) for x in hist],
        "workers_sample": pd.DataFrame(w_rows),
        "bank_summary": {
            "total_cash": float((W.cash.sum() + w.owners.cash.sum() + F.cash.sum() + w.gov.cash) / w.cents),
            "bank_equity": float(w.bank.equity / w.cents),
            "bank_loans": float(w.bank.loans / w.cents),
            "base_money": float(w.bank.base_money / w.cents),
            "gov_cash": float(w.gov.cash / w.cents),
        },
    }


def _scan_core_no_special_cases() -> tuple[bool, pd.DataFrame, list[str]]:
    forbidden_words = (
        "britain", "england", "uk", "united_kingdom", "usa", "america", "china", "germany", "france",
        "textile", "cotton", "wool", "loom", "handloom", "weaver", "spinning", "jenny", "luddite",
        "steam", "electric", "electrification", "electricity", "semiconductor", "computer", "software",
        "gpt", "llm", "openai", "anthropic", "gemini",
    )
    forbidden_imports = {"openai", "anthropic", "google", "requests", "httpx", "urllib", "aiohttp"}
    pat = re.compile(r"\b(" + "|".join(forbidden_words) + r")\b", re.IGNORECASE)
    rows, issues = [], []
    for p in sorted(CORE_DIR.glob("*.py")):
        src = p.read_text(encoding="utf-8")
        file_issues = []
        m = pat.search(src)
        if m:
            file_issues.append(f"敏感词: {m.group(0)}")
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    if top in forbidden_imports:
                        file_issues.append(f"禁止导入: {top}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden_imports:
                    file_issues.append(f"禁止导入: {top}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
                if 1700 <= node.value <= 2099:
                    file_issues.append(f"年份字面量: {node.value} (L{node.lineno})")
        issues.extend(f"{p.name}: {x}" for x in file_issues)
        rows.append({
            "文件": f"core/{p.name}",
            "行数": len(src.splitlines()),
            "扫描状态": "通过" if not file_issues else "; ".join(file_issues),
        })
    return (len(issues) == 0), pd.DataFrame(rows), issues


def _init_session() -> None:
    if "branches" not in st.session_state:
        default_db = RUNS_DIR / "m1_placeholder_seed42.duckdb"
        loaded = _load_duckdb_run(default_db)
        if loaded is None:
            cfg = load_config(CONFIGS_DIR / "m1_abstract.yaml")
            loaded = _execute_run(cfg, seed=42, months=int(cfg["run"]["months"]), name="基线 (m1_abstract)")
        st.session_state["branches"] = [loaded]
    if "pytest_result" not in st.session_state:
        st.session_state["pytest_result"] = None
    if "det_check" not in st.session_state:
        st.session_state["det_check"] = None


_init_session()

# ================================================================ SIDEBAR
st.sidebar.title("🎛 控制栏")
cfg_files = sorted(CONFIGS_DIR.glob("*.yaml"))
cfg_choice = st.sidebar.selectbox("场景配置", cfg_files, format_func=lambda p: p.name)
base_cfg = load_config(cfg_choice)

scale_mode = st.sidebar.radio(
    "规模预设",
    ["全规模 (8,000 工人 + 600 厂主，约 11s)", "快速交互 (2,000 工人 + 160 厂主，约 2.5s)"],
    index=0,
)
seed = int(st.sidebar.number_input("随机种子 (seed)", min_value=0, max_value=999999, value=42, step=1))
months = int(st.sidebar.slider("模拟月数", min_value=120, max_value=720, value=600, step=60))

k1_base = next(t for t in base_cfg["technologies"] if t["sector"] == "A" and t["key"] == "k1")

with st.sidebar.expander("⚙ 新技术参数 (A.k1)", expanded=False):
    theta = st.slider("可替代任务比例 θ", 0.0, 0.90, float(k1_base["theta"]), 0.05)
    q_mult = st.slider("剩余人工效率倍数 q", 1.0, 3.0, float(k1_base["q"]), 0.1)
    kappa = st.slider("单位产能固定资本 κ", 0.5, 12.0, float(k1_base["kappa"]), 0.5)
    g_perf = st.slider("性能改进月率 g_perf", 0.0, 0.01, float(k1_base["g_perf"]), 0.0005, format="%.4f")
    g_cost = st.slider("成本下降月率 g_cost", 0.0, 0.01, float(k1_base["g_cost"]), 0.0005, format="%.4f")
    avail_m = st.slider("技术出现月份", 0, 300, int(k1_base["available_from"]), 12)

with st.sidebar.expander("🧠 机制与消融开关", expanded=True):
    beh_on = st.checkbox("启用个体感知与情绪 (能动性)", value=bool(base_cfg["behavior"]["enabled"]))
    chi_c = st.slider("焦虑预防性储蓄强度 χ_c", 0.0, 0.8, float(base_cfg["behavior"]["chi_consume"]), 0.05, disabled=not beh_on)
    ltv_uncon = st.checkbox("关闭信贷约束 (消融)", value=bool(base_cfg["bank"]["ltv_unconstrained"]))
    ltv = st.slider("银行抵押率 LTV", 0.1, 1.0, float(base_cfg["bank"]["ltv"]), 0.05, disabled=ltv_uncon)
    peer_w = st.slider("同行模仿权重 φ", 0.0, 1.0, float(base_cfg["firm"]["peer_weight"]), 0.05)
    rt_free = st.checkbox("无摩擦再培训 (消融)", value=bool(base_cfg["households"]["retrain"]["frictionless"]))
    res_on = st.checkbox("启用地区集体抵制", value=bool(base_cfg["resistance"]["enabled"]))

with st.sidebar.expander("🏛 政策杠杆 (默认全关)", expanded=False):
    tax_wage = st.slider("工资税率", 0.0, 0.4, float(base_cfg["policy"]["base"]["tax_wage"]), 0.02)
    tax_profit = st.slider("分红税率", 0.0, 0.5, float(base_cfg["policy"]["base"]["tax_profit"]), 0.05)
    ben_rep = st.slider("失业救济替代率", 0.0, 0.8, float(base_cfg["policy"]["base"]["benefit_replacement"]), 0.05)
    rt_stip = st.slider("再培训生活津贴比例", 0.0, 0.8, float(base_cfg["policy"]["base"]["retrain_stipend"]), 0.05)
    ubi_r = st.slider("全民基本收入 UBI 比例", 0.0, 0.4, float(base_cfg["policy"]["base"]["ubi"]), 0.02)
    inv_tax = st.slider("A.k1 机器税 / 投资税", 0.0, 0.5, 0.0, 0.05)

# Build live override config
live_cfg = deep_merge(base_cfg, {})
if scale_mode.startswith("快速"):
    live_cfg["scale"] = {"workers": 2000, "owners": 160, "regions": 4}
    live_cfg["initial"]["firms"] = {"A.k0": 80, "B.k0": 40}
for t in live_cfg["technologies"]:
    if t["sector"] == "A" and t["key"] == "k1":
        t["theta"] = float(theta)
        t["q"] = float(q_mult)
        t["kappa"] = float(kappa)
        t["g_perf"] = float(g_perf)
        t["g_cost"] = float(g_cost)
        t["available_from"] = int(avail_m)
live_cfg["behavior"]["enabled"] = bool(beh_on)
live_cfg["behavior"]["chi_consume"] = float(chi_c)
live_cfg["bank"]["ltv_unconstrained"] = bool(ltv_uncon)
live_cfg["bank"]["ltv"] = float(ltv)
live_cfg["firm"]["peer_weight"] = float(peer_w)
live_cfg["households"]["retrain"]["frictionless"] = bool(rt_free)
live_cfg["resistance"]["enabled"] = bool(res_on)
live_cfg["policy"]["base"]["tax_wage"] = float(tax_wage)
live_cfg["policy"]["base"]["tax_profit"] = float(tax_profit)
live_cfg["policy"]["base"]["benefit_replacement"] = float(ben_rep)
live_cfg["policy"]["base"]["retrain_stipend"] = float(rt_stip)
live_cfg["policy"]["base"]["ubi"] = float(ubi_r)
live_cfg["policy"]["base"]["investment_tax"] = {"A.k1": float(inv_tax)} if inv_tax > 0 else {}
if any(x > 0 for x in (ben_rep, rt_stip, ubi_r)) and tax_wage == 0 and tax_profit == 0:
    live_cfg["initial"]["gov_cash_months"] = 2.0

branch_label = st.sidebar.text_input("分支名称", value=f"分支-{len(st.session_state['branches'])}")
c_b1, c_b2 = st.sidebar.columns(2)
with c_b1:
    run_replace = st.button("▶ 运行基线", type="primary", use_container_width=True)
with c_b2:
    run_add = st.button("🌿 新增分支", use_container_width=True)

if st.sidebar.button("🗑 清空对比分支 (仅留基线)", use_container_width=True):
    st.session_state["branches"] = st.session_state["branches"][:1]
    st.rerun()

if run_replace:
    with st.spinner("正在运行纯规则模拟并逐月校验守恒..."):
        res = _execute_run(live_cfg, seed, months, name=f"基线 (seed={seed})")
    st.session_state["branches"][0] = res
    st.session_state["det_check"] = None
    st.rerun()

if run_add:
    with st.spinner(f"正在运行对比分支「{branch_label}」..."):
        res = _execute_run(live_cfg, seed, months, name=branch_label or f"分支-{len(st.session_state['branches'])}")
    st.session_state["branches"].append(res)
    st.rerun()

# ================================================================ MAIN VIEW
branches = st.session_state["branches"]
primary = branches[0]
df0 = primary["df"]

st.title("🧵 WorldLoom · M1 验收观测台")
st.markdown(
    '<div class="banner-uncal">⚠️ <b>未校准占位参数提示</b>：当前展示的曲线与数值基于 '
    '<code>configs/m1_abstract.yaml</code> 的占位默认值，<b>不代表任何历史数据</b>，仅用于 M1 机制、守恒、确定性与能动性验收。</div>',
    unsafe_allow_html=True,
)

# Top KPI row
max_res = max(
    int(df0[col].abs().max())
    for col in ("res_money", "res_loans", "res_goods_max", "res_capital", "res_labor")
)
m50_rows = df0[df0["pen_cap_A_k1"] >= 0.5]
m50 = int(m50_rows["month"].iloc[0]) if len(m50_rows) else None
emp_init = int(df0["emp_A_k0"].iloc[0])
emp_end = int(df0["emp_A_k0"].iloc[-1])
peak_u = float(df0["unemp_rate"].max() * 100)
peak_anx = float(df0["mean_anxiety"].max())

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("账本守恒 (5 项残差)", "0 · 通过" if max_res == 0 else f"异常 ({max_res})", delta="int64 精确校验", delta_color="off")
k2.metric("A.k1 期末渗透率", f"{100 * df0['pen_cap_A_k1'].iloc[-1]:.1f}%",
          delta=f"50% 拐点: 第 {m50} 月" if m50 else "未达 50%", delta_color="off")
k3.metric("旧职业 A.k0 就业", f"{emp_end:,}", delta=f"较期初 {emp_end - emp_init:+,}", delta_color="off")
k4.metric("过渡期失业 / 焦虑峰值", f"{peak_u:.1f}%", delta=f"焦虑峰值 {peak_anx:.2f}", delta_color="off")
k5.metric("配置哈希 / 种子", primary["cfg_hash"][:8],
          delta=f"seed={primary['seed']} · #{primary['final_hash'][:6]}", delta_color="off")

tabs = st.tabs([
    "📈 分支对比与核心曲线",
    "🧍 个体与地区观察 (时间轴)",
    "⚖️ 守恒账本与确定性校验",
    "🧪 自动化测试与无特判扫描",
    "💾 DuckDB 与配置详情",
])

# ---------------------------------------------------------------- TAB 1
with tabs[0]:
    meta_str = " | ".join(
        f"{b['name']}: cfg={b['cfg_hash']}, seed={b['seed']}" for b in branches
    )
    active_idx = 0
    if len(branches) > 1:
        active_idx = st.selectbox(
            "下方职业/工资单分支明细当前显示：",
            range(len(branches)),
            format_func=lambda i: f"{branches[i]['name']} (cfg={branches[i]['cfg_hash']}, seed={branches[i]['seed']})",
        )
    cur = branches[active_idx]
    dfc = cur["df"]

    col_l, col_r = st.columns(2)

    # Chart 1: Penetration & Productivity (multi-branch overlay)
    with col_l:
        series1 = []
        exp1 = pd.DataFrame({"month": df0["month"]})
        for bi, b in enumerate(branches):
            dfb = b["df"]
            c = PALETTE[bi % len(PALETTE)]
            series1.append({
                "name": f"{b['name']}·产能(%)" if len(branches) > 1 else "k1 产能渗透(%)",
                "type": "line",
                "showSymbol": False,
                "lineStyle": {"width": 2.4, "color": c},
                "itemStyle": {"color": c},
                "data": [round(100.0 * v, 2) for v in dfb["pen_cap_A_k1"]],
            })
            exp1[f"pen_cap_{bi}_{b['name']}"] = dfb["pen_cap_A_k1"].values
            if len(branches) == 1:
                series1.append({
                    "name": "k1 产量渗透(%)",
                    "type": "line",
                    "showSymbol": False,
                    "lineStyle": {"width": 1.8, "type": "dashed", "color": "#EA580C"},
                    "itemStyle": {"color": "#EA580C"},
                    "data": [round(100.0 * v, 2) for v in dfb["pen_out_A_k1"]],
                })
                series1.append({
                    "name": "A 劳动生产率",
                    "type": "line",
                    "yAxisIndex": 1,
                    "showSymbol": False,
                    "lineStyle": {"width": 1.5, "color": "#059669"},
                    "itemStyle": {"color": "#059669"},
                    "data": [round(float(v), 3) for v in dfb["productivity_A"]],
                })
                exp1["pen_out_A_k1"] = dfb["pen_out_A_k1"].values
                exp1["productivity_A"] = dfb["productivity_A"].values
        opt1 = {
            "title": {"text": "部门 A 新技术渗透率", "left": 10, "top": 8, "textStyle": {"fontSize": 14}},
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 34, "left": 10, "type": "scroll", "itemWidth": 14, "textStyle": {"fontSize": 11}},
            "grid": {"left": 48, "right": 48 if len(branches) == 1 else 20, "top": 88, "bottom": 44},
            "xAxis": {"type": "category", "data": [int(m) for m in df0["month"]], "name": "月份", "nameLocation": "middle", "nameGap": 25},
            "yAxis": [
                {"type": "value", "name": "渗透(%)", "nameGap": 12, "min": 0, "max": 100},
                {"type": "value", "name": "生产率", "nameGap": 12, "show": len(branches) == 1},
            ],
            "dataZoom": [{"type": "inside"}],
            "series": series1,
        }
        render_chart(opt1, exp1, f"{meta_str}", "m1_penetration.csv", key="c1")

    # Chart 2: Employment by occupation
    with col_r:
        series2 = [
            {"name": "A.k0", "type": "line", "showSymbol": False, "lineStyle": {"width": 2.2},
             "itemStyle": {"color": "#2563EB"}, "data": [int(v) for v in dfc["emp_A_k0"]]},
            {"name": "A.k1", "type": "line", "showSymbol": False, "lineStyle": {"width": 2.2},
             "itemStyle": {"color": "#EA580C"}, "data": [int(v) for v in dfc["emp_A_k1"]]},
            {"name": "B.k0", "type": "line", "showSymbol": False, "lineStyle": {"width": 1.8},
             "itemStyle": {"color": "#059669"}, "data": [int(v) for v in dfc["emp_B_k0"]]},
            {"name": "失业", "type": "line", "showSymbol": False, "lineStyle": {"width": 1.8, "type": "dashed"},
             "itemStyle": {"color": "#DC2626"}, "data": [int(v) for v in dfc["unemployed"]]},
            {"name": "再培训", "type": "line", "showSymbol": False, "lineStyle": {"width": 1.6, "type": "dotted"},
             "itemStyle": {"color": "#7C3AED"}, "data": [int(v) for v in dfc["training"]]},
        ]
        exp2 = dfc[["month", "emp_A_k0", "emp_A_k1", "emp_B_k0", "unemployed", "training", "unemp_rate"]]
        opt2 = {
            "title": {"text": "各职业就业、失业与再培训", "left": 10, "top": 8, "textStyle": {"fontSize": 14}},
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 34, "left": 10, "type": "scroll", "itemWidth": 14, "textStyle": {"fontSize": 11}},
            "grid": {"left": 54, "right": 20, "top": 88, "bottom": 44},
            "xAxis": {"type": "category", "data": [int(m) for m in dfc["month"]], "name": "月份", "nameLocation": "middle", "nameGap": 25},
            "yAxis": {"type": "value", "name": "人数", "nameGap": 12},
            "dataZoom": [{"type": "inside"}],
            "series": series2,
        }
        render_chart(opt2, exp2, f"{cur['name']} · cfg={cur['cfg_hash']}, seed={cur['seed']}", "m1_employment.csv", key="c2")

    col_l2, col_r2 = st.columns(2)

    # Chart 3: Wages & Prices
    with col_l2:
        w_ak0 = [round(float(w_), 1) if e_ > 0 else None for w_, e_ in zip(dfc["wage_A_k0"], dfc["emp_A_k0"])]
        w_ak1 = [round(float(w_), 1) if e_ > 0 else None for w_, e_ in zip(dfc["wage_A_k1"], dfc["emp_A_k1"])]
        w_bk0 = [round(float(w_), 1) if e_ > 0 else None for w_, e_ in zip(dfc["wage_B_k0"], dfc["emp_B_k0"])]
        opt3 = {
            "title": {"text": "各职业工资与部门价格", "left": 10, "top": 8, "textStyle": {"fontSize": 14}},
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 34, "left": 10, "type": "scroll", "itemWidth": 14, "textStyle": {"fontSize": 11}},
            "grid": {"left": 48, "right": 20, "top": 88, "bottom": 44},
            "xAxis": {"type": "category", "data": [int(m) for m in dfc["month"]], "name": "月份", "nameLocation": "middle", "nameGap": 25},
            "yAxis": {"type": "value", "name": "货币", "nameGap": 12},
            "dataZoom": [{"type": "inside"}],
            "series": [
                {"name": "A.k0 工资", "type": "line", "showSymbol": False, "itemStyle": {"color": "#2563EB"}, "data": w_ak0},
                {"name": "A.k1 工资", "type": "line", "showSymbol": False, "itemStyle": {"color": "#EA580C"}, "data": w_ak1},
                {"name": "B.k0 工资", "type": "line", "showSymbol": False, "itemStyle": {"color": "#059669"}, "data": w_bk0},
                {"name": "A 价格", "type": "line", "showSymbol": False, "lineStyle": {"type": "dashed"},
                 "itemStyle": {"color": "#92400E"}, "data": [round(float(v), 1) for v in dfc["price_A"]]},
                {"name": "B 价格", "type": "line", "showSymbol": False, "lineStyle": {"type": "dotted"},
                 "itemStyle": {"color": "#64748B"}, "data": [round(float(v), 1) for v in dfc["price_B"]]},
            ],
        }
        exp3 = dfc[["month", "wage_A_k0", "wage_A_k1", "wage_B_k0", "price_A", "price_B"]]
        render_chart(opt3, exp3, f"{cur['name']} · cfg={cur['cfg_hash']}, seed={cur['seed']}", "m1_wages_prices.csv", key="c3")

    # Chart 4: Emotion, Gini & Branch Unemployment / Anxiety Comparison
    with col_r2:
        if len(branches) > 1:
            series4 = []
            exp4 = pd.DataFrame({"month": df0["month"]})
            for bi, b in enumerate(branches):
                dfb = b["df"]
                c = PALETTE[bi % len(PALETTE)]
                series4.append({
                    "name": f"{b['name']}·失业(%)",
                    "type": "line", "showSymbol": False, "lineStyle": {"width": 2.2, "color": c}, "itemStyle": {"color": c},
                    "data": [round(100.0 * float(v), 2) for v in dfb["unemp_rate"]],
                })
                series4.append({
                    "name": f"{b['name']}·基尼×100",
                    "type": "line", "showSymbol": False, "lineStyle": {"width": 1.6, "type": "dashed", "color": c}, "itemStyle": {"color": c},
                    "data": [round(100.0 * float(v), 2) for v in dfb["income_gini"]],
                })
                exp4[f"unemp_{bi}_{b['name']}"] = dfb["unemp_rate"].values
                exp4[f"gini_{bi}_{b['name']}"] = dfb["income_gini"].values
            opt4 = {
                "title": {"text": "多分支：失业率与基尼对比", "left": 10, "top": 8, "textStyle": {"fontSize": 14}},
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 34, "left": 10, "type": "scroll", "itemWidth": 14, "textStyle": {"fontSize": 11}},
                "grid": {"left": 48, "right": 20, "top": 88, "bottom": 44},
                "xAxis": {"type": "category", "data": [int(m) for m in df0["month"]], "name": "月份", "nameLocation": "middle", "nameGap": 25},
                "yAxis": {"type": "value", "name": "% / ×100", "nameGap": 12},
                "dataZoom": [{"type": "inside"}],
                "series": series4,
            }
            render_chart(opt4, exp4, f"{meta_str}", "m1_branch_impact.csv", key="c4")
        else:
            hi_s = [round(100.0 * float(v), 2) if pd.notna(v) else None for v in dfc["saving_rate_hi_anx"]]
            lo_s = [round(100.0 * float(v), 2) if pd.notna(v) else None for v in dfc["saving_rate_lo_anx"]]
            opt4 = {
                "title": {"text": "情绪、收入分化与在职储蓄率", "left": 10, "top": 8, "textStyle": {"fontSize": 14}},
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 34, "left": 10, "type": "scroll", "itemWidth": 14, "textStyle": {"fontSize": 11}},
                "grid": {"left": 46, "right": 52, "top": 88, "bottom": 44},
                "xAxis": {"type": "category", "data": [int(m) for m in dfc["month"]], "name": "月份", "nameLocation": "middle", "nameGap": 25},
                "yAxis": [
                    {"type": "value", "name": "指数", "nameGap": 12, "min": 0, "max": 1},
                    {"type": "value", "name": "储蓄(%)", "nameGap": 12},
                ],
                "dataZoom": [{"type": "inside"}],
                "series": [
                    {"name": "平均焦虑", "type": "line", "showSymbol": False, "itemStyle": {"color": "#DC2626"},
                     "data": [round(float(v), 3) for v in dfc["mean_anxiety"]]},
                    {"name": "技术威胁", "type": "line", "showSymbol": False, "itemStyle": {"color": "#EA580C"},
                     "data": [round(float(v), 3) for v in dfc["mean_threat"]]},
                    {"name": "收入基尼", "type": "line", "showSymbol": False, "itemStyle": {"color": "#2563EB"},
                     "data": [round(float(v), 3) for v in dfc["income_gini"]]},
                    {"name": "高焦虑储蓄%", "type": "line", "yAxisIndex": 1, "showSymbol": False,
                     "lineStyle": {"type": "dashed", "width": 1.4}, "itemStyle": {"color": "#7C3AED"}, "data": hi_s},
                    {"name": "低焦虑储蓄%", "type": "line", "yAxisIndex": 1, "showSymbol": False,
                     "lineStyle": {"type": "dotted", "width": 1.4}, "itemStyle": {"color": "#059669"}, "data": lo_s},
                ],
            }
            exp4 = dfc[["month", "mean_anxiety", "mean_threat", "income_gini", "saving_rate_hi_anx", "saving_rate_lo_anx"]]
            render_chart(opt4, exp4, f"{cur['name']} · cfg={cur['cfg_hash']}, seed={cur['seed']}", "m1_emotion_gini.csv", key="c4")

# ---------------------------------------------------------------- TAB 2: Individual & Region Snapshot
with tabs[1]:
    st.subheader("时间轴快照：查看个体感知、情绪与地区分化")
    default_m = int(m50) if m50 else min(420, int(df0["month"].max()))
    snap_m = st.slider(
        "选择观察月份（建议选在转型过渡期附近，观察焦虑与威胁感）",
        min_value=1,
        max_value=int(df0["month"].max()),
        value=default_m,
        step=1,
    )
    if st.button("🔍 加载该月个体与地区快照", type="primary"):
        st.session_state["snap_data"] = _snapshot_at_month(
            json.dumps(primary["cfg"], sort_keys=True), primary["seed"], snap_m
        )

    snap = st.session_state.get("snap_data")
    if snap is None:
        st.info(f"点击上方按钮加载第 {snap_m} 月的个体与地区快照（按同种子确定性重演）。")
    else:
        st.caption(f"快照月份：第 {snap['month']} 月 | state_hash={snap['state_hash'][:16]} | cfg={primary['cfg_hash']} | seed={primary['seed']}")
        c_reg, c_hist = st.columns([3, 2])
        with c_reg:
            st.markdown("**各地区状态总览**")
            st.dataframe(snap["regions"], use_container_width=True, hide_index=True)
        with c_hist:
            opt_h = {
                "title": {"text": f"第 {snap['month']} 月焦虑分布", "left": 8, "top": 6, "textStyle": {"fontSize": 13}},
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 50, "right": 16, "top": 62, "bottom": 42},
                "xAxis": {"type": "category", "data": snap["anx_hist_labels"], "axisLabel": {"rotate": 30, "fontSize": 10}},
                "yAxis": {"type": "value", "name": "人数", "nameGap": 12},
                "series": [{"name": "人数", "type": "bar", "itemStyle": {"color": "#EA580C"}, "data": snap["anx_hist_counts"]}],
            }
            df_h = pd.DataFrame({"anxiety_bin": snap["anx_hist_labels"], "count": snap["anx_hist_counts"]})
            render_chart(opt_h, df_h, f"月份={snap['month']} | cfg={primary['cfg_hash']}, seed={primary['seed']}", "m1_anxiety_hist.csv", height=270, key="hist_anx")

        st.markdown("**个体微观档案抽样（30 位工人：只读局部信号，无全局上帝视角）**")
        st.dataframe(snap["workers_sample"], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- TAB 3: Ledger & Determinism
with tabs[2]:
    st.subheader("账本精确整数守恒检验")
    res_cols = ["res_money", "res_loans", "res_goods_max", "res_capital", "res_labor"]
    res_summary = pd.DataFrame([{
        "守恒账户": label,
        "全程最大绝对残差": int(df0[col].abs().max()),
        "校验月数": len(df0),
        "状态": "✅ 严格为 0" if int(df0[col].abs().max()) == 0 else "❌ 异常",
    } for col, label in [
        ("res_money", "货币（总现金 + 银行权益 - 贷款 = 基础货币）"),
        ("res_loans", "贷款（银行贷款总额 = 厂商债务之和）"),
        ("res_goods_max", "商品（各部门库存增量 = 产出 - 消费 - 投资 - 投入 - 核销）"),
        ("res_capital", "资本（存量增量 = 投资 - 折旧 - 核销）"),
        ("res_labor", "劳动与非负（状态闭合 + 雇佣一致 + 无负余额）"),
    ]])
    st.dataframe(res_summary, use_container_width=True, hide_index=True)

    opt_bank = {
        "title": {"text": "内生货币与银行资产负债表轨迹", "left": 10, "top": 8, "textStyle": {"fontSize": 14}},
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 34},
        "grid": {"left": 64, "right": 56, "top": 70, "bottom": 40},
        "xAxis": {"type": "category", "data": [int(m) for m in df0["month"]], "name": "月"},
        "yAxis": [
            {"type": "value", "name": "货币单位"},
            {"type": "value", "name": "有效 LTV", "min": 0, "max": 1.05},
        ],
        "dataZoom": [{"type": "inside"}],
        "series": [
            {"name": "银行贷款余额", "type": "line", "showSymbol": False, "itemStyle": {"color": "#2563EB"},
             "data": [round(float(v), 1) for v in df0["bank_loans"]]},
            {"name": "银行权益", "type": "line", "showSymbol": False, "itemStyle": {"color": "#059669"},
             "data": [round(float(v), 1) for v in df0["bank_equity"]]},
            {"name": "当月坏账", "type": "bar", "itemStyle": {"color": "#DC2626"},
             "data": [round(float(v), 1) for v in df0["bad_debt"]]},
            {"name": "有效抵押率 LTV", "type": "line", "yAxisIndex": 1, "showSymbol": False,
             "lineStyle": {"type": "dashed"}, "itemStyle": {"color": "#7C3AED"},
             "data": [round(float(v), 3) for v in df0["effective_ltv"]]},
        ],
    }
    render_chart(opt_bank, df0[["month", "bank_loans", "bank_equity", "bad_debt", "effective_ltv", *res_cols]],
                 f"元数据 · {primary['name']}: cfg={primary['cfg_hash']}, seed={primary['seed']}", "m1_bank_ledger.csv", key="c_bank")

    st.divider()
    st.subheader("同配置同种子 · 逐位确定性校验")
    if st.button("🔁 用当前基线配置与同种子重跑并逐月比对 SHA-256 哈希"):
        with st.spinner("正在独立重跑并逐月比对状态哈希..."):
            w_check = run(primary["cfg"], seed=primary["seed"], months=primary["months"])
            h_old = list(df0["state_hash"].astype(str))
            h_new = list(w_check.hashes)
            matched = sum(1 for a, b in zip(h_old, h_new) if a == b)
            st.session_state["det_check"] = {
                "total": len(h_old),
                "matched": matched,
                "ok": h_old == h_new,
                "first_hash": h_new[0][:16] if h_new else "",
                "last_hash": h_new[-1][:16] if h_new else "",
            }
    dc = st.session_state.get("det_check")
    if dc:
        if dc["ok"]:
            st.success(f"✅ 确定性校验通过：{dc['matched']} / {dc['total']} 个月 SHA-256 状态哈希逐位完全一致！（首月 `{dc['first_hash']}` → 末月 `{dc['last_hash']}`）")
        else:
            st.error(f"❌ 确定性不一致：仅匹配 {dc['matched']} / {dc['total']} 个月。")

# ---------------------------------------------------------------- TAB 4: Automated Tests & Audit
with tabs[3]:
    st.subheader("自动化验收测试（pytest）")
    if st.button("🧪 运行全量 pytest 套件 (15 项)", type="primary"):
        with st.spinner("正在运行 pytest -v（含全规模 600 月守恒与确定性测试，约 35s）..."):
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-v"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            st.session_state["pytest_result"] = {
                "code": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "elapsed": time.perf_counter() - t0,
            }
    pr = st.session_state.get("pytest_result")
    if pr:
        if pr["code"] == 0:
            st.success(f"✅ 全部 pytest 验收测试通过（耗时 {pr['elapsed']:.1f}s）")
        else:
            st.error(f"❌ pytest 返回退出码 {pr['code']}")
        st.code(pr["stdout"] + ("\n" + pr["stderr"] if pr["stderr"] else ""), language="text")

    st.divider()
    st.subheader("核心代码无特判实时扫描（AST + 正则）")
    ok_scan, df_scan, issues = _scan_core_no_special_cases()
    if ok_scan:
        st.success(f"✅ 已扫描 core/ 下全部 {len(df_scan)} 个模块：零历史年份字面量、零国家/行业/职业剧情特判、零 LLM/网络导入。")
    else:
        st.error(f"❌ 发现违规项：{issues}")
    st.dataframe(df_scan, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- TAB 5: DuckDB & Config
with tabs[4]:
    st.subheader("DuckDB 实验记录管理")
    c_s1, c_s2 = st.columns([2, 1])
    with c_s1:
        save_name = st.text_input("保存当前基线为 DuckDB 文件名", value=f"m1_{primary['cfg_hash'][:8]}_s{primary['seed']}.duckdb")
    with c_s2:
        st.write("")
        st.write("")
        if st.button("💾 保存到 runs/", use_container_width=True):
            with st.spinner("保存中..."):
                w_save = run(primary["cfg"], seed=primary["seed"], months=primary["months"])
                p = save_duckdb(RUNS_DIR / save_name, w_save)
            st.success(f"已保存：{p.name}")

    dbs = sorted(RUNS_DIR.glob("*.duckdb"))
    if dbs:
        pick_db = st.selectbox("加载已有 DuckDB 记录到基线", dbs, format_func=lambda p: p.name)
        if st.button("📂 加载选中记录"):
            loaded = _load_duckdb_run(pick_db)
            if loaded:
                st.session_state["branches"][0] = loaded
                st.rerun()

    st.divider()
    st.subheader(f"当前基线完整配置（config_hash = `{primary['cfg_hash']}`）")
    st.code(yaml.safe_dump(primary["cfg"], allow_unicode=True, sort_keys=False), language="yaml")
