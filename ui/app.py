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

from core import World, config_hash, deep_merge, export_scene_json, load_config, record_scene, run, save_duckdb, step
from core.global_grid import build_drilldown_micro_config, load_global_config, load_global_table, run_global
from core.perception import regional_tech_share
from eval.baselines import no_change_baseline, simple_s_curve_extrapolation
from eval.m3_blind_and_ablation import evaluate_blind_scenario
from eval.m5_monte_carlo import apply_m5_global_sample
from eval.metrics_eval import evaluate_uk_textile, load_uk_textile_data
from eval.micro_realism import evaluate_micro_realism
from ui.echarts import render_chart
from ui.globe3d import render_3d_globe
from ui.m5_panel import render_m5_tab
from ui.sandbox3d import render_3d_sandbox

CONFIGS_DIR = ROOT / "configs"
RUNS_DIR = ROOT / "runs"
CORE_DIR = ROOT / "core"
CRITERIA_PATH = ROOT / "eval" / "criteria.yaml"

PALETTE = ["#2563EB", "#EA580C", "#059669", "#DC2626", "#7C3AED", "#0891B2", "#CA8A04", "#475569"]

st.set_page_config(
    page_title="WorldLoom · 宏观沙盘观测台",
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
  .banner-cal {
    background: #EFF6FF; border: 1px solid #3B82F6; border-left: 5px solid #2563EB;
    border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; color: #1E3A8A; font-size: 0.92rem;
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


@st.cache_data(show_spinner="正在运行 13 经济体 × 8 行业全球投入产出与贸易推演...")
def _run_global_cached(self_iter: float, months: int, seed: int):
    g_cfg = load_global_config(CONFIGS_DIR / "global_ai_2022_2026.yaml")
    g_cfg["tech_wave"]["self_iter"] = float(self_iter)
    g_cfg["run"]["months"] = int(months)
    table = load_global_table(ROOT / "data" / "global_icio_onet" / "global_icio_13x8.json")
    return run_global(g_cfg, table, seed=seed, months=months)


@st.cache_data(show_spinner="正在按同配置与同种子生成 3D 沙盘场景帧 (scene_frame v1.0)...")
def _load_or_build_scene(cfg_json: str, cfg_hash: str, seed: int, months: int) -> dict:
    cache_path = RUNS_DIR / f"scene_{cfg_hash[:12]}_s{seed}_m{months}.scene.json"
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            m = data.get("meta", {})
            if m.get("config_hash") == cfg_hash and int(m.get("seed", -1)) == seed and int(m.get("months", -1)) == months:
                return data
        except Exception:
            pass
    cfg = json.loads(cfg_json)
    bundle = record_scene(cfg, seed=seed, months=months, max_agents=640)
    try:
        export_scene_json(cache_path, bundle)
    except Exception:
        pass
    return bundle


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
            "年龄": int(round(float(W.age[i]))),
            "抚养": int(W.dependents[i]),
            "工龄(年)": round(float(max(0.0, W.tenure[i]) / 12.0), 1),
            "职业": T.key[int(W.occ[i])],
            "状态": status_map[int(W.status[i])],
            "入职渠道": "内推" if W.hired_via_ref[i] else ("公开" if W.status[i] == 1 else "—"),
            "现金": round(float(W.cash[i] / w.cents), 1),
            "当月工资": round(float(W.wage[i] / w.cents), 1),
            "参照工资": round(float(W.w_ref[i] / w.cents), 1),
            "相对剥夺(%)": round(100.0 * float(W.rel_deprivation[i]), 1),
            "感知威胁": round(float(W.threat[i]), 3),
            "焦虑": round(float(W.anxiety[i]), 3),
            "当下偏好β": round(float(W.present_bias[i]), 2),
            "适应力": round(float(W.adaptability[i]), 2),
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
        loaded = _load_duckdb_run(RUNS_DIR / "uk_textile_1780_1860_seed42.duckdb")
        if loaded is None:
            loaded = _load_duckdb_run(RUNS_DIR / "m1_placeholder_seed42.duckdb")
        if loaded is None:
            cfg = load_config(CONFIGS_DIR / "m1_abstract.yaml")
            loaded = _execute_run(cfg, seed=42, months=int(cfg["run"]["months"]), name="基线")
        st.session_state["branches"] = [loaded]
    if "pytest_result" not in st.session_state:
        st.session_state["pytest_result"] = None
    if "det_check" not in st.session_state:
        st.session_state["det_check"] = None


_init_session()

# ================================================================ SIDEBAR
st.sidebar.title("🎛 控制栏")
cfg_files = sorted(p for p in CONFIGS_DIR.glob("*.yaml") if not p.name.startswith(("global_", "m5_")))
default_cfg_idx = next((i for i, p in enumerate(cfg_files) if "uk_textile" in p.name), 0)
cfg_choice = st.sidebar.selectbox("场景配置", cfg_files, index=default_cfg_idx, format_func=lambda p: p.name)
base_cfg = load_config(cfg_choice)

scale_mode = st.sidebar.radio(
    "规模预设",
    ["全规模 (8,000 工人 + 600 厂主，约 11-16s)", "快速交互 (2,000 工人 + 200 厂主，约 3s)"],
    index=0,
)
seed = int(st.sidebar.number_input("随机种子 (seed)", min_value=0, max_value=999999, value=42, step=1))
default_months = int(base_cfg["run"]["months"])
months = int(st.sidebar.slider("模拟月数", min_value=120, max_value=1200, value=default_months, step=60))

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
    inet_base = base_cfg.get("channels", {}).get("internet", {})
    inet_on = st.checkbox("启用互联网舆论渠道", value=bool(inet_base.get("enabled", False)))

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
    live_cfg["scale"] = {"workers": 2000, "owners": 200, "regions": 4}
    live_cfg["initial"]["firms"] = {"A.k0": 60, "B.k0": 100}
    for t in live_cfg["technologies"]:
        if t["sector"] == "A" and t["key"] == "k1":
            t["learn_c0"] = float(t["learn_c0"]) * 0.25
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
if inet_on:
    live_cfg.setdefault("channels", {}).setdefault("internet", {})
    live_cfg["channels"]["internet"].setdefault("available_from", 0)
    live_cfg["channels"]["internet"].setdefault("ramp_months", 120)
    live_cfg["channels"]["internet"].setdefault("reach_start", 0.05)
    live_cfg["channels"]["internet"].setdefault("reach_end", 0.70)
    live_cfg["channels"]["internet"].setdefault("p_fact", 0.12)
    live_cfg["channels"]["internet"].setdefault("w_emotion", 0.50)
    live_cfg["channels"]["internet"].setdefault("algo_amp", 1.50)
    live_cfg["channels"]["internet"].setdefault("echo_strength", 0.50)
    live_cfg["channels"]["internet"].setdefault("distortion", 0.30)
    live_cfg["channels"]["internet"]["enabled"] = True
else:
    live_cfg.setdefault("channels", {}).setdefault("internet", {})["enabled"] = False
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

st.title("🧵 WorldLoom · 宏观沙盘观测台")
primary_meta = primary["cfg"].get("meta", {})
has_hist = bool(primary_meta.get("data_dir")) and (ROOT / str(primary_meta.get("data_dir"))).exists()
if has_hist:
    st.markdown(
        f'<div class="banner-cal">📊 <b>历史验证场景</b>：<code>{primary_meta.get("name")}</code> — '
        f'{primary_meta.get("era", "")}。所有历史数据点均附已发表文献来源、年份与单位，缺失年份显式标空。</div>',
        unsafe_allow_html=True,
    )
else:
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
    "🌍 全球 3D 沙盘与热力图 (M4/M5)",
    "🔮 M5 AI 未来推演与分叉观测台",
    "🎮 3D 城镇微沙盘",
    "📈 分支对比与核心曲线",
    "✅ 验证页 (历史叠加与基线)",
    "🧍 个体与地区观察 (时间轴)",
    "⚖️ 守恒账本与确定性校验",
    "🧪 自动化测试与无特判扫描",
    "💾 DuckDB 与配置详情",
])

# ---------------------------------------------------------------- TAB 0: M4/M5 Global 3D Earth, IO Heatmap & Micro Drill-Down
with tabs[0]:
    replay_br = st.session_state.get("m5_replay_branch")
    if replay_br is not None:
        rb_c1, rb_c2 = st.columns([4, 1])
        rb_c1.info(
            f"🔮 **正在位级回放 M5 蒙特卡洛分支**：档位 `{replay_br['tier'].upper()}` (`self_iter={replay_br['self_iter']}`) · "
            f"`seed={replay_br['seed']}` · `cfg={replay_br['cfg_hash'][:10]}` · 峰值全球失业 `{replay_br['peak_g_u_pct']:.2f}%` · 2040 产出 `{replay_br['end_g_out']:.2f}×`"
        )
        if rb_c2.button("↩ 退出分支回放", use_container_width=True, key="clear_m5_replay"):
            st.session_state["m5_replay_branch"] = None
            st.rerun()
        g_base = load_global_config(CONFIGS_DIR / "global_ai_2022_2026.yaml")
        g_tbl = load_global_table(ROOT / g_base["meta"]["table_path"])
        g_cfg_rep = apply_m5_global_sample(g_base, float(replay_br["self_iter"]), replay_br["params"], months=204)
        g_months = 204
        g_seed = int(replay_br["seed"])
        gw = run_global(g_cfg_rep, g_tbl, seed=g_seed, months=204)
    else:
        gc1, gc2, gc3 = st.columns([2, 2, 1])
        tier_map = {
            "关闭 0.000 (2022–2026 近期检验基准)": 0.0,
            "弱自迭代 0.0025": 0.0025,
            "中自迭代 0.0060": 0.0060,
            "强自迭代 0.0120 (依赖假设)": 0.0120,
        }
        with gc1:
            tier_lbl = st.selectbox("AI 自迭代档位 (self_iter)", list(tier_map.keys()), index=0, key="g_tier")
        with gc2:
            g_months_lbl = st.selectbox(
                "全球推演窗口",
                ["48 月 (2022.9–2026.9 现实检验)", "120 月 (2022.9–2032.9 中期推演)", "204 月 (2022.9–2039.9 M5 远期推演)"],
                index=0,
                key="g_win",
            )
        with gc3:
            g_seed = int(st.number_input("全球种子", min_value=0, max_value=999999, value=42, step=1, key="g_seed"))

        g_months = 48 if g_months_lbl.startswith("48") else (120 if g_months_lbl.startswith("120") else 204)
        gw = _run_global_cached(tier_map[tier_lbl], g_months, g_seed)
    render_3d_globe(gw, height=620)
    st.caption(
        "🌍 **全球 3D 沙盘说明**：13 经济体（覆盖全球 100% GDP 与 36.6 亿劳动力，基于世界银行 WDI 2023 + OECD ICIO 投入产出结构）× 8 大 ISIC 行业 = **104 个全球节点**。"
        "鼠标左键拖拽旋转地球、滚轮缩放、点击任意国家立柱或标签查看 8 行业详情；标 `*` 的非美经济体因任务暴露度由美国 O*NET 跨国映射，已显式标注**低可信度**。"
    )

    # 13x8 Global Interactive Heatmap Matrix
    st.subheader("🗺 全球 13 经济体 × 8 行业 精确热力矩阵")
    hm_metric = st.radio(
        "热力图指标",
        ["AI 企业渗透率 (%)", "入职招聘挤压 / 就业冲击 (%)", "国民焦虑指数 (×100)"],
        horizontal=True,
        key="hm_metric",
    )
    c_labels = [
        f"{c['name_zh']}({c['iso3']}){'' if c['exposure_confidence']=='high' else '*'}"
        for c in gw.countries
    ]
    s_labels = [s["sector_name_zh"] for s in gw.sectors]
    last_fr = gw.frames[-1]
    hm_data = []
    hm_rows = []
    for ci, c in enumerate(gw.countries):
        row_exp = {"经济体": c["iso3"], "名称": c["name_zh"], "O*NET可信度": c["exposure_confidence"]}
        for si, s in enumerate(gw.sectors):
            nid = ci * gw.S + si
            if hm_metric.startswith("AI"):
                v = round(100.0 * last_fr["nodes_adopt"][nid], 1)
            elif hm_metric.startswith("入职"):
                v = round(100.0 * last_fr["nodes_squeeze"][nid], 1)
            else:
                v = round(100.0 * last_fr["nodes_anx"][nid], 1)
            hm_data.append([si, ci, v])
            row_exp[s["sector_code"]] = v
        hm_rows.append(row_exp)
    vmax = max(10.0, max(x[2] for x in hm_data))
    opt_hm = {
        "title": {"text": f"期末 ({gw.cfg['meta']['start_year'] + (g_months - 1) / 12:.1f} 年) {hm_metric}  (* = 非美低可信度)", "left": 10, "top": 6, "textStyle": {"fontSize": 13.5}},
        "tooltip": {"position": "top"},
        "grid": {"left": 122, "right": 30, "top": 48, "bottom": 70},
        "xAxis": {"type": "category", "data": s_labels, "axisLabel": {"rotate": 24, "fontSize": 10.5}},
        "yAxis": {"type": "category", "data": c_labels, "axisLabel": {"fontSize": 10.5}},
        "visualMap": {
            "min": 0, "max": round(vmax, 1), "calculable": True, "orient": "horizontal", "left": "center", "bottom": 4,
            "inRange": {"color": ["#0EA5E9", "#34D399", "#FACC15", "#F97316", "#DC2626"]},
        },
        "series": [{"name": hm_metric, "type": "heatmap", "data": hm_data, "label": {"show": True, "fontSize": 9.5}}],
    }
    render_chart(opt_hm, pd.DataFrame(hm_rows), f"global_cfg={gw.cfg_hash}, seed={gw.seed}, self_iter={gw.self_iter}", "m4_global_heatmap_13x8.csv", height=420, key="g_hm")

    st.divider()
    # Node Detail & On-Demand Micro 3D Drill-Down (Spec §7 & §8)
    st.subheader("🔬 节点详情、投入产出传导来源与微观 3D 下钻细推")
    nd1, nd2, nd3 = st.columns([2, 2, 1])
    with nd1:
        pick_ci = st.selectbox("选择国家 / 经济体", range(gw.C), format_func=lambda i: f"{gw.countries[i]['name_zh']} ({gw.countries[i]['iso3']})", key="nd_c")
    with nd2:
        pick_si = st.selectbox("选择行业 (ISIC Rev.4)", range(gw.S), index=6, format_func=lambda i: f"{gw.sectors[i]['sector_name_zh']} ({gw.sectors[i]['sector_code']})", key="nd_s")
    node_idx = pick_ci * gw.S + pick_si
    n_meta = gw.nodes_meta[node_idx]
    c_meta = gw.countries[pick_ci]
    with nd3:
        st.write("")
        st.write("")
        run_drill = st.button("🔬 下钻 3D 小镇", type="primary", use_container_width=True)

    if n_meta["exposure_confidence"] == "high":
        st.success(f"✅ **可信度与假设**：`{n_meta['key']}` 使用美国原生 O*NET 任务暴露度（`θ={n_meta['theta_ai']:.2f}`, `q={n_meta['q_ai']:.2f}`，高可信度）；当前自迭代档位 `self_iter={gw.self_iter}`。")
    else:
        st.warning(
            f"⚠️ **低可信度提示（按规范必标）**：`{n_meta['key']}` ({c_meta['name_zh']} · {n_meta['sector_zh']}) 的 AI 任务暴露度（`θ={n_meta['theta_ai']:.2f}`）"
            f"由**美国 O*NET 职业任务映射而来，用于非美经济体可信度较低**；本地工资/贸易结构锚定世界银行 WDI 2023 + OECD ICIO 投入产出表，自迭代档位 `self_iter={gw.self_iter}`。"
        )

    dm1, dm2, dm3, dm4, dm5 = st.columns(5)
    dm1.metric("节点企业 AI 渗透", f"{100 * gw.adopt_started[node_idx]:.1f}%", delta=f"已落地投产 {100 * gw.adopt_active[node_idx]:.1f}%", delta_color="off")
    dm2.metric("旧 / 新技术就业 (千人)", f"{int(gw.emp_old[node_idx]):,} / {int(gw.emp_new[node_idx]):,}", delta=f"再培训 {int(gw.retrain[node_idx]):,} 千人", delta_color="off")
    dm3.metric("入职招聘挤压指数", f"{100 * gw.hiring_squeeze[node_idx]:.1f}%", delta=f"焦虑 {gw.anxiety[node_idx]:.2f}", delta_color="off")
    dm4.metric("价格 / 产出变化", f"{gw.price[node_idx]:.2f}× / {gw.output[node_idx] / max(gw.x0[node_idx], 1e-6):.2f}×", delta=f"IO成本传导 {100 * gw.io_cost_shock[node_idx]:+.2f}%", delta_color="off")
    dm5.metric("2023 增加值 / 就业", f"${n_meta['va_bn']:.0f}B", delta=f"{n_meta['emp_m']:.2f}M 劳动力", delta_color="off")

    props = gw.top_propagation_sources(node_idx, k=6)
    if props:
        st.markdown("**主要投入产出与贸易传导来源（来自 104×104 Leontief 矩阵）**")
        st.dataframe(pd.DataFrame(props).rename(columns={
            "source_key": "来源节点", "country": "来源国", "sector_zh": "来源行业",
            "channel": "传导通道", "io_weight": "直接消耗系数 a_ij", "intensity": "传导强度指数",
        }), use_container_width=True, hide_index=True)

    if run_drill:
        with st.spinner(f"正在为 {n_meta['key']} 生成 1,600 真实人类个体的 v0.4 微观细推与 3D 小镇场景..."):
            micro_base = load_config(CONFIGS_DIR / "uk_textile_1780_1860.yaml")
            d_cfg = build_drilldown_micro_config(micro_base, gw.cfg, gw.table, node_idx, workers=1600, months=max(60, g_months))
            st.session_state["drill_bundle"] = record_scene(d_cfg, seed=g_seed, months=int(d_cfg["run"]["months"]), max_agents=480)
            st.session_state["drill_title"] = f"{c_meta['name_zh']} ({n_meta['country']}) × {n_meta['sector_zh']} ({n_meta['sector']})"

    if st.session_state.get("drill_bundle") is not None:
        st.markdown(f"#### 🏙 节点微观 3D 细推实景：{st.session_state['drill_title']}")
        render_3d_sandbox(st.session_state["drill_bundle"], height=640)

    # 2022-2026 Reality Check Section
    st.divider()
    st.subheader("📊 2022–2026 AI 近期趋势现实对照（规则冻结后运行 · tag=`v0.8-blind-freeze` · 8/8 通过）")
    obs_ai_p = ROOT / "data" / "ai_2022_2026" / "adoption_and_signals.csv"
    if obs_ai_p.exists():
        obs_ai = pd.read_csv(obs_ai_p)
        usa_i = next(i for i, c in enumerate(gw.countries) if c["iso3"] == "USA")
        usa_ict_id = next(n["id"] for n in gw.nodes_meta if n["key"] == "USA.ICT_FIN")
        usa_con_id = next(n["id"] for n in gw.nodes_meta if n["key"] == "USA.CON")
        sy_g = float(gw.cfg["meta"]["start_year"])
        sim_yg = [round(sy_g + (r["month"] - 1) / 12.0, 2) for r in gw.history]
        usa_all_s = [round(100.0 * r["countries"][usa_i]["adopt_firm"], 2) for r in gw.history]
        usa_wrk_s = [round(100.0 * r["countries"][usa_i]["worker_use"], 2) for r in gw.history]
        fr_yg = [round(sy_g + (fr["m"] - 1) / 12.0, 2) for fr in gw.frames]
        usa_ict_s = [round(100.0 * fr["nodes_adopt"][usa_ict_id], 2) for fr in gw.frames]
        usa_con_s = [round(100.0 * fr["nodes_adopt"][usa_con_id], 2) for fr in gw.frames]

        def _xy2(xs, ys, sc=1.0):
            return [[round(float(x), 2), round(float(y) * sc, 2)] for x, y in zip(xs, ys) if pd.notna(y)]

        opt_ai = {
            "title": {"text": "美国 AI 扩散：冻结规则模拟 vs Census BTOS & Bick-Blandin-Deming (2022–2026)", "left": 10, "top": 8, "textStyle": {"fontSize": 13.5}},
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 34, "left": 10, "type": "scroll", "textStyle": {"fontSize": 11}},
            "grid": {"left": 48, "right": 24, "top": 82, "bottom": 44},
            "xAxis": {"type": "value", "min": 2022.8, "max": round(sy_g + g_months / 12.0 + 0.1, 1), "name": "年份", "nameLocation": "middle", "nameGap": 25},
            "yAxis": {"type": "value", "name": "渗透率(%)", "min": 0, "max": 85},
            "series": [
                {"name": "模拟·美全行业企业", "type": "line", "showSymbol": False, "itemStyle": {"color": "#2563EB"}, "lineStyle": {"width": 2.4}, "data": _xy2(sim_yg, usa_all_s)},
                {"name": "模拟·美信息/金融/专业服务", "type": "line", "showSymbol": False, "itemStyle": {"color": "#7C3AED"}, "lineStyle": {"width": 2.3}, "data": _xy2(fr_yg, usa_ict_s)},
                {"name": "模拟·美员工AI使用", "type": "line", "showSymbol": False, "itemStyle": {"color": "#059669"}, "lineStyle": {"type": "dashed", "width": 1.8}, "data": _xy2(sim_yg, usa_wrk_s)},
                {"name": "模拟·美建筑业(物理对照)", "type": "line", "showSymbol": False, "itemStyle": {"color": "#64748B"}, "lineStyle": {"type": "dotted", "width": 1.5}, "data": _xy2(fr_yg, usa_con_s)},
                {"name": "现实·Census BTOS全行业", "type": "scatter", "symbolSize": 10, "itemStyle": {"color": "#DC2626"}, "data": _xy2(obs_ai["year"], obs_ai["btos_us_all_firms"], 100)},
                {"name": "现实·BTOS信息/专业服务", "type": "scatter", "symbol": "diamond", "symbolSize": 11, "itemStyle": {"color": "#EA580C"}, "data": _xy2(obs_ai["year"], obs_ai["btos_us_ict_prof_firms"], 100)},
                {"name": "现实·BBD 2024员工周使用", "type": "scatter", "symbol": "triangle", "symbolSize": 12, "itemStyle": {"color": "#059669"}, "data": _xy2(obs_ai["year"], obs_ai["worker_genai_weekly_us"], 100)},
            ],
        }
        render_chart(opt_ai, obs_ai, f"global_cfg={gw.cfg_hash}, seed={gw.seed} | 注：BTOS 于 2025.11 放宽问卷口径至任意业务职能", "m4_ai_2022_2026_reality.csv", height=360, key="m4_rc")
        with st.expander("📚 2022–2026 现实数据来源清单与原始表（缺失季度显式留空）", expanded=False):
            st.dataframe(obs_ai, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- TAB 1: M5 AI Projection & Bifurcation Observatory
with tabs[1]:
    render_m5_tab(render_chart, RUNS_DIR, ROOT)

# ---------------------------------------------------------------- TAB 2: 3D Living Micro-Town Sandbox
with tabs[2]:
    sc_items = [
        ("🧵 英国纺织", "uk_textile_1780_1860_seed42.duckdb", "uk_textile_1780_1860.yaml"),
        ("⚡ 电气化 A", "electrification_1880_1940_seed42.duckdb", "electrification_1880_1940.yaml"),
        ("💻 信息 IT B", "it_1970_2010_seed42.duckdb", "it_1970_2010.yaml"),
        ("🚜 拖拉机 C", "tractors_1910_1960_seed42.duckdb", "tractors_1910_1960.yaml"),
        ("🌽 杂交玉米 D", "hybrid_corn_1930_1960_seed42.duckdb", "hybrid_corn_1930_1960.yaml"),
        ("🚂 内燃机车 E", "diesel_locomotives_1935_1960_seed42.duckdb", "diesel_locomotives_1935_1960.yaml"),
        ("🏭 连铸炼钢 F", "continuous_casting_1965_1995_seed42.duckdb", "continuous_casting_1965_1995.yaml"),
        ("🧬 转基因玉米 G", "ge_corn_1995_2012_seed42.duckdb", "ge_corn_1995_2012.yaml"),
        ("☎️ 拨号电话 H", "dial_telephone_1920_1965_seed42.duckdb", "dial_telephone_1920_1965.yaml"),
        ("🧶 机械采棉 I", "cotton_harvester_1948_1970_seed42.duckdb", "cotton_harvester_1948_1970.yaml"),
    ]
    for row_start in (0, 5):
        sc_cols = st.columns(5)
        for ci, (lbl, db_name, cfg_name) in enumerate(sc_items[row_start:row_start + 5]):
            si = row_start + ci
            if sc_cols[ci].button(lbl, use_container_width=True, key=f"sc3d_{si}"):
                p_db = RUNS_DIR / db_name
                loaded = _load_duckdb_run(p_db)
                if loaded is None:
                    c_tmp = load_config(CONFIGS_DIR / cfg_name)
                    loaded = _execute_run(c_tmp, seed=42, months=int(c_tmp["run"]["months"]), name=lbl)
                st.session_state["branches"][0] = loaded
                st.rerun()

    scene_bundle = _load_or_build_scene(
        json.dumps(primary["cfg"], sort_keys=True),
        primary["cfg_hash"],
        primary["seed"],
        primary["months"],
    )
    render_3d_sandbox(scene_bundle, height=700)

    f_l, f_r = st.columns([3, 1])
    with f_l:
        st.caption(
            "🎮 **操作说明**：左键拖拽旋转 · 滚轮缩放 · 右键平移 · **直接点击任意 3D 工厂或走路的工人小人**查看真实个体微观档案；"
            "右上角可切换「👔 职业模式 / 🔥 情绪热力」「📡 舆论波」「☀ 白昼 / 🌅 黄昏 / 🌙 夜景」与视角预设。"
            "所有建筑兴衰、脚手架改造、焦虑波动与通勤去向均由 `core/` 确定性账本逐帧驱动，与右侧曲线同配置同哈希。"
        )
    with f_r:
        scene_bytes = json.dumps(scene_bundle, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        st.download_button(
            "⬇ 导出 3D 帧 (UE5/Unity)",
            data=scene_bytes,
            file_name=f"{scene_bundle['meta']['name']}_s{primary['seed']}.scene.json",
            mime="application/json",
            use_container_width=True,
        )

# ---------------------------------------------------------------- TAB 3: Branch Curves
with tabs[3]:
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

# ---------------------------------------------------------------- TAB 4: Historical Validation Page
with tabs[4]:
    q_items = [
        ("📂 M2 英国纺织", "uk_textile_1780_1860_seed42.duckdb"),
        ("📂 复检 A 电气化", "electrification_1880_1940_seed42.duckdb"),
        ("📂 复检 B 信息IT", "it_1970_2010_seed42.duckdb"),
        ("📂 复检 C 拖拉机", "tractors_1910_1960_seed42.duckdb"),
        ("🌽 复检 D 杂交玉米", "hybrid_corn_1930_1960_seed42.duckdb"),
        ("🚂 复检 E 内燃机车", "diesel_locomotives_1935_1960_seed42.duckdb"),
        ("🏭 复检 F 连铸炼钢", "continuous_casting_1965_1995_seed42.duckdb"),
        ("🧬 复检 G 转基因玉米", "ge_corn_1995_2012_seed42.duckdb"),
        ("☎️ 真盲测 H 拨号电话", "dial_telephone_1920_1965_seed42.duckdb"),
        ("🧶 真盲测 I 机械采棉", "cotton_harvester_1948_1970_seed42.duckdb"),
    ]
    for row_start in (0, 5):
        q_cols = st.columns(5)
        for ci, (lbl, fname) in enumerate(q_items[row_start:row_start + 5]):
            qi = row_start + ci
            p_db = RUNS_DIR / fname
            if p_db.exists() and q_cols[ci].button(lbl, use_container_width=True, key=f"qload_{qi}"):
                loaded = _load_duckdb_run(p_db)
                if loaded:
                    st.session_state["branches"][0] = loaded
                    st.rerun()

    if not has_hist:
        st.info("当前基线为 M1 抽象占位场景（无历史真值数据）。点击上方按钮可一键加载 M2 或盲测历史验证记录。")
    elif primary_meta.get("blind_test") in ("A", "B", "C", "D", "E", "F", "G", "H", "I"):
        data_dir = ROOT / str(primary_meta["data_dir"])
        with open(CRITERIA_PATH, encoding="utf-8") as f:
            crit = yaml.safe_load(f)
        with open(data_dir / "manifest.yaml", encoding="utf-8") as f:
            manifest = yaml.safe_load(f)
        obs_df = pd.read_csv(data_dir / "adoption.csv")
        bt = primary_meta.get("blind_test")
        df_eval = df0.copy()
        if bt == "A":
            obs_col, sim_col = "mech_drive_elec_share", "pen_cap_A_k1"
        elif bt == "B":
            obs_col, sim_col = "workplace_computer_share", "emp_share_A_k1"
        elif bt == "C":
            obs_col, sim_col = "farms_with_tractors_share", "firm_share_A_k1"
            tot_f = df_eval["firms_A_k0"] + df_eval["firms_A_k1"]
            df_eval["firm_share_A_k1"] = np.where(tot_f > 0, df_eval["firms_A_k1"] / np.maximum(tot_f, 1), np.nan)
        elif bt == "D":
            obs_col, sim_col = "hybrid_corn_acreage_share", "firm_share_A_k1"
            tot_f = df_eval["firms_A_k0"] + df_eval["firms_A_k1"]
            df_eval["firm_share_A_k1"] = np.where(tot_f > 0, df_eval["firms_A_k1"] / np.maximum(tot_f, 1), np.nan)
        elif bt == "E":
            obs_col, sim_col = "diesel_locomotive_share", "pen_cap_A_k1"
        elif bt == "F":
            obs_col, sim_col = "continuous_casting_share", "pen_out_A_k1"
        elif bt == "G":
            obs_col, sim_col = "ge_corn_acreage_share", "firm_share_A_k1"
            tot_f = df_eval["firms_A_k0"] + df_eval["firms_A_k1"]
            df_eval["firm_share_A_k1"] = np.where(tot_f > 0, df_eval["firms_A_k1"] / np.maximum(tot_f, 1), np.nan)
        elif bt == "H":
            obs_col, sim_col = "dial_telephone_share", "pen_cap_A_k1"
        else:
            obs_col, sim_col = "cotton_mech_harvest_share", "pen_out_A_k1"
        ev = evaluate_blind_scenario(df_eval, primary["cfg"], data_dir / "adoption.csv", obs_col, sim_col, crit)
        checks = ev["checks"]
        n_pass = sum(1 for k, v in checks.items() if k != "all_passed" and v)
        n_tot = len(checks) - 1
        st.subheader(f"历史验证结果 · {primary_meta.get('era', primary_meta.get('name'))}")
        if checks["all_passed"]:
            st.success(f"✅ 全部 {n_pass} / {n_tot} 项通过锁定及格线！(tag={primary_meta.get('frozen_tag')}, cfg={primary['cfg_hash']}, seed={primary['seed']})")
        else:
            failed = [k for k, v in checks.items() if k != "all_passed" and not v]
            st.error(f"❌ 通过 {n_pass} / {n_tot} 项；未过线项：{', '.join(failed)}")
        b_rows = [
            {"检验项": "拐点时间误差 (≤10年)", "历史值": f"{ev['t50_obs']:.1f}", "模拟值": f"{ev['t50_sim']:.1f} (误差 {ev['t50_err']:.1f}年)" if pd.notna(ev["t50_sim"]) else "未达50%",
             "无变化基线": "—", "简单S曲线外推": f"{ev['t50_s_curve']:.1f}", "及格": "✅" if checks["inflection_within_10y"] else "❌"},
            {"检验项": "渗透率 MAE (优于双基线)", "历史值": "—", "模拟值": f"{ev['mae_sim']:.3f}",
             "无变化基线": f"{ev['mae_no_change']:.3f}", "简单S曲线外推": f"{ev['mae_s_curve']:.3f}",
             "及格": "✅" if (checks["beats_no_change"] and checks["beats_s_curve"]) else "❌"},
            {"检验项": "旧职业自然衰落", "历史值": "下降", "模拟值": f"期末占期初 {100*ev['old_job_end_norm']:.1f}%",
             "无变化基线": "100%", "简单S曲线外推": "—", "及格": "✅" if checks["direction_old_job_decline"] else "❌"},
            {"检验项": "相对工资分化方向", "历史值": "分化", "模拟值": f"{ev['pre_wage_ratio']:.2f} → 最低 {ev['min_wage_ratio']:.2f}",
             "无变化基线": "—", "简单S曲线外推": "—", "及格": "✅" if checks["direction_wage_divergence"] else "❌"},
            {"检验项": "部门 A 生产率跃升", "历史值": "显著上升", "模拟值": f"期末 {ev['end_prod_mult']:.2f}×",
             "无变化基线": "1.0×", "简单S曲线外推": "—", "及格": "✅" if checks["direction_productivity_jump"] else "❌"},
            {"检验项": "过渡期收入分化方向", "历史值": "上升", "模拟值": f"{ev['gini_pre']:.3f} → 峰 {ev['gini_peak']:.3f}",
             "无变化基线": "0", "简单S曲线外推": "—", "及格": "✅" if checks["direction_inequality_rise"] else "❌"},
            {"检验项": "微观预防性储蓄", "历史值": ">0", "模拟值": f"{ev['anx_saving_gap_pp']:+.2f}pp ({100*ev['hi_beats_lo_frac']:.0f}%月)",
             "无变化基线": "0", "简单S曲线外推": "—", "及格": "✅" if checks["micro_precautionary_saving"] else "❌"},
            {"检验项": "账本精确守恒", "历史值": "0", "模拟值": f"{ev['max_conservation_residual']}",
             "无变化基线": "—", "简单S曲线外推": "—", "及格": "✅" if checks["exact_conservation"] else "❌"},
        ]
        st.dataframe(pd.DataFrame(b_rows), use_container_width=True, hide_index=True)

        start_y = float(primary_meta.get("start_year", 1880))
        end_y = float(primary_meta.get("end_year", 1940))
        sim_y = start_y + (df0["month"].to_numpy(float) - 1.0) / 12.0
        tot_a = df0["emp_A_k0"] + df0["emp_A_k1"]
        if bt in ("A", "E", "H"):
            sim_ser = df0["pen_cap_A_k1"].to_numpy(float)
        elif bt in ("F", "I"):
            sim_ser = df0["pen_out_A_k1"].to_numpy(float)
        elif bt == "B":
            sim_ser = np.where(tot_a > 0, df0["emp_A_k1"] / np.maximum(tot_a, 1), np.nan)
        else:
            sim_ser = df_eval["firm_share_A_k1"].to_numpy(float)
        oy, ov = np.array(ev["years"]), np.array(ev["obs"])
        sc_c = simple_s_curve_extrapolation(sim_y, oy, ov, fit_max_pen=0.15)["pred"]
        nc_c = no_change_baseline(sim_y, oy, ov)
        def _xyb(xs, ys, sc=1.0):
            return [[round(float(x), 2), round(float(y) * sc, 2)] for x, y in zip(xs, ys) if pd.notna(y)]
        opt_b = {
            "title": {"text": f"盲测 {primary_meta.get('blind_test')}：模拟 vs 历史 vs 双基线", "left": 10, "top": 8, "textStyle": {"fontSize": 14}},
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 34, "left": 10, "type": "scroll", "itemWidth": 14, "textStyle": {"fontSize": 11}},
            "grid": {"left": 48, "right": 24, "top": 88, "bottom": 44},
            "xAxis": {"type": "value", "min": start_y, "max": end_y + 1, "name": "年份", "nameLocation": "middle", "nameGap": 25},
            "yAxis": {"type": "value", "name": "渗透(%)", "nameGap": 12, "min": 0, "max": 105},
            "series": [
                {"name": "模拟", "type": "line", "showSymbol": False, "itemStyle": {"color": "#2563EB"}, "lineStyle": {"width": 2.4}, "data": _xyb(sim_y[::3], sim_ser[::3], 100)},
                {"name": "历史数据", "type": "scatter", "symbolSize": 9, "itemStyle": {"color": "#DC2626"}, "data": _xyb(oy, ov, 100)},
                {"name": "简单S曲线外推", "type": "line", "showSymbol": False, "lineStyle": {"type": "dashed", "width": 1.6}, "itemStyle": {"color": "#D97706"}, "data": _xyb(sim_y[::6], sc_c[::6], 100)},
                {"name": "无变化基线", "type": "line", "showSymbol": False, "lineStyle": {"type": "dotted", "width": 1.4}, "itemStyle": {"color": "#64748B"}, "data": _xyb(sim_y[::12], nc_c[::12], 100)},
            ],
        }
        exp_b = pd.DataFrame({"year": oy, "obs": ov, "sim": ev["sim"], "s_curve": ev["s_curve"], "no_change": ev["no_change"]})
        render_chart(opt_b, exp_b, f"tag={primary_meta.get('frozen_tag')} | cfg={primary['cfg_hash']}, seed={primary['seed']} | MAE={ev['mae_sim']:.3f} vs S曲线={ev['mae_s_curve']:.3f}", f"m3_blind_{primary_meta.get('blind_test')}.csv", key="vb1")

        with st.expander("📚 盲测历史数据来源清单与原始表（缺失值显式标空）", expanded=False):
            src_rows = [{"来源ID": k, "文献引用": v["citation"], "用途": v["used_for"]} for k, v in manifest["sources"].items()]
            st.dataframe(pd.DataFrame(src_rows), use_container_width=True, hide_index=True)
            st.dataframe(obs_df, use_container_width=True, hide_index=True)
    else:
        data_dir = ROOT / str(primary_meta["data_dir"])
        ev = evaluate_uk_textile(df0, primary["cfg"], data_dir, CRITERIA_PATH)
        adopt_df, wages_df, manifest = load_uk_textile_data(data_dir)
        start_y = float(primary_meta.get("start_year", 1780))
        sim_y = start_y + (df0["month"].to_numpy(float) - 1.0) / 12.0
        yr_labels = [f"{y:.1f}" for y in sim_y]

        st.subheader(f"历史验证与基线对比 · {primary_meta.get('era', primary_meta.get('name'))}")
        checks = ev["checks"]
        n_pass = sum(1 for k, v in checks.items() if k != "all_passed" and v)
        n_tot = len(checks) - 1
        if checks["all_passed"]:
            st.success(f"✅ 全部 {n_pass} / {n_tot} 项宏观、微观与守恒指标通过及格线！(cfg={primary['cfg_hash']}, seed={primary['seed']})")
        else:
            failed = [k for k, v in checks.items() if k != "all_passed" and not v]
            st.warning(f"⚠️ 当前通过 {n_pass} / {n_tot} 项；未通过项：{', '.join(failed)}")

        # Scorecard table
        po, pc, oj, wg, pr, mi = ev["pen_out"], ev["pen_cap"], ev["old_job"], ev["wages"], ev["productivity"], ev["micro"]
        score_rows = [
            {"检验项": "产量渗透率拐点误差 (≤10年)", "历史值": f"{po['t50_obs']:.1f}", "模拟值": f"{po['t50_sim']:.1f} (误差 {po['t50_err']:.1f}年)",
             "无变化基线": "—", "简单S曲线外推": f"{po['t50_s_curve']:.1f}", "及格": "✅" if checks["inflection_out_within_10y"] else "❌"},
            {"检验项": "产量渗透率 MAE (低于双基线)", "历史值": "—", "模拟值": f"{po['mae_sim']:.3f}",
             "无变化基线": f"{po['mae_no_change']:.3f}", "简单S曲线外推": f"{po['mae_s_curve']:.3f}",
             "及格": "✅" if (checks["pen_out_beats_no_change"] and checks["pen_out_beats_s_curve"]) else "❌"},
            {"检验项": "织机/机台占比拐点误差 (≤10年)", "历史值": f"{pc['t50_obs']:.1f}", "模拟值": f"{pc['t50_sim']:.1f} (误差 {pc['t50_err']:.1f}年)",
             "无变化基线": "—", "简单S曲线外推": f"{pc['t50_s_curve']:.1f}", "及格": "✅" if checks["inflection_cap_within_10y"] else "❌"},
            {"检验项": "织机/机台占比 MAE (低于双基线)", "历史值": "—", "模拟值": f"{pc['mae_sim']:.3f}",
             "无变化基线": f"{pc['mae_no_change']:.3f}", "简单S曲线外推": f"{pc['mae_s_curve']:.3f}",
             "及格": "✅" if (checks["pen_cap_beats_no_change"] and checks["pen_cap_beats_s_curve"]) else "❌"},
            {"检验项": "手工织工自然衰落 MAE (1820=100%)", "历史值": f"减半于 {oj['t50_drop_obs']:.1f}", "模拟值": f"{oj['mae_sim']:.3f} (减半于 {oj['t50_drop_sim']:.1f})",
             "无变化基线": f"{oj['mae_no_change']:.3f}", "简单S曲线外推": "—", "及格": "✅" if (checks["old_job_beats_no_change"] and checks["direction_old_job_decline"]) else "❌"},
            {"检验项": "相对工资分化 (旧职业/参照职业)", "历史值": "1.06 → 0.29", "模拟值": f"{wg['sim_pre_ratio']:.2f} → 最低 {wg['sim_min_ratio']:.2f}",
             "无变化基线": f"MAE {wg['mae_no_change']:.3f}", "简单S曲线外推": "—", "及格": "✅" if checks["direction_wage_divergence"] else "❌"},
            {"检验项": "部门 A 劳动生产率跃升", "历史值": "3.5×(1823) → 4.75×(1833)", "模拟值": f"期末 {pr['end_mult']:.1f}× (2×于 {pr['t_prod_2x']:.1f})",
             "无变化基线": "1.0×", "简单S曲线外推": "—", "及格": "✅" if checks["direction_productivity_jump"] else "❌"},
            {"检验项": "过渡期收入分化 (恩格斯停顿方向)", "历史值": "基尼/利润份额阶段上升", "模拟值": f"{wg['gini_pre']:.3f} → 峰 {wg['gini_peak']:.3f} (+{wg['gini_rise']:.3f})",
             "无变化基线": "0.000", "简单S曲线外推": "—", "及格": "✅" if checks["direction_inequality_rise"] else "❌"},
            {"检验项": "微观预防性储蓄 (高焦虑>低焦虑)", "历史值": "+0.30 pp/pp (Mody 2012)", "模拟值": f"中位差 {mi['anx_saving_gap_pp']:+.2f}pp ({100*mi['hi_beats_lo_frac']:.0f}%月成立)",
             "无变化基线": "0.00 pp", "简单S曲线外推": "—", "及格": "✅" if checks["micro_precautionary_saving"] else "❌"},
            {"检验项": "账本精确守恒 (960 月全程)", "历史值": "0", "模拟值": f"{ev['max_conservation_residual']}",
             "无变化基线": "—", "简单S曲线外推": "—", "及格": "✅" if checks["exact_conservation"] else "❌"},
        ]
        st.dataframe(pd.DataFrame(score_rows), use_container_width=True, hide_index=True)

        # Helper to pair (year, value) for ECharts value x-axis
        def _xy(xs, ys, scale=1.0):
            return [[round(float(x), 2), round(float(y) * scale, 2)] for x, y in zip(xs, ys) if pd.notna(y)]

        vc1, vc2 = st.columns(2)
        with vc1:
            oy, ov = np.array(po["years"]), np.array(po["obs"])
            sc_curve = simple_s_curve_extrapolation(sim_y, oy, ov, fit_max_pen=0.15)["pred"]
            nc_curve = no_change_baseline(sim_y, oy, ov)
            opt_v1 = {
                "title": {"text": "产量渗透率：模拟 vs 历史 vs 基线", "left": 10, "top": 8, "textStyle": {"fontSize": 14}},
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 34, "left": 10, "type": "scroll", "itemWidth": 14, "textStyle": {"fontSize": 11}},
                "grid": {"left": 48, "right": 20, "top": 88, "bottom": 44},
                "xAxis": {"type": "value", "min": 1780, "max": 1862, "name": "年份", "nameLocation": "middle", "nameGap": 25},
                "yAxis": {"type": "value", "name": "渗透(%)", "nameGap": 12, "min": 0, "max": 105},
                "series": [
                    {"name": "模拟 (产量份额)", "type": "line", "showSymbol": False, "itemStyle": {"color": "#2563EB"},
                     "lineStyle": {"width": 2.3}, "data": _xy(sim_y[::3], df0["pen_out_A_k1"].iloc[::3], 100)},
                    {"name": "历史数据", "type": "scatter", "symbolSize": 9, "itemStyle": {"color": "#DC2626"},
                     "data": _xy(oy, ov, 100)},
                    {"name": "简单S曲线外推", "type": "line", "showSymbol": False, "lineStyle": {"type": "dashed", "width": 1.6},
                     "itemStyle": {"color": "#D97706"}, "data": _xy(sim_y[::6], sc_curve[::6], 100)},
                    {"name": "无变化基线", "type": "line", "showSymbol": False, "lineStyle": {"type": "dotted", "width": 1.4},
                     "itemStyle": {"color": "#64748B"}, "data": _xy(sim_y[::12], nc_curve[::12], 100)},
                ],
            }
            exp_v1 = pd.DataFrame({"year": oy, "obs_output_share": ov, "sim_output_share": po["sim"], "s_curve": po["s_curve"], "no_change": po["no_change"]})
            render_chart(opt_v1, exp_v1, f"cfg={primary['cfg_hash']}, seed={primary['seed']} | MAE 模拟={po['mae_sim']:.3f} vs S曲线={po['mae_s_curve']:.3f}", "m2_val_output_pen.csv", key="v1")

        with vc2:
            cy, cv = np.array(pc["years"]), np.array(pc["obs"])
            sc_c = simple_s_curve_extrapolation(sim_y, cy, cv, fit_max_pen=0.15)["pred"]
            nc_c = no_change_baseline(sim_y, cy, cv)
            emp_sh = np.where(df0["emp_A_k0"] + df0["emp_A_k1"] > 0, df0["emp_A_k1"] / np.maximum(df0["emp_A_k0"] + df0["emp_A_k1"], 1), np.nan)
            opt_v2 = {
                "title": {"text": "织机/机台占比：模拟 vs 历史 vs 基线", "left": 10, "top": 8, "textStyle": {"fontSize": 14}},
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 34, "left": 10, "type": "scroll", "itemWidth": 14, "textStyle": {"fontSize": 11}},
                "grid": {"left": 48, "right": 20, "top": 88, "bottom": 44},
                "xAxis": {"type": "value", "min": 1780, "max": 1862, "name": "年份", "nameLocation": "middle", "nameGap": 25},
                "yAxis": {"type": "value", "name": "占比(%)", "nameGap": 12, "min": 0, "max": 105},
                "series": [
                    {"name": "模拟 (机台/工人份额)", "type": "line", "showSymbol": False, "itemStyle": {"color": "#059669"},
                     "lineStyle": {"width": 2.3}, "data": _xy(sim_y[::3], emp_sh[::3], 100)},
                    {"name": "历史数据", "type": "scatter", "symbolSize": 9, "itemStyle": {"color": "#DC2626"},
                     "data": _xy(cy, cv, 100)},
                    {"name": "简单S曲线外推", "type": "line", "showSymbol": False, "lineStyle": {"type": "dashed", "width": 1.6},
                     "itemStyle": {"color": "#D97706"}, "data": _xy(sim_y[::6], sc_c[::6], 100)},
                    {"name": "无变化基线", "type": "line", "showSymbol": False, "lineStyle": {"type": "dotted", "width": 1.4},
                     "itemStyle": {"color": "#64748B"}, "data": _xy(sim_y[::12], nc_c[::12], 100)},
                ],
            }
            exp_v2 = pd.DataFrame({"year": cy, "obs_loom_share": cv, "sim_emp_share": pc["sim"], "s_curve": pc["s_curve"], "no_change": pc["no_change"]})
            render_chart(opt_v2, exp_v2, f"cfg={primary['cfg_hash']}, seed={primary['seed']} | MAE 模拟={pc['mae_sim']:.3f} vs S曲线={pc['mae_s_curve']:.3f}", "m2_val_loom_share.csv", key="v2")

        vc3, vc4 = st.columns(2)
        with vc3:
            e0 = df0["emp_A_k0"].to_numpy(float)
            bm = (sim_y >= 1800) & (sim_y <= 1820)
            e0_norm = e0 / max(float(e0[bm].mean()), 1.0)
            opt_v3 = {
                "title": {"text": "手工织工自然衰落 (无特判规则)", "left": 10, "top": 8, "textStyle": {"fontSize": 14}},
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 34, "left": 10, "type": "scroll", "itemWidth": 14, "textStyle": {"fontSize": 11}},
                "grid": {"left": 48, "right": 20, "top": 88, "bottom": 44},
                "xAxis": {"type": "value", "min": 1780, "max": 1862, "name": "年份", "nameLocation": "middle", "nameGap": 25},
                "yAxis": {"type": "value", "name": "指数(%)", "nameGap": 12, "min": 0, "max": 120},
                "series": [
                    {"name": "模拟 A.k0 就业指数", "type": "line", "showSymbol": False, "itemStyle": {"color": "#7C3AED"},
                     "lineStyle": {"width": 2.3}, "data": _xy(sim_y[::3], e0_norm[::3], 100)},
                    {"name": "历史手工织工 (1820=100%)", "type": "scatter", "symbolSize": 9, "itemStyle": {"color": "#DC2626"},
                     "data": _xy(oj["years"], oj["obs_norm"], 100)},
                    {"name": "无变化基线", "type": "line", "showSymbol": False, "lineStyle": {"type": "dotted", "width": 1.4},
                     "itemStyle": {"color": "#64748B"}, "data": [[1780, 100], [1860, 100]]},
                ],
            }
            exp_v3 = pd.DataFrame({"year": oj["years"], "obs_handloom_norm": oj["obs_norm"], "sim_ak0_norm": oj["sim_norm"], "no_change": oj["no_change"]})
            render_chart(opt_v3, exp_v3, f"cfg={primary['cfg_hash']}, seed={primary['seed']} | MAE 模拟={oj['mae_sim']:.3f} vs 无变化={oj['mae_no_change']:.3f}", "m2_val_handloom.csv", key="v3")

        with vc4:
            w0, w1, wb = df0["wage_A_k0"].to_numpy(float), df0["wage_A_k1"].to_numpy(float), df0["wage_B_k0"].to_numpy(float)
            e1 = df0["emp_A_k1"].to_numpy(float)
            ref = np.where(e1 >= 5, w1, wb)
            wr_s = np.where((e0 >= 5) & (ref > 0), w0 / ref, np.nan)
            p_ser = df0["productivity_A"].to_numpy(float)
            p_mult = p_ser / max(float(p_ser[(sim_y >= 1790) & (sim_y <= 1810)].mean()), 1e-9)
            opt_v4 = {
                "title": {"text": "相对工资分化与劳动生产率跃升", "left": 10, "top": 8, "textStyle": {"fontSize": 14}},
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 34, "left": 10, "type": "scroll", "itemWidth": 14, "textStyle": {"fontSize": 11}},
                "grid": {"left": 46, "right": 48, "top": 88, "bottom": 44},
                "xAxis": {"type": "value", "min": 1780, "max": 1862, "name": "年份", "nameLocation": "middle", "nameGap": 25},
                "yAxis": [
                    {"type": "value", "name": "工资比", "nameGap": 12, "min": 0, "max": 1.3},
                    {"type": "value", "name": "生产率×", "nameGap": 12, "min": 0},
                ],
                "series": [
                    {"name": "模拟相对工资", "type": "line", "showSymbol": False, "itemStyle": {"color": "#0891B2"},
                     "lineStyle": {"width": 2.0}, "data": _xy(sim_y[::3], wr_s[::3])},
                    {"name": "历史工资比(Wood)", "type": "scatter", "symbolSize": 8, "itemStyle": {"color": "#DC2626"},
                     "data": _xy(wg["years"], wg["obs_ratio"])},
                    {"name": "模拟生产率倍数", "type": "line", "yAxisIndex": 1, "showSymbol": False, "lineStyle": {"type": "dashed", "width": 1.8},
                     "itemStyle": {"color": "#EA580C"}, "data": _xy(sim_y[::3], p_mult[::3])},
                    {"name": "历史生产率(Baines)", "type": "scatter", "yAxisIndex": 1, "symbol": "triangle", "symbolSize": 10,
                     "itemStyle": {"color": "#EA580C"}, "data": _xy(pr["years"], pr["obs_mult"])},
                ],
            }
            exp_v4 = pd.DataFrame({"year": wg["years"], "obs_wage_ratio": wg["obs_ratio"], "sim_wage_ratio": wg["sim_ratio"]})
            render_chart(opt_v4, exp_v4, f"cfg={primary['cfg_hash']}, seed={primary['seed']} | 期末生产率 {pr['end_mult']:.1f}×, A 价格降幅 {pr['price_A_drop_pct']:.1f}%", "m2_val_wage_prod.csv", key="v4")

        with st.expander("📚 历史数据来源清单与原始表（缺失值显式标空，未插值编造）", expanded=False):
            st.markdown("**参考文献清单 (`manifest.yaml`)**")
            src_rows = [{"来源ID": k, "文献引用": v["citation"], "用途": v["used_for"]} for k, v in manifest["sources"].items()]
            st.dataframe(pd.DataFrame(src_rows), use_container_width=True, hide_index=True)
            st.markdown("**`weaving_adoption.csv`**")
            st.dataframe(adopt_df, use_container_width=True, hide_index=True)
            st.markdown("**`wages_and_productivity.csv`**")
            st.dataframe(wages_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- TAB 5: Individual & Region Snapshot
with tabs[5]:
    st.subheader("🧬 真实人类行为拟合评分卡（8 项实证微观定律对照）")
    if "mpc_q1" in df0.columns:
        mr = evaluate_micro_realism(df0)
        if mr["all_passed"]:
            st.success(
                f"✅ 全部 {mr['passed_count']} / {mr['total_count']} 项真实人类微观行为定律通过！"
                f"综合拟真度：**{mr['composite_score']:.1f} / 100** (cfg={primary['cfg_hash']}, seed={primary['seed']})"
            )
        else:
            st.warning(
                f"⚠️ 通过 {mr['passed_count']} / {mr['total_count']} 项实证定律，"
                f"综合拟真度：**{mr['composite_score']:.1f} / 100**"
            )
        mr_df = pd.DataFrame([
            {
                "真实人类行为定律": d["name"],
                "沙盘模拟表现": d["sim_display"],
                "实证文献目标区间": d["target_display"],
                "文献来源": d["source"],
                "得分": d["score"],
                "判定": "✅" if d["passed"] else "❌",
            }
            for d in mr["dimensions"]
        ])
        st.dataframe(mr_df, use_container_width=True, hide_index=True)
        short_labels = {
            "mpc_wealth_gradient": "MPC 财富梯度",
            "precautionary_saving": "焦虑预防性储蓄",
            "age_mobility_ratio": "年龄转行梯度",
            "unemployment_duration_dependence": "失业时长瘢痕",
            "social_network_referral_share": "社交内推占比",
            "peer_relative_deprivation": "同辈相对剥夺",
            "tenure_status_quo_inertia": "工龄现状偏差",
            "displaced_worker_scarring": "裁员瘢痕与再就业",
        }
        opt_mr = {
            "title": {"text": f"8 维个体拟真度总览 ({mr['composite_score']:.1f}/100)", "left": 10, "top": 6, "textStyle": {"fontSize": 13.5}},
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 124, "right": 32, "top": 44, "bottom": 28},
            "xAxis": {"type": "value", "min": 0, "max": 100, "name": "分"},
            "yAxis": {"type": "category", "data": [short_labels.get(d["key"], d["key"]) for d in reversed(mr["dimensions"])], "axisLabel": {"fontSize": 11}},
            "series": [{
                "name": "拟真分",
                "type": "bar",
                "barWidth": 15,
                "data": [
                    {"value": d["score"], "itemStyle": {"color": "#059669" if d["passed"] else "#EA580C"}}
                    for d in reversed(mr["dimensions"])
                ],
            }],
        }
        render_chart(opt_mr, mr_df, f"v0.4 实证微观基准 | cfg={primary['cfg_hash']}, seed={primary['seed']}", "v04_micro_realism.csv", height=290, key="mr_bar")
    else:
        st.info("当前加载的旧版 DuckDB 记录缺少 v0.4 微观遥测列，点击左侧「▶ 运行基线」或顶部场景按钮即可生成完整 8 维人类真实度评分。")

    st.divider()
    st.subheader("时间轴快照：查看个体感知、生命周期画像与地区分化")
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

# ---------------------------------------------------------------- TAB 6: Ledger & Determinism
with tabs[6]:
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

# ---------------------------------------------------------------- TAB 7: Automated Tests & Audit
with tabs[7]:
    st.subheader("自动化验收测试（pytest）")
    if st.button("🧪 运行全量 pytest 套件", type="primary"):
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

# ---------------------------------------------------------------- TAB 8: DuckDB & Config
with tabs[8]:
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
