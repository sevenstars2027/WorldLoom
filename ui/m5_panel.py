"""Tab 4: Plain-Chinese M5 Future AI Projection (2023-2040), Bifurcation & Anti-Overfitting Observatory."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

TIER_META = [
    ("off", "常规进步 (无自进化)", "#64748B"),
    ("weak", "较慢自进化", "#2563EB"),
    ("medium", "中速自进化", "#D97706"),
    ("strong", "高速自进化", "#DC2626"),
]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _build_fan_option(
    title: str,
    y_name: str,
    years: list[float],
    fan_bands: dict,
    metric_key: str,
    scale: float = 1.0,
    y_min: float | None = None,
    y_max: float | None = None,
    ref_lines: list[tuple[float, str, str]] | None = None,
) -> tuple[dict, pd.DataFrame]:
    series = []
    exp_cols: dict[str, list] = {"year": years}
    for tk, lbl, col in TIER_META:
        b = fan_bands[tk][metric_key]
        p10 = [round(v * scale, 3) for v in b["p10"]]
        p50 = [round(v * scale, 3) for v in b["p50"]]
        p90 = [round(v * scale, 3) for v in b["p90"]]
        band_span = [round(hi - lo, 3) for lo, hi in zip(p10, p90)]
        exp_cols[f"{tk}_低位"] = p10
        exp_cols[f"{tk}_中位"] = p50
        exp_cols[f"{tk}_高位"] = p90
        series.append({
            "name": f"{lbl}·底线",
            "type": "line",
            "stack": f"band_{tk}",
            "silent": True,
            "showSymbol": False,
            "lineStyle": {"opacity": 0},
            "areaStyle": {"opacity": 0},
            "tooltip": {"show": False},
            "data": p10,
        })
        series.append({
            "name": f"{lbl}·可能范围",
            "type": "line",
            "stack": f"band_{tk}",
            "silent": True,
            "showSymbol": False,
            "lineStyle": {"opacity": 0},
            "areaStyle": {"color": _rgba(col, 0.13)},
            "tooltip": {"show": False},
            "data": band_span,
        })
        med_item: dict = {
            "name": lbl,
            "type": "line",
            "showSymbol": False,
            "lineStyle": {"width": 2.5, "color": col},
            "itemStyle": {"color": col},
            "data": p50,
        }
        if ref_lines and tk == "strong":
            med_item["markLine"] = {
                "symbol": "none",
                "silent": True,
                "label": {"formatter": "{b}", "fontSize": 10},
                "data": [
                    {"yAxis": yv, "name": nl, "lineStyle": {"color": lc, "type": "dashed", "width": 1.2}}
                    for yv, nl, lc in ref_lines
                ],
            }
        series.append(med_item)

    y_axis: dict = {"type": "value", "name": y_name, "nameGap": 12}
    if y_min is not None:
        y_axis["min"] = y_min
    if y_max is not None:
        y_axis["max"] = y_max

    legend_names = [lbl for _, lbl, _ in TIER_META]
    opt = {
        "title": {"text": title, "left": 10, "top": 8, "textStyle": {"fontSize": 13.5}},
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 34, "left": 10, "data": legend_names, "textStyle": {"fontSize": 11}},
        "grid": {"left": 50, "right": 28, "top": 94, "bottom": 44},
        "xAxis": {"type": "category", "data": [f"{y:.1f}" for y in years], "name": "年份", "nameLocation": "middle", "nameGap": 25},
        "yAxis": y_axis,
        "series": series,
    }
    return opt, pd.DataFrame(exp_cols)


def render_m5_tab(render_chart_fn, runs_dir: Path, root_dir: Path) -> None:
    sum_p = runs_dir / "m5_summary.json"
    db_p = runs_dir / "m5_branches_4000.duckdb"
    if not sum_p.exists():
        st.warning("未找到 4,000 次推演结果文件，请先运行 `python -m eval.m5_monte_carlo`。")
        return

    res = json.loads(sum_p.read_text(encoding="utf-8"))
    meta = res["meta"]
    ts = res["tier_summaries"]
    va = res["variance_audit"]
    peak_u_va = next((x for x in va if x["outcome"] == "peak_g_u"), va[0])

    st.subheader("🔮 未来推演：如果 AI 持续进化到 2040 年，世界会走向哪里？")
    st.markdown(
        f"我们把未来分成 **4 种 AI 进化速度**（从“常规进步”到“高速自我进化”），每种速度各推演 **1,000 遍**（共 **{meta['total_global_runs']:,} 遍**）。"
        f"为了确保结论**绝不是硬凑参数得出的**，每一遍推演都故意把模型内部参数随机乱抖 **±15%**，只留下真正扛得住考验的规律。"
    )

    # Top 4 plain-Chinese KPIs
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("未来情景总推演", f"{meta['total_global_runs']:,} 遍", delta="4 种 AI 速度 × 各 1,000 遍", delta_color="off")
    m2.metric("2040 全球 AI 普及率", f"{ts[0]['end_adopt_p50_pct']:.0f}% → {ts[-1]['end_adopt_p50_pct']:.0f}%", delta="常规进步 → 高速自进化", delta_color="off")
    m3.metric("出现高失业冲击的概率", f"{ts[0]['regime_severe_pct']:.1f}% → {ts[-1]['regime_severe_pct']:.1f}%", delta="取决于现实条件（非必然）", delta_color="off")
    m4.metric("防凑参数体检", f"{peak_u_va['assumptions_share_pct']:.1f}% 看未来趋势", delta=f"参数乱抖仅影响 {peak_u_va['calibrated_jitter_share_pct']:.1f}%", delta_color="off")

    # Section 1: Plain-Chinese Fan Charts
    st.markdown("#### 📈 1. 四种 AI 进化速度下的未来走势（实线 = 最典型情况，阴影 = 80% 可能范围）")
    fc_l, fc_r = st.columns(2)
    with fc_l:
        left_choice = st.selectbox(
            "选择左侧想看的指标",
            [("g_adopt", "全球多少企业在用 AI (%)", 100.0, 0, 100),
             ("g_out", "全球经济总产出增长 (2022年=1.0)", 1.0, 0.95, 1.90),
             ("ae_em_gap", "发达国家领先发展中国家的差距 (百分点)", 100.0, 0, 15)],
            format_func=lambda x: x[1],
            key="m5_fan_l",
        )
        opt_l, df_l = _build_fan_option(
            left_choice[1],
            "%" if "%" in left_choice[1] else "倍数/点",
            res["sample_years"],
            res["fan_bands"],
            left_choice[0],
            scale=left_choice[2],
            y_min=left_choice[3],
            y_max=left_choice[4],
        )
        render_chart_fn(opt_l, df_l, f"基于冻结版本 {meta['frozen_tag']} · 共 4,000 次推演", f"m5_{left_choice[0]}.csv", height=340, key="m5_c1")

    with fc_r:
        right_choice = st.selectbox(
            "选择右侧想看的指标（就业与情绪）",
            [("g_u", "全球平均失业率 (%)", 100.0, 0, 14, [(7.5, "阵痛线 7.5%", "#D97706"), (11.5, "高危线 11.5%", "#DC2626")]),
             ("usa_u", "美国失业率 (%)", 100.0, 0, 16, [(7.5, "阵痛线 7.5%", "#D97706"), (14.0, "高危线 14%", "#DC2626")]),
             ("g_anx", "打工人平均焦虑度 (0~1)", 1.0, 0.10, 0.55, [(0.35, "恐慌警戒 0.35", "#DC2626")])],
            format_func=lambda x: x[1],
            key="m5_fan_r",
        )
        opt_r, df_r = _build_fan_option(
            right_choice[1],
            "%" if "%" in right_choice[1] else "指数",
            res["sample_years"],
            res["fan_bands"],
            right_choice[0],
            scale=right_choice[2],
            y_min=right_choice[3],
            y_max=right_choice[4],
            ref_lines=right_choice[5],
        )
        render_chart_fn(opt_r, df_r, f"基于冻结版本 {meta['frozen_tag']} · 已同步随机乱抖内部参数 ±15%", f"m5_{right_choice[0]}.csv", height=340, key="m5_c2")

    # Section 2: Three Destiny Paths + Anti-Overfitting Proof
    st.divider()
    st.markdown("#### 🔀 2. 未来会分叉成哪 3 种结局？结论有没有被内部参数带偏？")
    b_l, b_r = st.columns(2)
    tier_short = {"off": "常规进步", "weak": "较慢进化", "medium": "中速进化", "strong": "高速进化"}
    with b_l:
        opt_reg = {
            "title": {"text": "每种速度下，3 种未来结局的概率", "left": 10, "top": 8, "textStyle": {"fontSize": 13}},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "legend": {"top": 34, "left": 10, "textStyle": {"fontSize": 11}},
            "grid": {"left": 50, "right": 20, "top": 92, "bottom": 36},
            "xAxis": {"type": "category", "data": [tier_short.get(r["tier"], r["label_zh"]) for r in ts]},
            "yAxis": {"type": "value", "name": "占比(%)", "nameGap": 12, "max": 100},
            "series": [
                {"name": "平稳变富", "type": "bar", "stack": "reg", "itemStyle": {"color": "#059669"}, "data": [r["regime_smooth_pct"] for r in ts]},
                {"name": "就业阵痛", "type": "bar", "stack": "reg", "itemStyle": {"color": "#F59E0B"}, "data": [r["regime_transition_pct"] for r in ts]},
                {"name": "剧烈冲击", "type": "bar", "stack": "reg", "itemStyle": {"color": "#DC2626"}, "data": [r["regime_severe_pct"] for r in ts]},
            ],
        }
        render_chart_fn(opt_reg, pd.DataFrame(ts), "绿=低失业大增产 | 黄=失业曾达7.5~11.5% | 红=失业超11.5%", "m5_regimes.csv", height=320, key="m5_c3")

    plain_va_labels = {
        "peak_g_u": "全球最高失业率",
        "peak_usa_u": "美国最高失业率",
        "end_g_out": "2040 全球总产出",
        "end_g_adopt": "2040 AI 普及率",
        "peak_anx": "国民焦虑峰值",
        "end_ae_em_gap": "发达-新兴差距",
    }
    with b_r:
        opt_va = {
            "title": {"text": "防凑参数证明：未来趋势 vs 内部参数乱抖", "left": 10, "top": 8, "textStyle": {"fontSize": 13}},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "legend": {"top": 34, "left": 10, "textStyle": {"fontSize": 11}},
            "grid": {"left": 118, "right": 20, "top": 78, "bottom": 42},
            "xAxis": {"type": "value", "name": "影响力占比 (%)", "nameLocation": "middle", "nameGap": 24, "max": 100},
            "yAxis": {"type": "category", "data": [plain_va_labels.get(r["outcome"], r["label_zh"]) for r in va]},
            "series": [
                {"name": "未来真实条件决定", "type": "bar", "stack": "va", "itemStyle": {"color": "#2563EB"}, "data": [r["assumptions_share_pct"] for r in va]},
                {"name": "内部参数乱抖±15%", "type": "bar", "stack": "va", "itemStyle": {"color": "#94A3B8"}, "data": [r["calibrated_jitter_share_pct"] for r in va]},
            ],
        }
        render_chart_fn(opt_va, pd.DataFrame(va), "蓝条越长说明结论越真实可靠，绝非硬调参数凑出来的巧合", "m5_anti_overfit.csv", height=320, key="m5_c4")

    # Section 3: Plain-Chinese "Almost Certain" vs "Depends on Reality"
    st.divider()
    st.markdown("#### 📌 3. 哪些事几乎必然发生？哪些事还取决于现实选择？")
    certain = [r for r in res["trends_table"] if not r["depends_on_assumption"]]
    uncertain = [r for r in res["trends_table"] if r["depends_on_assumption"]]
    cl, cr = st.columns(2)
    with cl:
        st.markdown("**✅ 几乎必然发生（超过 80% 的推演里都会出现）**")
        for r in certain:
            st.markdown(f"- **{r['proposition_zh']}**（全部 4,000 遍中出现 **`{r['overall_pct']:.0f}%`**）")
    with cr:
        st.markdown("**⚠️ 还不确定 · 取决于现实假设（绝不能当成必然预言）**")
        for r in uncertain:
            st.markdown(
                f"- **{r['proposition_zh']}** — 常规进步 `{r['off_pct']:.0f}%` → 高速进化 **`{r['strong_pct']:.0f}%`**"
            )

    # Section 4: Top Real-World Warning Signals (Plain Chinese!)
    st.divider()
    st.markdown("#### 🧭 4. 现实世界该盯紧哪几个关键开关？（防失业冲击的预警表）")
    st.caption("以下危险警戒线先用前 2,000 遍推演算出，再用完全没见过的后 2,000 遍推演复核验证，确认真实有效。")
    plain_var_names = {
        "demand_elast_scale": ("降价后大家愿不愿意多消费", "越愿意多消费，就业越稳"),
        "retrain_rate": ("失业后转行学新技能有多快", "转行越快，高失业风险越低"),
        "self_iter": ("AI 自己升级下一代的速度", "一旦越过门槛，冲击风险迅速上升"),
        "reinstatement_rate": ("社会长出新好工作的速度", "新岗位越多，越容易平稳过渡"),
        "auto_feasible_share": ("AI 真正能替代多少工作量", "替代上限越高，短期冲击越大"),
    }
    bp_rows = []
    for r in res["bifurcation_panel"][:5]:
        nm, why = plain_var_names.get(r["var"], (r["name_zh"], r["direction_zh"]))
        # Express risk ratio plainly
        lo_p, hi_p = r["severe_prob_below_oos_pct"], r["severe_prob_above_oos_pct"]
        if r["spearman_peak_u"] < 0:
            risk_txt = f"跌破警戒线时，剧烈失业风险从 {hi_p:.1f}% 飙升至 {lo_p:.1f}%"
        else:
            risk_txt = f"超过警戒线时，剧烈失业风险从 {lo_p:.1f}% 升至 {hi_p:.1f}%"
        bp_rows.append({
            "关键决定因素": nm,
            "怎么影响未来": why,
            "复核后的风险变化": risk_txt,
            "现实中看什么新闻/统计数据": r["real_world_indicator"],
        })
    st.dataframe(pd.DataFrame(bp_rows), width="stretch", hide_index=True)

    # Section 5: 1-Click Replay into 3D Earth + Micro-Town Warning
    st.divider()
    mc_l, mc_r = st.columns([1.15, 1.0])
    with mc_l:
        st.markdown("#### 🌍 5. 挑一种未来，直接放进 3D 地球看演进")
        st.caption("选好一种未来情景并点击按钮，再切到「🌍 2. 全球 3D 沙盘」就能亲眼看它从 2023 年演进到 2040 年。")
        pick_t = st.selectbox(
            "选择 AI 进化速度",
            [x[0] for x in TIER_META],
            index=3,
            format_func=lambda k: dict((a, b) for a, b, _ in TIER_META)[k],
            key="m5_rep_t",
        )
        q_map = {"p10_calm": "偏乐观（平稳变富版）", "p50_median": "最典型（居中基准版）", "p90_stress": "偏严峻（高冲击压力版）"}
        pick_q = st.selectbox("选择具体走势", list(q_map.keys()), index=2, format_func=lambda k: q_map[k], key="m5_rep_q")
        rep = res["representative_branches"][pick_t][pick_q]
        st.info(
            f"**选中的未来预览**：全球最高失业率 **`{rep['peak_g_u_pct']:.1f}%`**（美国 **`{rep['peak_usa_u_pct']:.1f}%`**）· "
            f"2040 年 AI 普及率 **`{rep['end_g_adopt_pct']:.0f}%`** · 全球总产出 **`{rep['end_g_out']:.2f} 倍`**"
        )
        if st.button("🚀 载入这个未来到「🌍 2. 全球 3D 沙盘」", type="primary", width="stretch", key="m5_replay_btn"):
            st.session_state["m5_replay_branch"] = rep
            st.rerun()
        cur_rep = st.session_state.get("m5_replay_branch")
        if cur_rep is not None and cur_rep.get("seed") == rep["seed"]:
            st.success("✅ 已装填完毕！现在点击顶部「🌍 2. 全球 3D 沙盘」即可观看这个未来从 2023 到 2040 的 3D 地球实景！")

    with mc_r:
        st.markdown("#### 🏘 局部提醒：全球平均平稳 ≠ 每个行业都轻松")
        st.caption("把放大镜对准最受 AI 冲击的单个白领行业小镇（另外跑了 64 遍 2,400 人的完整微观沙盘），结果如下：")
        ms_df = pd.DataFrame([
            {
                "AI 进化速度": tier_short.get(r["tier"], r["label_zh"]),
                "该行业最高失业": f"{r['peak_unemp_p50_pct']:.0f}%",
                "贫富差距峰值": r["peak_gini_p50"],
                "员工焦虑峰值": r["peak_anx_p50"],
                "怕失业而存钱": f"{r['prec_saving_gt0_pct']:.0f}% 出现",
            }
            for r in res["micro_cross_scale"]
        ])
        st.dataframe(ms_df, width="stretch", hide_index=True)

    # Collapsible raw data download for analysts/engineers
    if db_p.exists():
        with st.expander("💾 专家/数据分析师专区：查看与导出 4,000 遍原始推演明细表", expanded=False):
            con = duckdb.connect(str(db_p), read_only=True)
            try:
                df_all = con.execute("SELECT * FROM m5_global_branches").df()
            finally:
                con.close()
            st.dataframe(df_all.head(30), width="stretch", hide_index=True)
            st.download_button(
                "⬇ 下载全部 4,000 遍推演原始数据 (CSV)",
                data=df_all.to_csv(index=False).encode("utf-8-sig"),
                file_name="worldloom_m5_4000_branches.csv",
                mime="text/csv",
            )
