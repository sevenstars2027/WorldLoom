"""Tab 3: Pure Visual 2040 AI Projection Panel (4,000 branches)."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

TIER_META = [
    ("off", "常规进步", "#64748B"),
    ("weak", "较慢进化", "#2563EB"),
    ("medium", "中速进化", "#D97706"),
    ("strong", "高速进化", "#DC2626"),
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
        exp_cols[f"{tk}_p10"] = p10
        exp_cols[f"{tk}_p50"] = p50
        exp_cols[f"{tk}_p90"] = p90
        series.append({
            "name": f"{lbl}_lo",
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
            "name": f"{lbl}_span",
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
            "lineStyle": {"width": 2.4, "color": col},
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
        "grid": {"left": 50, "right": 48, "top": 94, "bottom": 42},
        "xAxis": {"type": "category", "data": [f"{y:.1f}" for y in years]},
        "yAxis": y_axis,
        "series": series,
    }
    return opt, pd.DataFrame(exp_cols)


def render_m5_tab(render_chart_fn, runs_dir: Path, root_dir: Path) -> None:
    sum_p = runs_dir / "m5_summary.json"
    db_p = runs_dir / "m5_branches_4000.duckdb"
    if not sum_p.exists():
        st.warning("未找到 2040 推演数据文件。")
        return

    res = json.loads(sum_p.read_text(encoding="utf-8"))
    meta = res["meta"]
    ts = res["tier_summaries"]
    va = res["variance_audit"]
    peak_u_va = next((x for x in va if x["outcome"] == "peak_g_u"), va[0])

    # 4 crisp headline metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("推演总量", f"{meta['total_global_runs']:,} 遍")
    m2.metric("2040 全球 AI 普及", f"{ts[0]['end_adopt_p50_pct']:.0f}% → {ts[-1]['end_adopt_p50_pct']:.0f}%")
    m3.metric("高失业冲击概率", f"{ts[0]['regime_severe_pct']:.1f}% → {ts[-1]['regime_severe_pct']:.1f}%")
    m4.metric("趋势主导度", f"{peak_u_va['assumptions_share_pct']:.1f}%")

    # Row 1: Two clean fan charts
    fc_l, fc_r = st.columns(2)
    with fc_l:
        left_choice = st.selectbox(
            "左图指标",
            [("g_adopt", "全球 AI 普及率 (%)", 100.0, 0, 100),
             ("g_out", "全球总产出 (2022=1.0)", 1.0, 0.95, 1.90),
             ("ae_em_gap", "发达-新兴差距 (百分点)", 100.0, 0, 15)],
            format_func=lambda x: x[1],
            label_visibility="collapsed",
            key="m5_fan_l",
        )
        opt_l, df_l = _build_fan_option(
            left_choice[1],
            "%" if "%" in left_choice[1] else "倍数",
            res["sample_years"],
            res["fan_bands"],
            left_choice[0],
            scale=left_choice[2],
            y_min=left_choice[3],
            y_max=left_choice[4],
        )
        render_chart_fn(opt_l, df_l, "", f"m5_{left_choice[0]}.csv", height=340, key="m5_c1")

    with fc_r:
        right_choice = st.selectbox(
            "右图指标",
            [("g_u", "全球失业率 (%)", 100.0, 0, 14, [(7.5, "7.5%", "#D97706"), (11.5, "11.5%", "#DC2626")]),
             ("usa_u", "美国失业率 (%)", 100.0, 0, 16, [(7.5, "7.5%", "#D97706"), (14.0, "14%", "#DC2626")]),
             ("g_anx", "平均焦虑度 (0~1)", 1.0, 0.10, 0.55, [(0.35, "0.35", "#DC2626")])],
            format_func=lambda x: x[1],
            label_visibility="collapsed",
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
        render_chart_fn(opt_r, df_r, "", f"m5_{right_choice[0]}.csv", height=340, key="m5_c2")

    # Row 2: Outcome mix + Stability chart
    b_l, b_r = st.columns(2)
    tier_short = {"off": "常规进步", "weak": "较慢进化", "medium": "中速进化", "strong": "高速进化"}
    with b_l:
        opt_reg = {
            "title": {"text": "三种结局占比 (%)", "left": 10, "top": 8, "textStyle": {"fontSize": 13.5}},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "legend": {"top": 34, "left": 10, "textStyle": {"fontSize": 11}},
            "grid": {"left": 50, "right": 20, "top": 92, "bottom": 34},
            "xAxis": {"type": "category", "data": [tier_short.get(r["tier"], r["tier"]) for r in ts]},
            "yAxis": {"type": "value", "name": "%", "nameGap": 12, "max": 100},
            "series": [
                {"name": "平稳变富", "type": "bar", "stack": "reg", "itemStyle": {"color": "#059669"}, "data": [r["regime_smooth_pct"] for r in ts]},
                {"name": "就业阵痛", "type": "bar", "stack": "reg", "itemStyle": {"color": "#F59E0B"}, "data": [r["regime_transition_pct"] for r in ts]},
                {"name": "剧烈冲击", "type": "bar", "stack": "reg", "itemStyle": {"color": "#DC2626"}, "data": [r["regime_severe_pct"] for r in ts]},
            ],
        }
        render_chart_fn(opt_reg, pd.DataFrame(ts), "", "m5_regimes.csv", height=310, key="m5_c3")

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
            "title": {"text": "未来趋势 vs 参数扰动 (±15%)", "left": 10, "top": 8, "textStyle": {"fontSize": 13.5}},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "legend": {"top": 34, "left": 10, "textStyle": {"fontSize": 11}},
            "grid": {"left": 116, "right": 20, "top": 88, "bottom": 36},
            "xAxis": {"type": "value", "max": 100},
            "yAxis": {"type": "category", "data": [plain_va_labels.get(r["outcome"], r["outcome"]) for r in va]},
            "series": [
                {"name": "未来趋势主导", "type": "bar", "stack": "va", "itemStyle": {"color": "#2563EB"}, "data": [r["assumptions_share_pct"] for r in va]},
                {"name": "内部参数扰动", "type": "bar", "stack": "va", "itemStyle": {"color": "#CBD5E1"}, "data": [r["calibrated_jitter_share_pct"] for r in va]},
            ],
        }
        render_chart_fn(opt_va, pd.DataFrame(va), "", "m5_anti_overfit.csv", height=310, key="m5_c4")

    # Row 3: Compact 1-bar 3D Earth Replay Launcher
    st.divider()
    rc1, rc2, rc3, rc4 = st.columns([1.1, 1.1, 1.5, 1.1])
    with rc1:
        pick_t = st.selectbox(
            "AI 速度",
            [x[0] for x in TIER_META],
            index=3,
            format_func=lambda k: dict((a, b) for a, b, _ in TIER_META)[k],
            key="m5_rep_t",
        )
    with rc2:
        q_map = {"p10_calm": "偏平稳", "p50_median": "中位数", "p90_stress": "高冲击"}
        pick_q = st.selectbox("情景档位", list(q_map.keys()), index=2, format_func=lambda k: q_map[k], key="m5_rep_q")
    rep = res["representative_branches"][pick_t][pick_q]
    with rc3:
        st.metric(
            "选中情景预览",
            f"失业 {rep['peak_g_u_pct']:.1f}% · 产出 {rep['end_g_out']:.2f}×",
            delta=f"2040 普及 {rep['end_g_adopt_pct']:.0f}%",
            delta_color="off",
        )
    with rc4:
        st.write("")
        st.write("")
        if st.button("🌍 载入 3D 地球", type="primary", width="stretch", key="m5_replay_btn"):
            st.session_state["m5_replay_branch"] = rep
            st.rerun()

    cur_rep = st.session_state.get("m5_replay_branch")
    if cur_rep is not None and cur_rep.get("seed") == rep["seed"]:
        st.success("已载入，切换至「🌍 全球沙盘」查看 2023–2040 演进。")

    # Collapsible detail tables (zero wall of text on main canvas)
    with st.expander("📋 趋势分叉、关键因子与微观抽样明细", expanded=False):
        plain_var = {
            "demand_elast_scale": "降价刺激消费弹性",
            "retrain_rate": "转行培训速度",
            "self_iter": "AI 自我进化速度",
            "reinstatement_rate": "新岗位生成速度",
            "auto_feasible_share": "AI 可替代上限",
        }
        bp_df = pd.DataFrame([
            {
                "决定因子": plain_var.get(r["var"], r["name_zh"]),
                "相关性": round(r["spearman_peak_u"], 3),
                "低于阈值高危率": f"{r['severe_prob_below_oos_pct']:.1f}%",
                "高于阈值高危率": f"{r['severe_prob_above_oos_pct']:.1f}%",
                "现实观测指标": r["real_world_indicator"],
            }
            for r in res["bifurcation_panel"][:5]
        ])
        st.dataframe(bp_df, width="stretch", hide_index=True)

        ms_df = pd.DataFrame([
            {
                "AI 速度": tier_short.get(r["tier"], r["tier"]),
                "单一白领行业最高失业": f"{r['peak_unemp_p50_pct']:.0f}%",
                "收入差距峰值": r["peak_gini_p50"],
                "焦虑峰值": r["peak_anx_p50"],
                "恐慌存钱触发": f"{r['prec_saving_gt0_pct']:.0f}%",
            }
            for r in res["micro_cross_scale"]
        ])
        st.dataframe(ms_df, width="stretch", hide_index=True)

    if db_p.exists():
        with st.expander("💾 4,000 遍推演原始数据 (CSV)", expanded=False):
            con = duckdb.connect(str(db_p), read_only=True)
            try:
                df_all = con.execute("SELECT * FROM m5_global_branches").df()
            finally:
                con.close()
            st.dataframe(df_all.head(30), width="stretch", hide_index=True)
            st.download_button(
                "⬇ 下载全部 4,000 遍数据 (CSV)",
                data=df_all.to_csv(index=False).encode("utf-8-sig"),
                file_name="worldloom_m5_4000_branches.csv",
                mime="text/csv",
            )
