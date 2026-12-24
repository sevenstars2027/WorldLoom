"""Offline ECharts 5 renderer for Streamlit — pure minimal canvas with optional subtle CSV export."""
from __future__ import annotations

import json
import uuid
from functools import lru_cache
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ASSET = Path(__file__).resolve().parent / "assets" / "echarts.min.js"


@lru_cache(maxsize=1)
def _echarts_js() -> str:
    return ASSET.read_text(encoding="utf-8")


def render_chart(
    option: dict,
    df_export: pd.DataFrame | None = None,
    meta_text: str = "",
    csv_name: str = "chart.csv",
    height: int = 360,
    key: str | None = None,
    show_footer: bool = False,
) -> None:
    """Render a clean interactive ECharts 5 chart without visual clutter."""
    dom_id = f"ec_{uuid.uuid4().hex[:10]}"
    opt = {
        "animation": False,
        "backgroundColor": "#FFFFFF",
        "toolbox": {
            "right": 14,
            "top": 6,
            "feature": {
                "saveAsImage": {"title": "保存图片", "pixelRatio": 2},
                "restore": {"title": "重置"},
            },
        },
        **option,
    }
    opt_json = json.dumps(opt, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8" />
<style>
  html, body {{ margin: 0; padding: 0; overflow: hidden; background: #fff; font-family: "Microsoft YaHei", system-ui, sans-serif; }}
  #{dom_id} {{ width: 100%; height: {height}px; }}
</style></head>
<body>
<div id="{dom_id}"></div>
<script>{_echarts_js()}</script>
<script>
  const el = document.getElementById("{dom_id}");
  const chart = echarts.init(el);
  chart.setOption({opt_json});
  new ResizeObserver(() => chart.resize()).observe(el);
</script>
</body></html>"""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height + 4)
    else:
        components.html(html, height=height + 4, scrolling=False)
    if show_footer and df_export is not None:
        c1, c2 = st.columns([4, 1])
        with c1:
            if meta_text:
                st.caption(meta_text)
        with c2:
            st.download_button(
                "⬇ CSV",
                data=df_export.to_csv(index=False).encode("utf-8-sig"),
                file_name=csv_name,
                mime="text/csv",
                key=key or f"dl_{csv_name}_{dom_id}",
                width="stretch",
            )
