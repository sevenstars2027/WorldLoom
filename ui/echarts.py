"""Offline ECharts 5 renderer for Streamlit with CSV export and run-metadata footer."""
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
    df_export: pd.DataFrame,
    meta_text: str,
    csv_name: str,
    height: int = 370,
    key: str | None = None,
) -> None:
    """Render an interactive ECharts chart with metadata footer and CSV download."""
    dom_id = f"ec_{uuid.uuid4().hex[:10]}"
    opt = {
        "animation": False,
        "backgroundColor": "#FFFFFF",
        "toolbox": {
            "right": 14,
            "top": 6,
            "feature": {
                "saveAsImage": {"title": "保存图片", "pixelRatio": 2},
                "dataZoom": {"title": {"zoom": "框选缩放", "back": "还原缩放"}},
                "restore": {"title": "重置"},
            },
        },
        **option,
    }
    opt_json = json.dumps(opt, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8" />
<style>
  html, body {{ margin: 0; padding: 0; background: #fff; font-family: "Microsoft YaHei", system-ui, sans-serif; }}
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
        st.iframe(html, height=height + 6)
    else:
        components.html(html, height=height + 6, scrolling=False)
    c1, c2 = st.columns([3, 1.4])
    with c1:
        st.caption(meta_text)
    with c2:
        st.download_button(
            "⬇ 导出 CSV",
            data=df_export.to_csv(index=False).encode("utf-8-sig"),
            file_name=csv_name,
            mime="text/csv",
            key=key or f"dl_{csv_name}_{dom_id}",
            width="stretch",
        )
