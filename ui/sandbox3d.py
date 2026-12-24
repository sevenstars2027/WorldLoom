"""Stylized-realistic Three.js WebGL 3D Living Micro-Town Sandbox renderer.

Consumes engine-agnostic `scene_frame` v1.0 bundles produced by `core/scene_protocol.py`.
Zero external CDN dependencies: loads local `ui/assets/three.min.js` and `OrbitControls.js`.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ASSETS_DIR = Path(__file__).resolve().parent / "assets"


@lru_cache(maxsize=1)
def _three_bundle() -> tuple[str, str]:
    three_js = (ASSETS_DIR / "three.min.js").read_text(encoding="utf-8")
    orbit_js = (ASSETS_DIR / "OrbitControls.js").read_text(encoding="utf-8")
    return three_js, orbit_js


def _era_theme(meta_name: str) -> dict:
    """Cosmetic-only visual theme selected in the UI layer (never touches core/)."""
    low = (meta_name or "").lower()
    if "drilldown_" in low or "ai_us_ict" in low:
        is_modern = any(k in low for k in ("ict", "fin", "mfg_h", "pub", "trd", "ai_"))
        return {
            "style": "tech" if is_modern else "agro",
            "title": f"全球节点下钻 · {meta_name.replace('drilldown_', '')} 3D 微观沙盘",
            "k0_label": "传统业务岗位 (A.k0)",
            "k1_label": "AI 赋能园区/企业 (A.k1)",
            "b0_label": "本国其余部门 (B.k0)",
        }
    if "it_" in low or "1970" in low:
        return {
            "style": "tech",
            "title": "现代信息产业谷 · 3D 实时沙盘",
            "k0_label": "传统办公部门 (A.k0)",
            "k1_label": "数字化/算力园区 (A.k1)",
            "b0_label": "消费与基础服务 (B.k0)",
        }
    if "tractor" in low or "1910" in low:
        return {
            "style": "agro",
            "title": "农业机械化小镇 · 3D 实时沙盘",
            "k0_label": "传统畜力农场 (A.k0)",
            "k1_label": "拖拉机机械化农场 (A.k1)",
            "b0_label": "城镇商业与制造 (B.k0)",
        }
    if "electr" in low or "1880" in low:
        return {
            "style": "elec",
            "title": "电气化工业城 · 3D 实时沙盘",
            "k0_label": "蒸汽主轴工厂 (A.k0)",
            "k1_label": "电力单元驱动厂 (A.k1)",
            "b0_label": "城市商业与基建 (B.k0)",
        }
    if "textile" in low or "1780" in low:
        return {
            "style": "mill",
            "title": "纺织工业革命小镇 · 3D 实时沙盘",
            "k0_label": "手工织布作坊 (A.k0)",
            "k1_label": "动力织布工厂 (A.k1)",
            "b0_label": "商业与城市部门 (B.k0)",
        }
    return {
        "style": "mill",
        "title": "宏观技术转型小镇 · 3D 实时沙盘",
        "k0_label": "传统技术厂 (A.k0)",
        "k1_label": "新技术工厂 (A.k1)",
        "b0_label": "其余经济部门 (B.k0)",
    }


def _pick_initial_frame(bundle: dict) -> int:
    """Pick an engaging transition frame where old workshops, ramp-up scaffolds & new mills coexist."""
    frames = bundle.get("frames", [])
    if not frames:
        return 0
    for idx, fr in enumerate(frames):
        if fr["kpi"].get("pen_cap", 0.0) >= 0.30:
            return idx
    return min(len(frames) - 1, len(frames) // 3)


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: #0f172a;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    user-select: none;
  }
  #stage { position: relative; width: 100%; height: 100%; overflow: hidden; border-radius: 12px; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  canvas:active { cursor: grabbing; }

  .glass {
    background: rgba(15, 23, 42, 0.76);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(148, 163, 184, 0.24);
    box-shadow: 0 10px 30px rgba(2, 6, 23, 0.42);
    color: #f8fafc;
  }

  /* Top unified responsive HUD container (prevents overlap at any width) */
  #hud-top {
    position: absolute; top: 10px; left: 10px; right: 10px; z-index: 20;
    display: flex; justify-content: space-between; align-items: flex-start; gap: 8px;
    pointer-events: none;
  }
  #hud-top-left {
    pointer-events: auto; flex: 1 1 auto; min-width: 0;
    border-radius: 12px; padding: 8px 11px; max-width: 560px;
  }
  .title-row { display: flex; align-items: baseline; gap: 8px; margin-bottom: 6px; flex-wrap: wrap; }
  .scene-title { font-size: 13px; font-weight: 700; letter-spacing: 0.2px; color: #f8fafc; }
  .year-pill {
    font-size: 13.5px; font-weight: 800; color: #38bdf8;
    background: rgba(56, 189, 248, 0.14); border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 1px 7px; border-radius: 999px; font-variant-numeric: tabular-nums;
  }
  .month-sub { font-size: 10.5px; color: #94a3b8; font-variant-numeric: tabular-nums; }
  .kpi-grid { display: flex; flex-wrap: wrap; gap: 5px; }
  .kpi-chip {
    background: rgba(30, 41, 59, 0.72); border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 7px; padding: 3px 6px; min-width: 58px;
  }
  .kpi-lbl { font-size: 9.5px; color: #94a3b8; line-height: 1.1; white-space: nowrap; }
  .kpi-val { font-size: 12px; font-weight: 700; color: #f1f5f9; font-variant-numeric: tabular-nums; margin-top: 1px; }
  .kpi-val.cyan { color: #38bdf8; }
  .kpi-val.amber { color: #fbbf24; }
  .kpi-val.red { color: #f87171; }
  .kpi-val.green { color: #34d399; }
  .kpi-val.purple { color: #c084fc; }

  /* Top-right Controls */
  #hud-top-right {
    pointer-events: auto; flex: 0 0 auto;
    display: flex; flex-direction: column; gap: 5px; align-items: flex-end;
  }
  .btn-group {
    display: flex; gap: 3px; padding: 3px; border-radius: 9px;
  }
  .hud-btn {
    border: 1px solid transparent; background: transparent; color: #cbd5e1;
    font-size: 11px; font-weight: 600; padding: 4px 7px; border-radius: 6px;
    cursor: pointer; transition: all 0.15s ease; white-space: nowrap;
  }
  .hud-btn:hover { background: rgba(148, 163, 184, 0.18); color: #ffffff; }
  .hud-btn.active {
    background: rgba(56, 189, 248, 0.24); color: #7dd3fc;
    border-color: rgba(56, 189, 248, 0.52);
  }
  .hud-btn.heat.active {
    background: rgba(249, 115, 22, 0.28); color: #fdba74;
    border-color: rgba(249, 115, 22, 0.6);
  }

  /* Floating 3D-projected district badges */
  #labels-layer {
    position: absolute; inset: 0; pointer-events: none; z-index: 10; overflow: hidden;
  }
  .pin-label {
    position: absolute; transform: translate(-50%, -100%);
    background: rgba(15, 23, 42, 0.72); border: 1px solid rgba(148, 163, 184, 0.3);
    border-radius: 8px; padding: 3px 7px; color: #f8fafc;
    font-size: 10.5px; line-height: 1.25; white-space: nowrap;
    box-shadow: 0 4px 12px rgba(0,0,0,0.35); transition: opacity 0.15s;
  }
  .pin-label strong { color: #7dd3fc; font-weight: 700; }
  .pin-label .pin-bank { color: #fbbf24; }
  .pin-label .pin-sub { color: #cbd5e1; font-size: 10px; }

  /* Right Inspector Card */
  #inspector {
    position: absolute; right: 12px; top: 104px; z-index: 25;
    width: 268px; border-radius: 12px; padding: 12px 14px;
    display: none;
  }
  #inspector.open { display: block; }
  .insp-head {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 8px; padding-bottom: 6px; border-bottom: 1px solid rgba(148, 163, 184, 0.2);
  }
  .insp-title { font-size: 13.5px; font-weight: 700; color: #f8fafc; }
  .insp-close {
    background: rgba(148, 163, 184, 0.16); border: none; color: #cbd5e1;
    width: 22px; height: 22px; border-radius: 6px; cursor: pointer; font-size: 12px;
  }
  .insp-close:hover { background: rgba(239, 68, 68, 0.35); color: #fff; }
  .insp-row {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11.5px; padding: 3.5px 0; border-bottom: 1px dashed rgba(148, 163, 184, 0.12);
  }
  .insp-k { color: #94a3b8; }
  .insp-v { color: #f1f5f9; font-weight: 600; font-variant-numeric: tabular-nums; }
  .bar-track {
    width: 100%; height: 6px; background: rgba(148, 163, 184, 0.2);
    border-radius: 999px; overflow: hidden; margin-top: 4px;
  }
  .bar-fill { height: 100%; border-radius: 999px; transition: width 0.2s; }
  .insp-hint { font-size: 10.5px; color: #94a3b8; margin-top: 8px; line-height: 1.35; }

  /* Bottom Time-Machine Dock */
  #hud-bottom {
    position: absolute; left: 12px; right: 12px; bottom: 12px; z-index: 20;
    border-radius: 12px; padding: 9px 14px;
    display: flex; flex-direction: column; gap: 7px;
  }
  .timeline-row { display: flex; align-items: center; gap: 10px; }
  #btn-play {
    background: #0284c7; color: #fff; border: none; border-radius: 8px;
    padding: 6px 12px; font-size: 12px; font-weight: 700; cursor: pointer;
    min-width: 72px; transition: background 0.15s;
  }
  #btn-play:hover { background: #0369a1; }
  #btn-speed {
    background: rgba(30, 41, 59, 0.9); color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.3); border-radius: 8px;
    padding: 5px 9px; font-size: 11.5px; font-weight: 700; cursor: pointer; min-width: 48px;
  }
  #scrubber {
    flex: 1; accent-color: #38bdf8; cursor: pointer; height: 6px;
  }
  .legend-row {
    display: flex; justify-content: space-between; align-items: center;
    flex-wrap: wrap; gap: 8px; font-size: 11px; color: #cbd5e1;
  }
  .legend-items { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .lg { display: inline-flex; align-items: center; gap: 5px; }
  .dot { width: 9px; height: 9px; border-radius: 3px; display: inline-block; }
  .meta-badge { font-size: 10.5px; color: #94a3b8; font-family: ui-monospace, SFMono-Regular, monospace; }

  #webgl-err {
    display: none; position: absolute; inset: 0; z-index: 99;
    background: #0f172a; color: #f8fafc; align-items: center; justify-content: center;
    text-align: center; padding: 24px;
  }
</style>
</head>
<body>
<div id="stage">
  <div id="labels-layer"></div>

  <div id="hud-top">
    <div id="hud-top-left" class="glass">
      <div class="title-row">
        <span class="scene-title" id="ui-title">WorldLoom 3D</span>
        <span class="year-pill" id="ui-year">0.0</span>
        <span class="month-sub" id="ui-month">M 1 / 1</span>
      </div>
      <div class="kpi-grid">
        <div class="kpi-chip"><div class="kpi-lbl">k1 渗透</div><div class="kpi-val cyan" id="k-pen">0.0%</div></div>
        <div class="kpi-chip"><div class="kpi-lbl">旧职 A.k0</div><div class="kpi-val amber" id="k-k0">0</div></div>
        <div class="kpi-chip"><div class="kpi-lbl">新职 A.k1</div><div class="kpi-val cyan" id="k-k1">0</div></div>
        <div class="kpi-chip"><div class="kpi-lbl">失业率</div><div class="kpi-val red" id="k-unemp">0.0%</div></div>
        <div class="kpi-chip"><div class="kpi-lbl">再培训</div><div class="kpi-val purple" id="k-train">0</div></div>
        <div class="kpi-chip"><div class="kpi-lbl">平均焦虑</div><div class="kpi-val amber" id="k-anx">0.00</div></div>
        <div class="kpi-chip"><div class="kpi-lbl">基尼</div><div class="kpi-val" id="k-gini">0.00</div></div>
        <div class="kpi-chip"><div class="kpi-lbl">守恒</div><div class="kpi-val green" id="k-res">0 ✓</div></div>
      </div>
    </div>

    <div id="hud-top-right">
      <div class="btn-group glass">
        <button class="hud-btn active" id="mode-occ" title="按职业与状态着色">👔 职业</button>
        <button class="hud-btn heat" id="mode-heat" title="按个体实时焦虑着色">🔥 热力</button>
        <button class="hud-btn active" id="btn-waves" title="开关地区舆论与信息传播光波">📡 舆论</button>
        <button class="hud-btn" id="btn-light" title="切换白昼 / 黄昏 / 夜景光照">☀ 白昼</button>
      </div>
      <div class="btn-group glass">
        <button class="hud-btn active" id="cam-over">🌍 全景</button>
        <button class="hud-btn" id="cam-d0">🏭 0区</button>
        <button class="hud-btn" id="cam-bank">🏛 央行</button>
        <button class="hud-btn" id="cam-tour">🎥 巡航</button>
      </div>
    </div>
  </div>

  <div id="inspector" class="glass">
    <div class="insp-head">
      <span class="insp-title" id="insp-title">实体检视</span>
      <button class="insp-close" id="insp-close">✕</button>
    </div>
    <div id="insp-body"></div>
  </div>

  <div id="hud-bottom" class="glass">
    <div class="timeline-row">
      <button id="btn-play">⏸ 暂停</button>
      <button id="btn-speed">1×</button>
      <input type="range" id="scrubber" min="0" max="1" value="0" step="1" />
    </div>
    <div class="legend-row">
      <div class="legend-items" id="ui-legend"></div>
      <div class="meta-badge" id="ui-meta">scene_frame v1.0</div>
    </div>
  </div>

  <div id="webgl-err"><div><h3>WebGL 未能初始化</h3><p id="webgl-err-msg"></p></div></div>
</div>

<script id="wl-scene-data" type="application/json">__SCENE_JSON__</script>
<script id="wl-theme-data" type="application/json">__THEME_JSON__</script>
<script>__THREE_JS__</script>
<script>__ORBIT_JS__</script>
<script>
(function () {
  "use strict";
  const stage = document.getElementById("stage");
  const showErr = (msg) => {
    const el = document.getElementById("webgl-err");
    document.getElementById("webgl-err-msg").textContent = String(msg);
    el.style.display = "flex";
  };

  if (typeof THREE === "undefined") {
    showErr("Three.js 核心脚本未加载");
    return;
  }

  const SCENE = JSON.parse(document.getElementById("wl-scene-data").textContent);
  const THEME = JSON.parse(document.getElementById("wl-theme-data").textContent);
  const INIT_FRAME = __INIT_FRAME__;

  const META = SCENE.meta;
  const LAYOUT = SCENE.layout;
  const FRAMES = SCENE.frames;
  const IS_TECH = THEME.style === "tech";
  const N_FIRMS = LAYOUT.firms.length;
  const N_AGENTS = LAYOUT.agents.length;
  const N_DIST = LAYOUT.districts.length;

  document.getElementById("ui-title").textContent = THEME.title;
  document.getElementById("ui-meta").textContent =
    `scene_frame v${SCENE.schema_version} · cfg=${META.config_hash.slice(0, 8)} · seed=${META.seed} · #${(META.final_state_hash || "").slice(0, 6)} · 点击建筑/小人可检视`;

  // ---------- Renderer, Scene, Camera ----------
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  } catch (e) {
    showErr(e.message || e);
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(stage.clientWidth, stage.clientHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.outputEncoding = THREE.sRGBEncoding;
  stage.insertBefore(renderer.domElement, stage.firstChild);

  const scene = new THREE.Scene();
  const fog = new THREE.FogExp2(0xd6e8f6, 0.0021);
  scene.fog = fog;
  scene.background = new THREE.Color(0xcce4f7);

  const camera = new THREE.PerspectiveCamera(44, stage.clientWidth / Math.max(1, stage.clientHeight), 0.8, 700);
  camera.position.set(112, 92, 134);

  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.065;
  controls.maxPolarAngle = Math.PI * 0.465;
  controls.minDistance = 16;
  controls.maxDistance = 265;
  controls.target.set(0, 2, 0);

  // ---------- Lights ----------
  const hemiLight = new THREE.HemisphereLight(0xaad8ff, 0x456b3a, 0.78);
  scene.add(hemiLight);

  const sunLight = new THREE.DirectionalLight(0xfff5e4, 1.38);
  sunLight.position.set(95, 135, 78);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.width = 2048;
  sunLight.shadow.mapSize.height = 2048;
  sunLight.shadow.camera.near = 20;
  sunLight.shadow.camera.far = 360;
  const SBOX = 122;
  sunLight.shadow.camera.left = -SBOX;
  sunLight.shadow.camera.right = SBOX;
  sunLight.shadow.camera.top = SBOX;
  sunLight.shadow.camera.bottom = -SBOX;
  sunLight.shadow.bias = -0.0005;
  scene.add(sunLight);

  const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.28);
  fillLight.position.set(-85, 55, -75);
  scene.add(fillLight);

  // ---------- Deterministic PRNG for purely visual scenery (trees, clouds, pebbles) ----------
  function makeRng(seed) {
    let s = (seed >>> 0) || 1;
    return () => {
      s = (Math.imul(1664525, s) + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }
  const vRng = makeRng(META.seed * 7919 + 31);

  // ---------- Terrain: Lush Valley Basin + Surrounding Hills + Riverbed ----------
  function valleyHeight(x, z) {
    const rCenter = Math.hypot(x, z);
    // Central Grand Bank Island sits flat at y = 0.35
    if (rCenter < 14.2) return 0.35;
    // River channel along x = 0 (curves smoothly around island)
    const riverHalfW = rCenter < 22 ? Math.max(10.5, 21.5 - rCenter * 0.45) : 10.5;
    if (Math.abs(x) < riverHalfW && rCenter >= 14.2) {
      const bankEdge = Math.min(Math.abs(x) / riverHalfW, (rCenter - 14.2) / 2.2);
      const depth = -2.3 * (1.0 - Math.pow(Math.max(0, Math.min(1, bankEdge)), 2.2));
      return Math.min(0, depth);
    }
    // Outer rolling hills beyond buildable valley, gently tapering down into the river gorge
    const edge = Math.max(Math.abs(x) - 96, Math.abs(z) - 88, 0);
    if (edge <= 0) return 0;
    const riverClear = Math.max(0, Math.min(1, (Math.abs(x) - riverHalfW) / 24.0));
    const gorgeMask = riverClear * riverClear * (3 - 2 * riverClear);
    const hill = (Math.pow(edge / 38, 1.45) * 14.5
      + Math.sin(x * 0.055) * Math.cos(z * 0.055) * Math.min(edge * 0.14, 4.2)) * gorgeMask;
    return Math.max(0, hill);
  }

  const terrainGeo = new THREE.PlaneGeometry(310, 290, 128, 128);
  terrainGeo.rotateX(-Math.PI / 2);
  const posAttr = terrainGeo.attributes.position;
  const colors = new Float32Array(posAttr.count * 3);
  const cTmp = new THREE.Color();
  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const z = posAttr.getZ(i);
    const y = valleyHeight(x, z);
    posAttr.setY(i, y);
    if (y < -0.25) {
      cTmp.setHex(0xb8a47e); // sandy riverbed
    } else if (y > 4.2) {
      cTmp.setHex(y > 10.5 ? 0x5c7c4e : 0x628c4c); // forested hill ridges
    } else {
      // Subtle lush meadow variation
      const n = 0.5 + 0.5 * Math.sin(x * 0.08 + z * 0.07) * Math.cos(x * 0.05 - z * 0.09);
      cTmp.setRGB(0.41 + n * 0.06, 0.62 + n * 0.07, 0.33 + n * 0.04);
    }
    colors[i * 3] = cTmp.r;
    colors[i * 3 + 1] = cTmp.g;
    colors[i * 3 + 2] = cTmp.b;
  }
  terrainGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  terrainGeo.computeVertexNormals();
  const terrainMat = new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.92, metalness: 0.02, flatShading: true
  });
  const terrainMesh = new THREE.Mesh(terrainGeo, terrainMat);
  terrainMesh.receiveShadow = true;
  scene.add(terrainMesh);

  // ---------- Shimmering Animated River ----------
  const waterGeo = new THREE.PlaneGeometry(28, 286, 10, 64);
  waterGeo.rotateX(-Math.PI / 2);
  const waterMat = new THREE.MeshStandardMaterial({
    color: 0x2299c8, roughness: 0.18, metalness: 0.35, transparent: true, opacity: 0.88
  });
  const waterMesh = new THREE.Mesh(waterGeo, waterMat);
  waterMesh.position.set(0, -0.58, 0);
  waterMesh.receiveShadow = true;
  scene.add(waterMesh);

  // Stone quay ring around Central Bank Island
  const islandQuay = new THREE.Mesh(
    new THREE.CylinderGeometry(14.5, 15.6, 1.3, 36),
    new THREE.MeshStandardMaterial({ color: 0xb9b4a8, roughness: 0.82 })
  );
  islandQuay.position.set(0, -0.1, 0);
  islandQuay.receiveShadow = true;
  islandQuay.castShadow = true;
  scene.add(islandQuay);

  const islandPlaza = new THREE.Mesh(
    new THREE.CylinderGeometry(13.6, 13.8, 0.16, 36),
    new THREE.MeshStandardMaterial({ color: 0xd9d4c7, roughness: 0.88 })
  );
  islandPlaza.position.set(0, 0.56, 0);
  islandPlaza.receiveShadow = true;
  scene.add(islandPlaza);

  // ---------- Cobblestone Roads, Plazas & Stone Arched Bridges ----------
  const roadMat = new THREE.MeshStandardMaterial({ color: 0x8b8e94, roughness: 0.92 });
  const plazaMat = new THREE.MeshStandardMaterial({ color: 0xd4cfc2, roughness: 0.88 });
  const bridgeMat = new THREE.MeshStandardMaterial({ color: 0xc2b8a5, roughness: 0.85 });

  function addRoadStrip(x1, z1, x2, z2, width, yOff = 0.04) {
    const dx = x2 - x1, dz = z2 - z1;
    const len = Math.hypot(dx, dz);
    const m = new THREE.Mesh(new THREE.BoxGeometry(width, 0.08, len), roadMat);
    m.position.set((x1 + x2) / 2, yOff, (z1 + z2) / 2);
    m.rotation.y = Math.atan2(dx, dz);
    m.receiveShadow = true;
    scene.add(m);
  }

  function addBridge(x1, z1, x2, z2, width = 4.2) {
    const dx = x2 - x1, dz = z2 - z1;
    const len = Math.hypot(dx, dz);
    const ang = Math.atan2(dx, dz);
    const grp = new THREE.Group();
    grp.position.set((x1 + x2) / 2, 0.65, (z1 + z2) / 2);
    grp.rotation.y = ang;

    const deck = new THREE.Mesh(new THREE.BoxGeometry(width, 0.45, len), bridgeMat);
    deck.castShadow = true; deck.receiveShadow = true;
    grp.add(deck);

    const railGeo = new THREE.BoxGeometry(0.28, 0.62, len);
    for (const sx of [-width / 2 + 0.16, width / 2 - 0.16]) {
      const rail = new THREE.Mesh(railGeo, bridgeMat);
      rail.position.set(sx, 0.45, 0);
      rail.castShadow = true;
      grp.add(rail);
    }
    scene.add(grp);
  }

  // East-West bridges across river at z = ±48
  addBridge(-14.5, -48, 14.5, -48, 4.4);
  addBridge(-14.5, 48, 14.5, 48, 4.4);
  // Diagonal bridges from Central Bank Island to all 4 districts
  const districtMoodRings = [];
  const districtResistRings = [];
  const districtK1Arcs = [];
  const academyGlowMats = [];

  for (const d of LAYOUT.districts) {
    const cx = d.cx, cz = d.cz;
    // District avenue network
    addRoadStrip(cx - 32, cz, cx + 32, cz, 3.6);
    addRoadStrip(cx, cz - 30, cx, cz + 30, 3.6);
    // Connect to bridge & central island
    const ang = Math.atan2(cz, cx);
    addBridge(Math.cos(ang) * 13.5, Math.sin(ang) * 13.5, Math.cos(ang) * 23.5, Math.sin(ang) * 23.5, 3.8);
    addRoadStrip(Math.cos(ang) * 23.0, Math.sin(ang) * 23.0, cx, cz, 3.2);

    // Town Square Plaza
    const pl = new THREE.Mesh(new THREE.CylinderGeometry(8.2, 8.5, 0.14, 28), plazaMat);
    pl.position.set(cx, 0.05, cz);
    pl.receiveShadow = true;
    scene.add(pl);

    // Central Town Square Fountain / Monument
    const ped = new THREE.Mesh(
      new THREE.CylinderGeometry(1.1, 1.5, 1.1, 12),
      new THREE.MeshStandardMaterial({ color: 0xa8a29e, roughness: 0.75 })
    );
    ped.position.set(cx, 0.65, cz);
    ped.castShadow = true;
    scene.add(ped);
    const spire = new THREE.Mesh(
      new THREE.ConeGeometry(0.55, 2.2, 8),
      new THREE.MeshStandardMaterial({ color: 0x78716c, metalness: 0.35, roughness: 0.5 })
    );
    spire.position.set(cx, 2.2, cz);
    spire.castShadow = true;
    scene.add(spire);

    // District Mood Floor Ring (reflects anxiety)
    const moodMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8, transparent: true, opacity: 0.45, side: THREE.DoubleSide
    });
    const moodRing = new THREE.Mesh(new THREE.RingGeometry(7.2, 8.15, 36), moodMat);
    moodRing.rotation.x = -Math.PI / 2;
    moodRing.position.set(cx, 0.14, cz);
    scene.add(moodRing);
    districtMoodRings.push(moodRing);

    // Resistance shockwave ring (pulses red if region resistance > 0)
    const resMat = new THREE.MeshBasicMaterial({
      color: 0xef4444, transparent: true, opacity: 0.0, side: THREE.DoubleSide
    });
    const resRing = new THREE.Mesh(new THREE.RingGeometry(8.2, 9.2, 36), resMat);
    resRing.rotation.x = -Math.PI / 2;
    resRing.position.set(cx, 0.17, cz);
    scene.add(resRing);
    districtResistRings.push(resRing);

    // Retraining Academy Building (distinctive teal-domed university hall)
    const [ax, az] = d.academy;
    const acGrp = new THREE.Group();
    acGrp.position.set(ax, 0, az);
    const acBase = new THREE.Mesh(
      new THREE.BoxGeometry(5.6, 2.4, 4.8),
      new THREE.MeshStandardMaterial({ color: 0xe7e5e4, roughness: 0.72 })
    );
    acBase.position.y = 1.2; acBase.castShadow = true; acBase.receiveShadow = true;
    acGrp.add(acBase);

    const acRoof = new THREE.Mesh(
      new THREE.SphereGeometry(2.1, 16, 12, 0, Math.PI * 2, 0, Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: 0x0d9488, roughness: 0.42, metalness: 0.35 })
    );
    acRoof.position.y = 2.4; acRoof.castShadow = true;
    acGrp.add(acRoof);

    const acGlowMat = new THREE.MeshStandardMaterial({
      color: 0xc084fc, emissive: 0xa855f7, emissiveIntensity: 0.4, roughness: 0.3
    });
    const acBeacon = new THREE.Mesh(new THREE.OctahedronGeometry(0.62, 0), acGlowMat);
    acBeacon.position.y = 5.2;
    acGrp.add(acBeacon);
    academyGlowMats.push({ mat: acGlowMat, mesh: acBeacon });
    scene.add(acGrp);
  }

  // ---------- Grand Central Bank at (0, 0) ----------
  const bankGrp = new THREE.Group();
  bankGrp.position.set(0, 0.62, 0);
  const bankMarble = new THREE.MeshStandardMaterial({ color: 0xf5f0e6, roughness: 0.68 });
  const bankGoldMat = new THREE.MeshStandardMaterial({
    color: 0xf59e0b, emissive: 0xd97706, emissiveIntensity: 0.35, metalness: 0.68, roughness: 0.28
  });

  const bankSteps = new THREE.Mesh(new THREE.CylinderGeometry(7.2, 8.0, 0.8, 24), bankMarble);
  bankSteps.position.y = 0.4; bankSteps.castShadow = true; bankSteps.receiveShadow = true;
  bankGrp.add(bankSteps);

  const bankHall = new THREE.Mesh(new THREE.CylinderGeometry(5.2, 5.5, 4.4, 24), bankMarble);
  bankHall.position.y = 2.8; bankHall.castShadow = true; bankHall.receiveShadow = true;
  bankGrp.add(bankHall);

  const colGeo = new THREE.CylinderGeometry(0.32, 0.36, 4.2, 10);
  for (let c = 0; c < 10; c++) {
    const a = (c / 10) * Math.PI * 2;
    const col = new THREE.Mesh(colGeo, bankMarble);
    col.position.set(Math.cos(a) * 6.15, 2.8, Math.sin(a) * 6.15);
    col.castShadow = true;
    bankGrp.add(col);
  }

  const bankDome = new THREE.Mesh(
    new THREE.SphereGeometry(4.4, 24, 16, 0, Math.PI * 2, 0, Math.PI / 2),
    bankGoldMat
  );
  bankDome.position.y = 5.0; bankDome.castShadow = true;
  bankGrp.add(bankDome);

  const bankCrown = new THREE.Mesh(new THREE.OctahedronGeometry(0.95, 0), bankGoldMat);
  bankCrown.position.y = 10.6;
  bankGrp.add(bankCrown);

  const bankPulseMat = new THREE.MeshBasicMaterial({
    color: 0xfbbf24, transparent: true, opacity: 0.32, side: THREE.DoubleSide
  });
  const bankPulseRing = new THREE.Mesh(new THREE.RingGeometry(8.5, 9.6, 40), bankPulseMat);
  bankPulseRing.rotation.x = -Math.PI / 2;
  bankPulseRing.position.y = 0.12;
  bankGrp.add(bankPulseRing);
  scene.add(bankGrp);

  // ---------- Streetlight Lanterns (illuminated at Dusk & Night) ----------
  const lanternCoords = [];
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    lanternCoords.push([Math.cos(a) * 11.2, 0.6, Math.sin(a) * 11.2]);
  }
  for (const d of LAYOUT.districts) {
    for (let i = 0; i < 6; i++) {
      const a = (i / 6) * Math.PI * 2 + 0.3;
      lanternCoords.push([d.cx + Math.cos(a) * 8.6, 0.05, d.cz + Math.sin(a) * 8.6]);
    }
  }
  const poleMesh = new THREE.InstancedMesh(
    new THREE.CylinderGeometry(0.08, 0.11, 2.8, 6),
    new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.7 }),
    lanternCoords.length
  );
  const bulbMat = new THREE.MeshStandardMaterial({
    color: 0xfef3c7, emissive: 0xfbbf24, emissiveIntensity: 0.25, roughness: 0.2
  });
  const bulbMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(0.24, 8, 8), bulbMat, lanternCoords.length);
  const dummy = new THREE.Object3D();
  lanternCoords.forEach(([x, y, z], i) => {
    dummy.position.set(x, y + 1.4, z); dummy.rotation.set(0, 0, 0); dummy.scale.set(1, 1, 1); dummy.updateMatrix();
    poleMesh.setMatrixAt(i, dummy.matrix);
    dummy.position.set(x, y + 2.9, z); dummy.updateMatrix();
    bulbMesh.setMatrixAt(i, dummy.matrix);
  });
  poleMesh.frustumCulled = false; bulbMesh.frustumCulled = false;
  scene.add(poleMesh, bulbMesh);

  // ---------- Outer Residential Cottages (static decorative village rings near homes) ----------
  const cottageSpots = [];
  const stepHome = Math.max(1, Math.floor(N_AGENTS / 140));
  for (let i = 0; i < N_AGENTS; i += stepHome) {
    const a = LAYOUT.agents[i];
    if (Math.abs(a.hx) < 17 || Math.abs(a.hz) < 11) continue;
    let tooClose = false;
    for (const c of cottageSpots) {
      if (Math.hypot(a.hx - c.x, a.hz - c.z) < 4.2) { tooClose = true; break; }
    }
    if (!tooClose) cottageSpots.push({ x: a.hx, z: a.hz, rot: vRng() * Math.PI * 2 });
  }
  const cotWall = new THREE.InstancedMesh(
    new THREE.BoxGeometry(2.1, 1.35, 1.7),
    new THREE.MeshStandardMaterial({ color: 0xf3eadc, roughness: 0.85 }),
    Math.max(1, cottageSpots.length)
  );
  const cotRoof = new THREE.InstancedMesh(
    new THREE.ConeGeometry(1.62, 1.15, 4),
    new THREE.MeshStandardMaterial({ color: 0xb85d43, roughness: 0.8 }),
    Math.max(1, cottageSpots.length)
  );
  cotWall.castShadow = true; cotWall.receiveShadow = true;
  cotRoof.castShadow = true;
  cottageSpots.forEach((c, i) => {
    dummy.position.set(c.x, 0.68, c.z); dummy.rotation.set(0, c.rot, 0); dummy.scale.set(1, 1, 1); dummy.updateMatrix();
    cotWall.setMatrixAt(i, dummy.matrix);
    dummy.position.set(c.x, 1.9, c.z); dummy.rotation.set(0, c.rot + Math.PI / 4, 0); dummy.updateMatrix();
    cotRoof.setMatrixAt(i, dummy.matrix);
  });
  cotWall.frustumCulled = false; cotRoof.frustumCulled = false;
  if (cottageSpots.length > 0) scene.add(cotWall, cotRoof);

  // ---------- Stylized Forest Trees (Pine & Oak InstancedMesh) ----------
  const treeSpots = [];
  for (let tries = 0; tries < 950 && treeSpots.length < 340; tries++) {
    const x = (vRng() - 0.5) * 265;
    const z = (vRng() - 0.5) * 245;
    const y = valleyHeight(x, z);
    if (y < 0.0 || Math.abs(x) < 15.5) continue;
    // Keep clear of district industrial grids, plazas & roads
    let blocked = false;
    if (Math.hypot(x, z) < 22) blocked = true;
    for (const d of LAYOUT.districts) {
      if (Math.abs(x - d.cx) < 33 && Math.abs(z - d.cz) < 31) { blocked = true; break; }
    }
    if (blocked) continue;
    treeSpots.push({ x, y, z, s: 0.78 + vRng() * 0.72, rot: vRng() * Math.PI * 2 });
  }
  const treeTrunk = new THREE.InstancedMesh(
    new THREE.CylinderGeometry(0.22, 0.34, 1.8, 6),
    new THREE.MeshStandardMaterial({ color: 0x6b4c35, roughness: 0.9 }),
    Math.max(1, treeSpots.length)
  );
  const treeCrown = new THREE.InstancedMesh(
    new THREE.ConeGeometry(1.45, 3.6, 7),
    new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.85, flatShading: true }),
    Math.max(1, treeSpots.length)
  );
  treeCrown.castShadow = true;
  treeSpots.forEach((t, i) => {
    dummy.position.set(t.x, t.y + 0.9 * t.s, t.z);
    dummy.rotation.set(0, t.rot, 0);
    dummy.scale.set(t.s, t.s, t.s);
    dummy.updateMatrix();
    treeTrunk.setMatrixAt(i, dummy.matrix);

    dummy.position.set(t.x, t.y + 2.9 * t.s, t.z);
    dummy.updateMatrix();
    treeCrown.setMatrixAt(i, dummy.matrix);

    const gTone = 0.34 + vRng() * 0.16;
    cTmp.setRGB(0.16 + vRng() * 0.08, gTone, 0.16 + vRng() * 0.07);
    treeCrown.setColorAt(i, cTmp);
  });
  if (treeCrown.instanceColor) treeCrown.instanceColor.needsUpdate = true;
  treeTrunk.frustumCulled = false; treeCrown.frustumCulled = false;
  scene.add(treeTrunk, treeCrown);

  // ---------- Clouds & Starfield ----------
  const cloudGrp = new THREE.Group();
  const cloudMat = new THREE.MeshStandardMaterial({
    color: 0xffffff, roughness: 0.95, transparent: true, opacity: 0.82
  });
  const clouds = [];
  for (let i = 0; i < 14; i++) {
    const cg = new THREE.Group();
    const parts = 3 + Math.floor(vRng() * 3);
    for (let p = 0; p < parts; p++) {
      const puff = new THREE.Mesh(new THREE.DodecahedronGeometry(3.5 + vRng() * 3.5, 1), cloudMat);
      puff.position.set((p - 1.5) * 4.2, vRng() * 1.4, (vRng() - 0.5) * 3.0);
      puff.scale.y = 0.52;
      cg.add(puff);
    }
    cg.position.set((vRng() - 0.5) * 260, 56 + vRng() * 22, (vRng() - 0.5) * 240);
    cloudGrp.add(cg);
    clouds.push({ g: cg, spd: 0.55 + vRng() * 0.65 });
  }
  scene.add(cloudGrp);

  const starGeo = new THREE.BufferGeometry();
  const starPos = new Float32Array(450 * 3);
  for (let i = 0; i < 450; i++) {
    const th = vRng() * Math.PI * 2;
    const ph = vRng() * Math.PI * 0.42;
    const rr = 280 + vRng() * 60;
    starPos[i * 3] = rr * Math.sin(ph) * Math.cos(th);
    starPos[i * 3 + 1] = rr * Math.cos(ph) + 25;
    starPos[i * 3 + 2] = rr * Math.sin(ph) * Math.sin(th);
  }
  starGeo.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
  const starMat = new THREE.PointsMaterial({ color: 0xe2e8f0, size: 1.5, transparent: true, opacity: 0.0 });
  const stars = new THREE.Points(starGeo, starMat);
  scene.add(stars);

  // ---------- Dynamic Firm Architecture (Instanced Multi-Part by Tech) ----------
  const HIDE_MAT = new THREE.Matrix4().makeTranslation(0, -999, 0).scale(new THREE.Vector3(0, 0, 0));

  function makeInstanced(geo, mat, count, castShadow = true, useColor = false) {
    const m = new THREE.InstancedMesh(geo, mat, Math.max(1, count));
    m.castShadow = castShadow;
    m.receiveShadow = true;
    m.frustumCulled = false;
    const white = new THREE.Color(0xffffff);
    for (let i = 0; i < count; i++) {
      m.setMatrixAt(i, HIDE_MAT);
      if (useColor) m.setColorAt(i, white);
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    scene.add(m);
    return m;
  }

  // A.k0 Traditional Workshops / Legacy Firms
  const ak0WallMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.82 });
  const ak0RoofMat = new THREE.MeshStandardMaterial({ color: 0xc26d3a, roughness: 0.78 });
  const ak0WinMat = new THREE.MeshStandardMaterial({
    color: 0xfde68a, emissive: 0xf59e0b, emissiveIntensity: 0.25, roughness: 0.3
  });
  const meshAk0Wall = makeInstanced(new THREE.BoxGeometry(2.65, 1.75, 2.25), ak0WallMat, N_FIRMS, true, true);
  const meshAk0Roof = makeInstanced(new THREE.ConeGeometry(2.05, 1.45, 4), ak0RoofMat, N_FIRMS, true);
  const meshAk0Win = makeInstanced(new THREE.BoxGeometry(2.74, 0.42, 2.34), ak0WinMat, N_FIRMS, false);

  // A.k1 Modern Mechanized Mills (or Glass Tech Towers)
  const ak1WallMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: IS_TECH ? 0.24 : 0.72,
    metalness: IS_TECH ? 0.58 : 0.12
  });
  const ak1RoofMat = new THREE.MeshStandardMaterial({
    color: IS_TECH ? 0x0ea5e9 : 0x334155,
    emissive: IS_TECH ? 0x0284c7 : 0x000000,
    emissiveIntensity: IS_TECH ? 0.35 : 0.0,
    roughness: 0.45, metalness: 0.4
  });
  const ak1WinMat = new THREE.MeshStandardMaterial({
    color: 0xbae6fd, emissive: 0x06b6d4, emissiveIntensity: IS_TECH ? 0.65 : 0.38, roughness: 0.2
  });
  const ak1StackMat = new THREE.MeshStandardMaterial({
    color: IS_TECH ? 0x38bdf8 : 0x7c2d12,
    emissive: IS_TECH ? 0x0284c7 : 0x000000,
    emissiveIntensity: IS_TECH ? 0.45 : 0.0,
    roughness: 0.75
  });
  const meshAk1Wall = makeInstanced(new THREE.BoxGeometry(3.25, 3.1, 2.75), ak1WallMat, N_FIRMS, true, true);
  const meshAk1Roof = makeInstanced(new THREE.BoxGeometry(3.45, 0.55, 2.95), ak1RoofMat, N_FIRMS, true);
  const meshAk1Win = makeInstanced(new THREE.BoxGeometry(3.34, 0.55, 2.84), ak1WinMat, N_FIRMS, false);
  const meshAk1Stack = makeInstanced(
    IS_TECH ? new THREE.CylinderGeometry(0.11, 0.16, 4.4, 8) : new THREE.CylinderGeometry(0.24, 0.42, 5.4, 8),
    ak1StackMat, N_FIRMS, true
  );

  // B.k0 Rest-of-Economy Commercial / Civic Buildings
  const bk0WallMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.8 });
  const bk0RoofMat = new THREE.MeshStandardMaterial({ color: 0x476b5e, roughness: 0.75 });
  const bk0WinMat = new THREE.MeshStandardMaterial({
    color: 0xfef3c7, emissive: 0xfbbf24, emissiveIntensity: 0.2, roughness: 0.35
  });
  const meshBk0Wall = makeInstanced(new THREE.BoxGeometry(2.55, 2.25, 2.35), bk0WallMat, N_FIRMS, true, true);
  const meshBk0Roof = makeInstanced(new THREE.ConeGeometry(2.0, 1.15, 4), bk0RoofMat, N_FIRMS, true);
  const meshBk0Win = makeInstanced(new THREE.BoxGeometry(2.64, 0.44, 2.44), bk0WinMat, N_FIRMS, false);

  // Ramp-up Transformation Scaffolding + Crane Jib
  const scafMat = new THREE.MeshBasicMaterial({
    color: 0xfbbf24, wireframe: true, transparent: true, opacity: 0.92
  });
  const meshScaffold = makeInstanced(new THREE.BoxGeometry(3.85, 4.3, 3.45), scafMat, N_FIRMS, false);

  // Distress Warning Beacon
  const distMat = new THREE.MeshStandardMaterial({
    color: 0xef4444, emissive: 0xdc2626, emissiveIntensity: 0.9, roughness: 0.25
  });
  const meshDistress = makeInstanced(new THREE.OctahedronGeometry(0.48, 0), distMat, N_FIRMS, false);

  // ---------- Rising 3D Smoke Plumes from Active A.k1 Factories ----------
  const MAX_SMOKE = 180;
  const smokeMat = new THREE.MeshStandardMaterial({
    color: IS_TECH ? 0x7dd3fc : 0xe2e8f0,
    emissive: IS_TECH ? 0x0ea5e9 : 0x000000,
    emissiveIntensity: IS_TECH ? 0.45 : 0.0,
    transparent: true, opacity: IS_TECH ? 0.42 : 0.58, roughness: 0.95
  });
  const smokeMesh = makeInstanced(new THREE.DodecahedronGeometry(0.55, 0), smokeMat, MAX_SMOKE, false);
  const smokePuffs = Array.from({ length: MAX_SMOKE }, (_, i) => ({
    age: (i / MAX_SMOKE),
    spd: 0.22 + (i % 7) * 0.03,
    driftX: 0.7 + (i % 5) * 0.12,
    driftZ: -0.3 + (i % 3) * 0.25,
  }));
  let activeChimneys = []; // [{x, y, z}]

  // ---------- 640 Animated 3D Citizens ----------
  const bodyMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.55 });
  const headMat = new THREE.MeshStandardMaterial({ color: 0xfde0c0, roughness: 0.65 });
  const meshAgentBody = makeInstanced(new THREE.CylinderGeometry(0.24, 0.37, 1.15, 7), bodyMat, N_AGENTS, true, true);
  const meshAgentHead = makeInstanced(new THREE.SphereGeometry(0.27, 8, 8), headMat, N_AGENTS, true);

  const agentPos = new Float32Array(N_AGENTS * 2);
  const agentTarget = new Float32Array(N_AGENTS * 2);
  const agentPhase = new Float32Array(N_AGENTS);
  const agentSpeed = new Float32Array(N_AGENTS);
  for (let i = 0; i < N_AGENTS; i++) {
    const a = LAYOUT.agents[i];
    agentPos[i * 2] = a.hx;
    agentPos[i * 2 + 1] = a.hz;
    agentTarget[i * 2] = a.hx;
    agentTarget[i * 2 + 1] = a.hz;
    agentPhase[i] = vRng() * Math.PI * 2;
    agentSpeed[i] = 2.4 + vRng() * 1.8;
  }

  // ---------- Inter-District Opinion & Information Propagation Arcs ----------
  const opinionGrp = new THREE.Group();
  const opinionArcs = [];
  const arcPairs = [];
  for (let i = 0; i < N_DIST; i++) {
    for (let j = i + 1; j < N_DIST; j++) arcPairs.push([i, j]);
  }
  for (const [ia, ib] of arcPairs) {
    const da = LAYOUT.districts[ia], db = LAYOUT.districts[ib];
    const midX = (da.cx + db.cx) / 2;
    const midZ = (da.cz + db.cz) / 2;
    const curve = new THREE.QuadraticBezierCurve3(
      new THREE.Vector3(da.cx, 3.2, da.cz),
      new THREE.Vector3(midX, 24.0, midZ),
      new THREE.Vector3(db.cx, 3.2, db.cz)
    );
    const pts = curve.getPoints(32);
    const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
    const lineMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8, transparent: true, opacity: 0.45
    });
    const line = new THREE.Line(lineGeo, lineMat);
    opinionGrp.add(line);

    const orbMat = new THREE.MeshBasicMaterial({ color: 0xfde047 });
    const orb = new THREE.Mesh(new THREE.SphereGeometry(0.68, 8, 8), orbMat);
    opinionGrp.add(orb);
    opinionArcs.push({ ia, ib, curve, lineMat, orb, orbMat, offset: vRng() });
  }
  scene.add(opinionGrp);

  // ---------- Selection Highlight Ring ----------
  const selRing = new THREE.Mesh(
    new THREE.RingGeometry(1.1, 1.55, 28),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.95, side: THREE.DoubleSide })
  );
  selRing.rotation.x = -Math.PI / 2;
  selRing.visible = false;
  scene.add(selRing);

  // ---------- Projected 2D HTML District & Bank Labels ----------
  const labelsLayer = document.getElementById("labels-layer");
  const pinEls = [];
  for (const d of LAYOUT.districts) {
    const el = document.createElement("div");
    el.className = "pin-label";
    el.innerHTML = `<strong>地区 ${d.id}</strong><div class="pin-sub">k1 0% · 焦虑 0.00</div>`;
    labelsLayer.appendChild(el);
    pinEls.push({ el, pos: new THREE.Vector3(d.cx, 6.2, d.cz), kind: "district", id: d.id });
  }
  const bankPin = document.createElement("div");
  bankPin.className = "pin-label";
  bankPin.innerHTML = `<strong class="pin-bank">🏛 中央银行</strong><div class="pin-sub">贷款 0</div>`;
  labelsLayer.appendChild(bankPin);
  pinEls.push({ el: bankPin, pos: new THREE.Vector3(0, 12.6, 0), kind: "bank" });

  // ---------- State & Frame Application ----------
  let curIdx = Math.max(0, Math.min(FRAMES.length - 1, INIT_FRAME));
  let playing = true;
  const SPEEDS = [0.5, 1, 2, 4];
  let speedIdx = 1;
  let frameAccum = 0;
  let viewMode = "occ"; // "occ" | "heat"
  let showWaves = true;
  let lightIdx = 0; // 0=Day, 1=Dusk, 2=Night
  let autoTour = false;
  let camAnim = null;
  let selected = null; // { kind: "firm"|"agent", id: number }

  let activeFirmMap = new Map(); // fid -> compact firm tuple
  const TECH_KEYS = LAYOUT.tech_keys;
  const TECH_SECTORS = LAYOUT.tech_sectors;
  const K1_IDX = TECH_KEYS.indexOf("A.k1") >= 0 ? TECH_KEYS.indexOf("A.k1") : 1;

  const scrubber = document.getElementById("scrubber");
  scrubber.max = String(Math.max(0, FRAMES.length - 1));
  scrubber.value = String(curIdx);

  function anxietyColor(anxPct, outColor) {
    const a = Math.max(0, Math.min(1, anxPct / 100));
    if (a < 0.35) {
      outColor.setHex(0x38bdf8).lerp(new THREE.Color(0x4ade80), a / 0.35);
    } else if (a < 0.65) {
      outColor.setHex(0xfacc15).lerp(new THREE.Color(0xf97316), (a - 0.35) / 0.30);
    } else {
      outColor.setHex(0xf97316).lerp(new THREE.Color(0xef4444), (a - 0.65) / 0.35);
    }
    return outColor;
  }

  function updateLegend() {
    const lg = document.getElementById("ui-legend");
    if (viewMode === "occ") {
      lg.innerHTML =
        `<span class="lg"><i class="dot" style="background:#f59e0b"></i>${THEME.k0_label}</span>` +
        `<span class="lg"><i class="dot" style="background:#06b6d4"></i>${THEME.k1_label}</span>` +
        `<span class="lg"><i class="dot" style="background:#10b981"></i>${THEME.b0_label}</span>` +
        `<span class="lg"><i class="dot" style="background:#a855f7"></i>再培训学院</span>` +
        `<span class="lg"><i class="dot" style="background:#ef4444"></i>失业聚集</span>` +
        `<span class="lg"><i class="dot" style="background:#fbbf24;border:1px dashed #fff"></i>转型脚手架</span>`;
    } else {
      lg.innerHTML =
        `<span class="lg"><i class="dot" style="background:#38bdf8"></i>平稳 (0–30%)</span>` +
        `<span class="lg"><i class="dot" style="background:#facc15"></i>警惕 (30–55%)</span>` +
        `<span class="lg"><i class="dot" style="background:#f97316"></i>焦虑 (55–75%)</span>` +
        `<span class="lg"><i class="dot" style="background:#ef4444"></i>高度恐慌 (75%+)</span>` +
        `<span class="lg"><i class="dot" style="background:#fbbf24;border:1px dashed #fff"></i>转型脚手架</span>`;
    }
  }
  updateLegend();

  function applyFrame(idx, snapAgents = false) {
    curIdx = Math.max(0, Math.min(FRAMES.length - 1, idx));
    scrubber.value = String(curIdx);
    const fr = FRAMES[curIdx];
    const kpi = fr.kpi;

    // Calendar year & top HUD telemetry
    const yr = META.start_year + (fr.m - 1) / 12.0;
    document.getElementById("ui-year").textContent = META.start_year > 0 ? `${yr.toFixed(1)} 年` : `第 ${(fr.m / 12).toFixed(1)} 年`;
    document.getElementById("ui-month").textContent = `M ${fr.m} / ${META.months}`;
    document.getElementById("k-pen").textContent = `${(kpi.pen_cap * 100).toFixed(1)}%`;
    document.getElementById("k-k0").textContent = kpi.emp_k0.toLocaleString();
    document.getElementById("k-k1").textContent = kpi.emp_k1.toLocaleString();
    document.getElementById("k-unemp").textContent = `${(kpi.unemp_rate * 100).toFixed(1)}%`;
    document.getElementById("k-train").textContent = kpi.train.toLocaleString();
    document.getElementById("k-anx").textContent = kpi.mean_anx.toFixed(2);
    document.getElementById("k-gini").textContent = kpi.gini.toFixed(3);
    const resEl = document.getElementById("k-res");
    resEl.textContent = kpi.res === 0 ? "0 ✓" : `ERR ${kpi.res}`;
    resEl.className = kpi.res === 0 ? "kpi-val green" : "kpi-val red";

    // Rebuild active firm map & hide all slots first
    activeFirmMap.clear();
    activeChimneys = [];
    for (let i = 0; i < N_FIRMS; i++) {
      meshAk0Wall.setMatrixAt(i, HIDE_MAT);
      meshAk0Roof.setMatrixAt(i, HIDE_MAT);
      meshAk0Win.setMatrixAt(i, HIDE_MAT);
      meshAk1Wall.setMatrixAt(i, HIDE_MAT);
      meshAk1Roof.setMatrixAt(i, HIDE_MAT);
      meshAk1Win.setMatrixAt(i, HIDE_MAT);
      meshAk1Stack.setMatrixAt(i, HIDE_MAT);
      meshBk0Wall.setMatrixAt(i, HIDE_MAT);
      meshBk0Roof.setMatrixAt(i, HIDE_MAT);
      meshBk0Win.setMatrixAt(i, HIDE_MAT);
      meshScaffold.setMatrixAt(i, HIDE_MAT);
      meshDistress.setMatrixAt(i, HIDE_MAT);
    }

    const col = new THREE.Color();
    for (const fRow of fr.firms) {
      const [fid, tech, capLvl, ramp, distress] = fRow;
      activeFirmMap.set(fid, fRow);
      const lot = LAYOUT.firms[fid];
      if (!lot) continue;
      const sx = 0.82 + Math.min(capLvl, 180) * 0.0022;
      const sy = 0.75 + Math.min(capLvl, 220) * 0.0052;
      const sec = TECH_SECTORS[tech];

      if (sec === 0 && tech === K1_IDX) {
        // A.k1 Modern Mill / Tech Campus
        const h = 3.1 * sy;
        dummy.position.set(lot.x, h / 2, lot.z);
        dummy.rotation.set(0, lot.rot, 0);
        dummy.scale.set(sx, sy, sx);
        dummy.updateMatrix();
        meshAk1Wall.setMatrixAt(fid, dummy.matrix);

        col.setHex(IS_TECH ? (distress ? 0x475569 : 0x1d4ed8) : (distress ? 0x6b4f4f : 0xa64b3b));
        meshAk1Wall.setColorAt(fid, col);

        dummy.position.set(lot.x, h + 0.25, lot.z);
        dummy.scale.set(sx, 1, sx);
        dummy.updateMatrix();
        meshAk1Roof.setMatrixAt(fid, dummy.matrix);

        dummy.position.set(lot.x, h * 0.62, lot.z);
        dummy.scale.set(sx, 1, sx);
        dummy.updateMatrix();
        meshAk1Win.setMatrixAt(fid, dummy.matrix);

        const stH = IS_TECH ? 4.4 : 5.4;
        const stX = lot.x + Math.cos(lot.rot) * 1.15 * sx;
        const stZ = lot.z - Math.sin(lot.rot) * 1.15 * sx;
        dummy.position.set(stX, stH / 2 + 0.4, stZ);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        meshAk1Stack.setMatrixAt(fid, dummy.matrix);
        if (!ramp) activeChimneys.push({ x: stX, y: stH + 0.6, z: stZ });
      } else if (sec === 0) {
        // A.k0 Traditional Workshop
        const h = 1.75 * Math.min(sy, 1.35);
        dummy.position.set(lot.x, h / 2, lot.z);
        dummy.rotation.set(0, lot.rot, 0);
        dummy.scale.set(sx, Math.min(sy, 1.35), sx);
        dummy.updateMatrix();
        meshAk0Wall.setMatrixAt(fid, dummy.matrix);

        col.setHex(distress ? 0x9ca3af : 0xe9d8be);
        meshAk0Wall.setColorAt(fid, col);

        dummy.position.set(lot.x, h + 0.72, lot.z);
        dummy.rotation.set(0, lot.rot + Math.PI / 4, 0);
        dummy.scale.set(sx, 1, sx);
        dummy.updateMatrix();
        meshAk0Roof.setMatrixAt(fid, dummy.matrix);

        if (!distress) {
          dummy.position.set(lot.x, h * 0.56, lot.z);
          dummy.rotation.set(0, lot.rot, 0);
          dummy.scale.set(sx, 1, sx);
          dummy.updateMatrix();
          meshAk0Win.setMatrixAt(fid, dummy.matrix);
        }
      } else {
        // B.k0 Rest-of-Economy Commercial / Civic Building
        const h = 2.25 * Math.min(sy, 1.55);
        dummy.position.set(lot.x, h / 2, lot.z);
        dummy.rotation.set(0, lot.rot, 0);
        dummy.scale.set(sx, Math.min(sy, 1.55), sx);
        dummy.updateMatrix();
        meshBk0Wall.setMatrixAt(fid, dummy.matrix);

        col.setHex(distress ? 0x94a3b8 : 0xdde5dc);
        meshBk0Wall.setColorAt(fid, col);

        dummy.position.set(lot.x, h + 0.56, lot.z);
        dummy.rotation.set(0, lot.rot + Math.PI / 4, 0);
        dummy.scale.set(sx, 1, sx);
        dummy.updateMatrix();
        meshBk0Roof.setMatrixAt(fid, dummy.matrix);

        if (!distress) {
          dummy.position.set(lot.x, h * 0.45, lot.z);
          dummy.rotation.set(0, lot.rot, 0);
          dummy.scale.set(sx, 1, sx);
          dummy.updateMatrix();
          meshBk0Win.setMatrixAt(fid, dummy.matrix);
        }
      }

      if (ramp) {
        dummy.position.set(lot.x, 2.25, lot.z);
        dummy.rotation.set(0, lot.rot, 0);
        dummy.scale.set(sx, Math.max(1.0, sy * 0.9), sx);
        dummy.updateMatrix();
        meshScaffold.setMatrixAt(fid, dummy.matrix);
      }
      if (distress) {
        dummy.position.set(lot.x, 4.9, lot.z);
        dummy.rotation.set(0, 0, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        meshDistress.setMatrixAt(fid, dummy.matrix);
      }
    }

    [meshAk0Wall, meshAk0Roof, meshAk0Win, meshAk1Wall, meshAk1Roof, meshAk1Win, meshAk1Stack,
     meshBk0Wall, meshBk0Roof, meshBk0Win, meshScaffold, meshDistress].forEach((m) => {
      m.instanceMatrix.needsUpdate = true;
      if (m.instanceColor) m.instanceColor.needsUpdate = true;
    });

    // Update citizen destinations & colors
    for (let i = 0; i < N_AGENTS; i++) {
      const am = LAYOUT.agents[i];
      const st = fr.agents[i]; // [status, occ, emp, anx, thr, aware, cash, wage, wref, sw]
      const status = st[0], occ = st[1], emp = st[2], anx = st[3];
      const dist = LAYOUT.districts[am.r] || LAYOUT.districts[0];

      let tx = am.hx, tz = am.hz;
      const aAng = agentPhase[i];
      if (status === 1 && emp >= 0 && LAYOUT.firms[emp]) {
        const fl = LAYOUT.firms[emp];
        tx = fl.x + Math.cos(aAng) * 2.15;
        tz = fl.z + Math.sin(aAng) * 2.15;
      } else if (status === 2) {
        tx = dist.academy[0] + Math.cos(aAng) * 3.8;
        tz = dist.academy[1] + Math.sin(aAng) * 3.8;
      } else {
        tx = dist.plaza[0] + Math.cos(aAng) * (2.6 + (i % 5) * 0.95);
        tz = dist.plaza[1] + Math.sin(aAng) * (2.6 + (i % 5) * 0.95);
      }
      agentTarget[i * 2] = tx;
      agentTarget[i * 2 + 1] = tz;
      if (snapAgents) {
        agentPos[i * 2] = tx;
        agentPos[i * 2 + 1] = tz;
      }

      if (viewMode === "heat") {
        anxietyColor(anx, col);
      } else if (status === 0) {
        col.setHex(0xef4444); // Unemployed
      } else if (status === 2) {
        col.setHex(0xa855f7); // Retraining
      } else if (occ === K1_IDX) {
        col.setHex(0x06b6d4); // A.k1
      } else if (TECH_SECTORS[occ] === 0) {
        col.setHex(0xf59e0b); // A.k0
      } else {
        col.setHex(0x10b981); // B.k0
      }
      meshAgentBody.setColorAt(i, col);
    }
    if (meshAgentBody.instanceColor) meshAgentBody.instanceColor.needsUpdate = true;

    // Update district badges, mood rings, academy beacons & bank glow
    const loanNorm = Math.min(1.0, Math.log10(Math.max(1, kpi.loans + 1)) / 6.2);
    bankGoldMat.emissiveIntensity = 0.25 + loanNorm * 0.85;
    bankPulseMat.opacity = 0.14 + loanNorm * 0.35;

    const trainNorm = Math.min(1.0, kpi.train / Math.max(1, META.workers_total * 0.04));
    for (const ac of academyGlowMats) {
      ac.mat.emissiveIntensity = 0.22 + trainNorm * 1.15;
    }

    for (let r = 0; r < N_DIST; r++) {
      const rs = fr.regions[r];
      if (!rs) continue;
      anxietyColor(rs.anx * 100, col);
      districtMoodRings[r].material.color.copy(col);
      districtMoodRings[r].material.opacity = 0.28 + Math.min(0.55, rs.anx * 0.85);
      districtResistRings[r].material.opacity = rs.resist > 0.01 ? Math.min(0.85, rs.resist * 1.4) : 0.0;

      const pin = pinEls[r];
      if (pin) {
        const resTag = rs.resist > 0.02 ? ` · ⚠抵制` : "";
        pin.el.innerHTML =
          `<strong>地区 ${r}</strong>` +
          `<div class="pin-sub">k1 ${(rs.k1_share * 100).toFixed(0)}% · 失业 ${(rs.unemp * 100).toFixed(1)}% · 焦虑 ${rs.anx.toFixed(2)}${resTag}</div>`;
      }
    }
    bankPin.innerHTML =
      `<strong class="pin-bank">🏛 中央银行</strong>` +
      `<div class="pin-sub">信贷 ${Math.round(kpi.loans).toLocaleString()} · 产率 ${kpi.prod_a.toFixed(1)}×</div>`;

    // Opinion wave strength
    const meanAware = fr.regions.reduce((s, r) => s + (r.aware || 0), 0) / Math.max(1, fr.regions.length);
    const wavePower = Math.max(meanAware, kpi.online || 0);
    opinionGrp.visible = showWaves && wavePower > 0.02;
    const isOnline = (kpi.online || 0) > 0.05;
    for (const arc of opinionArcs) {
      arc.lineMat.color.setHex(isOnline ? 0xe879f9 : 0x38bdf8);
      arc.lineMat.opacity = 0.12 + Math.min(0.68, wavePower * 0.72);
      arc.orbMat.color.setHex(isOnline ? 0x22d3ee : 0xfde047);
    }

    refreshInspector();
  }

  // ---------- Inspector Panel ----------
  const inspEl = document.getElementById("inspector");
  const inspTitle = document.getElementById("insp-title");
  const inspBody = document.getElementById("insp-body");

  function refreshInspector() {
    if (!selected) {
      inspEl.classList.remove("open");
      selRing.visible = false;
      return;
    }
    const fr = FRAMES[curIdx];
    inspEl.classList.add("open");
    selRing.visible = true;

    if (selected.kind === "firm") {
      const fid = selected.id;
      const lot = LAYOUT.firms[fid];
      const fRow = activeFirmMap.get(fid);
      selRing.position.set(lot.x, 0.22, lot.z);
      selRing.scale.set(2.3, 2.3, 1);
      inspTitle.textContent = `🏭 厂商 #${fid} (地区 ${lot.r})`;
      if (!fRow) {
        inspBody.innerHTML =
          `<div class="insp-row"><span class="insp-k">经营状态</span><span class="insp-v" style="color:#f87171">已退出 / 停产</span></div>` +
          `<div class="insp-hint">该厂址在当前月份未存活，拖动时间轴可回看其转型或退出历程。</div>`;
        return;
      }
      const [, tech, capLvl, ramp, distress, hc, wageOffer, price] = fRow;
      const tName = TECH_KEYS[tech] || `T${tech}`;
      const statusTxt = ramp ? "🏗 组织改造期 (脚手架)" : (distress ? "⚠ 财务承压" : "✅ 正常生产");
      inspBody.innerHTML =
        `<div class="insp-row"><span class="insp-k">采用技术</span><span class="insp-v">${tName}</span></div>` +
        `<div class="insp-row"><span class="insp-k">当前状态</span><span class="insp-v">${statusTxt}</span></div>` +
        `<div class="insp-row"><span class="insp-k">在职员工数</span><span class="insp-v">${hc} 人</span></div>` +
        `<div class="insp-row"><span class="insp-k">资本规模指数</span><span class="insp-v">${capLvl}%</span></div>` +
        `<div class="insp-row"><span class="insp-k">挂牌月薪</span><span class="insp-v">${wageOffer.toFixed(1)}</span></div>` +
        `<div class="insp-row"><span class="insp-k">商品出厂价</span><span class="insp-v">${price.toFixed(1)}</span></div>` +
        `<div class="insp-hint">全部数值来自 core/ 实时确定性状态帧（无脚本伪造）。</div>`;
    } else {
      const slot = selected.id;
      const am = LAYOUT.agents[slot];
      const st = fr.agents[slot];
      const [status, occ, emp, anx, thr, aware, cash, wage, wref, switches] = st;
      const age = st.length > 10 ? st[10] : null;
      const deps = st.length > 11 ? st[11] : 0;
      const tenY = st.length > 12 ? st[12] : 0;
      const relDep = st.length > 13 ? st[13] : 0;
      const isRef = st.length > 14 ? st[14] : 0;
      const stLabel = status === 1 ? (isRef ? "在职 · 社交内推" : "在职 · 公开应聘") : (status === 2 ? "再培训中" : "失业求职");
      const stColor = status === 1 ? "#34d399" : (status === 2 ? "#c084fc" : "#f87171");
      const barCol = anx >= 65 ? "#ef4444" : (anx >= 35 ? "#f59e0b" : "#38bdf8");
      const rdCol = relDep >= 20 ? "#fb923c" : "#cbd5e1";
      selRing.scale.set(0.85, 0.85, 1);
      inspTitle.textContent = `🧍 工人 #${am.id} (地区 ${am.r})`;
      const lifeRow = age !== null
        ? `<div class="insp-row"><span class="insp-k">年龄 / 家庭 / 工龄</span><span class="insp-v">${age}岁 · 抚养${deps}人 · ${tenY}年</span></div>`
        : "";
      const traitStr = (am.pb !== undefined)
        ? `β=${am.pb} · 适应${am.ad} · 乐观${am.opt}`
        : `乐观 ${am.opt} · 注意力 ${am.att}`;
      inspBody.innerHTML =
        lifeRow +
        `<div class="insp-row"><span class="insp-k">就业与渠道</span><span class="insp-v" style="color:${stColor}">${stLabel}</span></div>` +
        `<div class="insp-row"><span class="insp-k">当前职业 / 雇主</span><span class="insp-v">${TECH_KEYS[occ]} ${emp >= 0 ? "· #" + emp : ""}</span></div>` +
        `<div class="insp-row"><span class="insp-k">现金储蓄</span><span class="insp-v">${cash.toFixed(1)}</span></div>` +
        `<div class="insp-row"><span class="insp-k">月薪 / 参照工资</span><span class="insp-v">${wage.toFixed(1)} / ${wref.toFixed(1)}</span></div>` +
        `<div class="insp-row"><span class="insp-k">同辈相对剥夺</span><span class="insp-v" style="color:${rdCol}">${relDep}% ${relDep >= 20 ? "(低于朋友圈)" : ""}</span></div>` +
        `<div class="insp-row"><span class="insp-k">知晓 / 技术威胁</span><span class="insp-v">${aware ? "已听说" : "未听闻"} · 威胁 ${thr}%</span></div>` +
        `<div class="insp-row"><span class="insp-k">实时焦虑指数</span><span class="insp-v" style="color:${barCol}">${anx}%</span></div>` +
        `<div class="bar-track"><div class="bar-fill" style="width:${anx}%;background:${barCol}"></div></div>` +
        `<div class="insp-row" style="margin-top:4px"><span class="insp-k">决策画像 (${switches}次转行)</span><span class="insp-v">${traitStr}</span></div>` +
        `<div class="insp-hint">融合生命周期、当下偏好 β、工龄惯性、同辈比较与朋友内推的纯规则个体。</div>`;
    }
  }

  document.getElementById("insp-close").onclick = () => { selected = null; refreshInspector(); };

  // ---------- Lighting Presets ----------
  const LIGHTS = [
    {
      label: "☀ 白昼", bg: 0xcce4f7, fog: 0xd6e8f6, fogD: 0.0020,
      sunCol: 0xfff5e4, sunInt: 1.38, sunPos: [95, 135, 78],
      hemiSky: 0xaad8ff, hemiGnd: 0x456b3a, hemiInt: 0.78,
      winGlow: 0.25, bulbGlow: 0.2, starOp: 0.0, cloudOp: 0.82, exp: 1.08
    },
    {
      label: "🌅 黄昏", bg: 0x3b2f4d, fog: 0x4d3a54, fogD: 0.0025,
      sunCol: 0xffa657, sunInt: 1.48, sunPos: [130, 42, -65],
      hemiSky: 0x9b82c4, hemiGnd: 0x2c352d, hemiInt: 0.62,
      winGlow: 0.92, bulbGlow: 1.45, starOp: 0.35, cloudOp: 0.55, exp: 1.04
    },
    {
      label: "🌙 夜景", bg: 0x091020, fog: 0x0d172b, fogD: 0.0028,
      sunCol: 0x7aa4e8, sunInt: 0.58, sunPos: [-75, 110, 85],
      hemiSky: 0x2a406b, hemiGnd: 0x111827, hemiInt: 0.48,
      winGlow: 1.45, bulbGlow: 2.2, starOp: 0.95, cloudOp: 0.14, exp: 1.12
    }
  ];

  function applyLighting(i) {
    lightIdx = i % LIGHTS.length;
    const L = LIGHTS[lightIdx];
    document.getElementById("btn-light").textContent = L.label;
    scene.background.setHex(L.bg);
    fog.color.setHex(L.fog);
    fog.density = L.fogD;
    sunLight.color.setHex(L.sunCol);
    sunLight.intensity = L.sunInt;
    sunLight.position.set(...L.sunPos);
    hemiLight.color.setHex(L.hemiSky);
    hemiLight.groundColor.setHex(L.hemiGnd);
    hemiLight.intensity = L.hemiInt;
    ak0WinMat.emissiveIntensity = L.winGlow;
    bk0WinMat.emissiveIntensity = L.winGlow * 0.9;
    ak1WinMat.emissiveIntensity = IS_TECH ? Math.max(0.65, L.winGlow * 1.15) : Math.max(0.38, L.winGlow);
    bulbMat.emissiveIntensity = L.bulbGlow;
    starMat.opacity = L.starOp;
    cloudMat.opacity = L.cloudOp;
    renderer.toneMappingExposure = L.exp;
  }

  // ---------- Camera Presets ----------
  function flyTo(pos, tgt, activeId) {
    autoTour = false;
    camAnim = {
      p0: camera.position.clone(), p1: new THREE.Vector3(...pos),
      t0: controls.target.clone(), t1: new THREE.Vector3(...tgt),
      prog: 0
    };
    ["cam-over", "cam-d0", "cam-bank", "cam-tour"].forEach((id) => {
      document.getElementById(id).classList.toggle("active", id === activeId);
    });
  }

  document.getElementById("cam-over").onclick = () => flyTo([112, 92, 134], [0, 2, 0], "cam-over");
  document.getElementById("cam-d0").onclick = () => {
    const d = LAYOUT.districts[0];
    flyTo([d.cx + 34, 28, d.cz + 38], [d.cx, 1.5, d.cz], "cam-d0");
  };
  document.getElementById("cam-bank").onclick = () => flyTo([26, 22, 32], [0, 3.5, 0], "cam-bank");
  document.getElementById("cam-tour").onclick = () => {
    autoTour = !autoTour;
    camAnim = null;
    ["cam-over", "cam-d0", "cam-bank", "cam-tour"].forEach((id) => {
      document.getElementById(id).classList.toggle("active", autoTour ? id === "cam-tour" : false);
    });
  };

  // ---------- Mode & Playback Controls ----------
  document.getElementById("mode-occ").onclick = () => {
    viewMode = "occ";
    document.getElementById("mode-occ").classList.add("active");
    document.getElementById("mode-heat").classList.remove("active");
    updateLegend(); applyFrame(curIdx, false);
  };
  document.getElementById("mode-heat").onclick = () => {
    viewMode = "heat";
    document.getElementById("mode-heat").classList.add("active");
    document.getElementById("mode-occ").classList.remove("active");
    updateLegend(); applyFrame(curIdx, false);
  };
  document.getElementById("btn-waves").onclick = (e) => {
    showWaves = !showWaves;
    e.currentTarget.classList.toggle("active", showWaves);
    applyFrame(curIdx, false);
  };
  document.getElementById("btn-light").onclick = () => applyLighting(lightIdx + 1);

  const btnPlay = document.getElementById("btn-play");
  btnPlay.onclick = () => {
    playing = !playing;
    btnPlay.textContent = playing ? "⏸ 暂停" : "▶ 播放";
  };
  document.getElementById("btn-speed").onclick = (e) => {
    speedIdx = (speedIdx + 1) % SPEEDS.length;
    e.currentTarget.textContent = `${SPEEDS[speedIdx]}×`;
  };
  scrubber.oninput = () => {
    playing = false;
    btnPlay.textContent = "▶ 播放";
    applyFrame(parseInt(scrubber.value, 10), false);
  };

  // ---------- Raycasting Click-to-Inspect ----------
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let downX = 0, downY = 0;

  renderer.domElement.addEventListener("pointerdown", (e) => {
    downX = e.clientX; downY = e.clientY;
    autoTour = false;
    camAnim = null;
  });

  renderer.domElement.addEventListener("pointerup", (e) => {
    if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);

    const agentHits = raycaster.intersectObjects([meshAgentBody, meshAgentHead], false);
    if (agentHits.length > 0 && agentHits[0].instanceId !== undefined) {
      selected = { kind: "agent", id: agentHits[0].instanceId };
      refreshInspector();
      return;
    }
    const firmHits = raycaster.intersectObjects(
      [meshAk1Wall, meshAk1Roof, meshAk0Wall, meshAk0Roof, meshBk0Wall, meshBk0Roof], false
    );
    if (firmHits.length > 0 && firmHits[0].instanceId !== undefined) {
      selected = { kind: "firm", id: firmHits[0].instanceId };
      refreshInspector();
      return;
    }
  });

  // Initialize starting frame & lighting
  applyLighting(0);
  applyFrame(curIdx, true);

  // ---------- Main 60 FPS Animation Loop ----------
  const clock = new THREE.Clock();
  const projVec = new THREE.Vector3();
  let elapsed = 0;

  function animate() {
    requestAnimationFrame(animate);
    const dt = Math.min(clock.getDelta(), 0.08);
    elapsed += dt;

    // Advance simulation timeline
    if (playing && FRAMES.length > 1) {
      frameAccum += dt * 4.5 * SPEEDS[speedIdx];
      if (frameAccum >= 1.0) {
        const adv = Math.floor(frameAccum);
        frameAccum -= adv;
        const nxt = (curIdx + adv) % FRAMES.length;
        applyFrame(nxt, false);
      }
    }

    // Smooth camera preset transition or auto-orbit tour
    if (camAnim) {
      camAnim.prog = Math.min(1, camAnim.prog + dt * 2.1);
      const ease = 1 - Math.pow(1 - camAnim.prog, 3);
      camera.position.lerpVectors(camAnim.p0, camAnim.p1, ease);
      controls.target.lerpVectors(camAnim.t0, camAnim.t1, ease);
      if (camAnim.prog >= 1) camAnim = null;
    } else if (autoTour) {
      const ang = elapsed * 0.16;
      camera.position.x = Math.cos(ang) * 136;
      camera.position.z = Math.sin(ang) * 136;
      camera.position.y = 78 + Math.sin(elapsed * 0.35) * 14;
      controls.target.lerp(new THREE.Vector3(0, 2, 0), 0.05);
    }
    controls.update();

    // Pulse distress gems & ramp-up scaffolding
    distMat.emissiveIntensity = 0.72 + 0.45 * Math.sin(elapsed * 5.0);
    scafMat.opacity = 0.70 + 0.25 * Math.sin(elapsed * 3.5);

    // Animate shimmering river height
    waterMesh.position.y = -0.58 + Math.sin(elapsed * 1.9) * 0.06;

    // Rotate bank crown & academy beacons
    bankCrown.rotation.y = elapsed * 0.9;
    bankCrown.position.y = 10.6 + Math.sin(elapsed * 2.2) * 0.32;
    const bpScale = 1.0 + 0.09 * Math.sin(elapsed * 2.5);
    bankPulseRing.scale.set(bpScale, bpScale, 1);

    for (const ac of academyGlowMats) {
      ac.mesh.rotation.y = elapsed * 1.4;
      ac.mesh.position.y = 5.2 + Math.sin(elapsed * 2.6) * 0.22;
    }

    // Drift clouds gently
    for (const c of clouds) {
      c.g.position.x += c.spd * dt;
      if (c.g.position.x > 145) c.g.position.x = -145;
    }

    // Animate rising 3D smoke puffs from active A.k1 chimneys
    const nChim = activeChimneys.length;
    for (let i = 0; i < MAX_SMOKE; i++) {
      if (nChim === 0) {
        smokeMesh.setMatrixAt(i, HIDE_MAT);
        continue;
      }
      const p = smokePuffs[i];
      p.age = (p.age + dt * p.spd) % 1.0;
      const ch = activeChimneys[i % nChim];
      const rise = p.age * (IS_TECH ? 4.5 : 8.5);
      const s = (0.45 + p.age * (IS_TECH ? 0.9 : 1.75)) * (1.0 - p.age * 0.35);
      dummy.position.set(
        ch.x + p.age * p.driftX * 3.0,
        ch.y + rise,
        ch.z + p.age * p.driftZ * 3.0
      );
      dummy.rotation.set(elapsed + i, elapsed * 0.6, 0);
      dummy.scale.set(s, s, s);
      dummy.updateMatrix();
      smokeMesh.setMatrixAt(i, dummy.matrix);
    }
    smokeMesh.instanceMatrix.needsUpdate = true;

    // Animate 640 3D citizens walking smoothly between home & work/academy/plaza
    const fr = FRAMES[curIdx];
    const lerpK = Math.min(1.0, dt * 3.4);
    for (let i = 0; i < N_AGENTS; i++) {
      const am = LAYOUT.agents[i];
      const st = fr.agents[i];
      const status = st[0], anx = st[3];
      // Periodic living commute sway between home and workplace when employed
      const commute = status === 1 ? (0.5 + 0.5 * Math.sin(elapsed * 0.42 + agentPhase[i])) : 1.0;
      const wFactor = status === 1 ? (0.72 + 0.28 * commute) : 1.0;
      const goalX = am.hx + (agentTarget[i * 2] - am.hx) * wFactor;
      const goalZ = am.hz + (agentTarget[i * 2 + 1] - am.hz) * wFactor;

      const px = agentPos[i * 2] + (goalX - agentPos[i * 2]) * lerpK;
      const pz = agentPos[i * 2 + 1] + (goalZ - agentPos[i * 2 + 1]) * lerpK;
      agentPos[i * 2] = px;
      agentPos[i * 2 + 1] = pz;

      const panicBoost = (viewMode === "heat" && anx >= 60) ? 1.24 : 1.0;
      const strideRate = agentSpeed[i] * (status === 0 && anx > 50 ? 1.85 : 1.0);
      const bob = Math.abs(Math.sin(elapsed * strideRate + agentPhase[i])) * 0.24;

      dummy.position.set(px, 0.58 * panicBoost + bob, pz);
      dummy.rotation.set(0, agentPhase[i], 0);
      dummy.scale.set(panicBoost, panicBoost, panicBoost);
      dummy.updateMatrix();
      meshAgentBody.setMatrixAt(i, dummy.matrix);

      dummy.position.set(px, 1.38 * panicBoost + bob, pz);
      dummy.updateMatrix();
      meshAgentHead.setMatrixAt(i, dummy.matrix);

      if (selected && selected.kind === "agent" && selected.id === i) {
        selRing.position.set(px, 0.16, pz);
      }
    }
    meshAgentBody.instanceMatrix.needsUpdate = true;
    meshAgentHead.instanceMatrix.needsUpdate = true;

    // Pulse selection ring
    if (selRing.visible) {
      selRing.rotation.z = elapsed * 1.5;
    }

    // Animate opinion wave orbs
    if (opinionGrp.visible) {
      for (const arc of opinionArcs) {
        const u = (elapsed * 0.32 + arc.offset) % 1.0;
        arc.curve.getPoint(u, arc.orb.position);
      }
    }

    // Pulse resistance rings
    for (let r = 0; r < N_DIST; r++) {
      const rr = districtResistRings[r];
      if (rr.material.opacity > 0.01) {
        const sc = 1.0 + ((elapsed * 0.9 + r * 0.3) % 1.0) * 0.85;
        rr.scale.set(sc, sc, 1);
      }
    }

    // Project 2D district & bank badges
    const w = stage.clientWidth, h = stage.clientHeight;
    for (const pin of pinEls) {
      projVec.copy(pin.pos).project(camera);
      if (projVec.z > 1.0) {
        pin.el.style.opacity = "0";
      } else {
        const sx = (projVec.x * 0.5 + 0.5) * w;
        const sy = (-projVec.y * 0.5 + 0.5) * h;
        pin.el.style.left = `${sx}px`;
        pin.el.style.top = `${sy}px`;
        pin.el.style.opacity = (sx > 30 && sx < w - 30 && sy > 50 && sy < h - 60) ? "1" : "0";
      }
    }

    renderer.render(scene, camera);
  }

  window.addEventListener("resize", () => {
    const w = stage.clientWidth, h = Math.max(1, stage.clientHeight);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  });

  animate();
})();
</script>
</body>
</html>
"""


def render_3d_sandbox(bundle: dict, height: int = 700) -> None:
    """Embed the interactive Three.js 3D living micro-town sandbox in Streamlit."""
    three_js, orbit_js = _three_bundle()
    theme = _era_theme(bundle.get("meta", {}).get("name", ""))
    init_frame = _pick_initial_frame(bundle)

    # Escape closing script tags safely for inline HTML embedding
    scene_json = json.dumps(bundle, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    theme_json = json.dumps(theme, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")

    html = (
        _HTML_TEMPLATE
        .replace("__SCENE_JSON__", scene_json)
        .replace("__THEME_JSON__", theme_json)
        .replace("__INIT_FRAME__", str(init_frame))
        .replace("__THREE_JS__", three_js)
        .replace("__ORBIT_JS__", orbit_js)
    )
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height, scrolling=False)
