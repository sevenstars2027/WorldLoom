"""Interactive Offline Three.js 3D Planet Earth Heatmap & IO/Trade Propagation Visualizer.

Renders the 13-economy x 8-sector GlobalWorld (`core/global_grid.py`) with:
  - Procedural crisp 2048x1024 vector-drawn world map texture (zero external CDN textures)
  - Fresnel atmospheric glow halo + starfield
  - 13 raised 3D country pillars colored/scaled by live employment shock, AI adoption, or anxiety
  - Animated 3D great-circle OECD ICIO bilateral trade & supply-chain propagation arcs
  - Click-to-inspect country panel with 8-sector breakdown & explicit O*NET confidence badge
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


def _extract_top_trade_links(table: dict, top_k: int = 26) -> list[dict]:
    mat = table["country_trade_bn"]
    C = int(table["n_countries"])
    pairs = []
    for i in range(C):
        for j in range(i + 1, C):
            flow = float(mat[i][j]) + float(mat[j][i])
            if flow > 1.0:
                pairs.append({"a": i, "b": j, "flow": round(flow, 1)})
    pairs.sort(key=lambda x: x["flow"], reverse=True)
    return pairs[:top_k]


_GLOBE_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden; background: #050a18;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    user-select: none;
  }
  #stage { position: relative; width: 100%; height: 100%; overflow: hidden; border-radius: 12px; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  canvas:active { cursor: grabbing; }

  .glass {
    background: rgba(9, 17, 36, 0.80);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(56, 189, 248, 0.24);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.55);
    color: #f8fafc;
  }

  #hud-top {
    position: absolute; top: 10px; left: 10px; right: 10px; z-index: 20;
    display: flex; justify-content: space-between; align-items: flex-start; gap: 8px;
    pointer-events: none;
  }
  #hud-left { pointer-events: auto; flex: 1 1 auto; min-width: 0; max-width: 560px; border-radius: 12px; padding: 8px 12px; }
  .title-row { display: flex; align-items: baseline; gap: 8px; margin-bottom: 6px; flex-wrap: wrap; }
  .scene-title { font-size: 13.5px; font-weight: 700; color: #f8fafc; }
  .year-pill {
    font-size: 13px; font-weight: 800; color: #38bdf8;
    background: rgba(56, 189, 248, 0.14); border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 1px 8px; border-radius: 999px; font-variant-numeric: tabular-nums;
  }
  .kpi-grid { display: flex; flex-wrap: wrap; gap: 5px; }
  .kpi-chip {
    background: rgba(15, 29, 58, 0.78); border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 7px; padding: 3px 7px; min-width: 68px;
  }
  .kpi-lbl { font-size: 9.5px; color: #94a3b8; }
  .kpi-val { font-size: 12.5px; font-weight: 700; color: #f1f5f9; font-variant-numeric: tabular-nums; margin-top: 1px; }
  .kpi-val.cyan { color: #38bdf8; }
  .kpi-val.amber { color: #fbbf24; }
  .kpi-val.red { color: #f87171; }
  .kpi-val.green { color: #34d399; }

  #hud-right { pointer-events: auto; flex: 0 0 auto; display: flex; flex-direction: column; gap: 5px; align-items: flex-end; }
  .btn-group { display: flex; gap: 3px; padding: 3px; border-radius: 9px; }
  .hud-btn {
    border: 1px solid transparent; background: transparent; color: #cbd5e1;
    font-size: 11px; font-weight: 600; padding: 4px 8px; border-radius: 6px;
    cursor: pointer; transition: all 0.15s; white-space: nowrap;
  }
  .hud-btn:hover { background: rgba(148, 163, 184, 0.18); color: #fff; }
  .hud-btn.active { background: rgba(56, 189, 248, 0.24); color: #7dd3fc; border-color: rgba(56, 189, 248, 0.55); }

  #labels-layer { position: absolute; inset: 0; pointer-events: none; z-index: 10; overflow: hidden; }
  .c-pin {
    position: absolute; transform: translate(-50%, -100%);
    background: rgba(9, 17, 36, 0.78); border: 1px solid rgba(56, 189, 248, 0.32);
    border-radius: 7px; padding: 2px 6px; color: #f8fafc;
    font-size: 10px; line-height: 1.2; white-space: nowrap;
    pointer-events: auto; cursor: pointer;
    box-shadow: 0 3px 10px rgba(0,0,0,0.45);
  }
  .c-pin:hover { border-color: #38bdf8; background: rgba(15, 34, 68, 0.92); }
  .c-pin .sub { color: #94a3b8; font-size: 9.5px; }
  .c-pin .low { color: #fbbf24; }

  #inspector {
    position: absolute; right: 10px; top: 96px; z-index: 25;
    width: 282px; max-height: 440px; overflow-y: auto; border-radius: 12px; padding: 11px 13px;
    display: none;
  }
  #inspector.open { display: block; }
  .insp-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; padding-bottom: 5px; border-bottom: 1px solid rgba(148, 163, 184, 0.2); }
  .insp-title { font-size: 13px; font-weight: 700; }
  .insp-close { background: rgba(148, 163, 184, 0.16); border: none; color: #cbd5e1; width: 22px; height: 22px; border-radius: 6px; cursor: pointer; }
  .conf-badge { font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 6px; display: inline-block; margin-bottom: 6px; }
  .conf-high { background: rgba(16, 185, 129, 0.2); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.4); }
  .conf-low { background: rgba(245, 158, 11, 0.2); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.45); }
  .insp-row { display: flex; justify-content: space-between; font-size: 11px; padding: 2.5px 0; border-bottom: 1px dashed rgba(148, 163, 184, 0.12); }
  .insp-k { color: #94a3b8; }
  .insp-v { color: #f1f5f9; font-weight: 600; font-variant-numeric: tabular-nums; }
  .sec-bar-row { margin-top: 5px; font-size: 10.5px; }
  .sec-bar-head { display: flex; justify-content: space-between; color: #cbd5e1; margin-bottom: 2px; }
  .bar-bg { height: 5px; background: rgba(148, 163, 184, 0.18); border-radius: 99px; overflow: hidden; }
  .bar-fg { height: 100%; border-radius: 99px; }

  #hud-bottom {
    position: absolute; left: 10px; right: 10px; bottom: 10px; z-index: 20;
    border-radius: 12px; padding: 8px 13px; display: flex; flex-direction: column; gap: 6px;
  }
  .tl-row { display: flex; align-items: center; gap: 9px; }
  #btn-play { background: #0284c7; color: #fff; border: none; border-radius: 7px; padding: 5px 11px; font-size: 11.5px; font-weight: 700; cursor: pointer; min-width: 68px; }
  #scrubber { flex: 1; accent-color: #38bdf8; cursor: pointer; }
  .leg-row { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px; font-size: 10.5px; color: #cbd5e1; }
  .lg { display: inline-flex; align-items: center; gap: 4px; margin-right: 8px; }
  .dot { width: 8px; height: 8px; border-radius: 2px; display: inline-block; }
  .meta-txt { color: #94a3b8; font-family: ui-monospace, monospace; font-size: 10px; }
</style>
</head>
<body>
<div id="stage">
  <div id="labels-layer"></div>

  <div id="hud-top">
    <div id="hud-left" class="glass">
      <div class="title-row">
        <span class="scene-title">🌍 全球 3D 经济沙盘 · 13 经济体 × 8 行业 (OECD ICIO + O*NET)</span>
        <span class="year-pill" id="ui-year">2026.9 年</span>
      </div>
      <div class="kpi-grid">
        <div class="kpi-chip"><div class="kpi-lbl">全球 AI 渗透</div><div class="kpi-val cyan" id="k-ad">0.0%</div></div>
        <div class="kpi-chip"><div class="kpi-lbl">全球失业率</div><div class="kpi-val red" id="k-un">0.0%</div></div>
        <div class="kpi-chip"><div class="kpi-lbl">全球均值焦虑</div><div class="kpi-val amber" id="k-an">0.00</div></div>
        <div class="kpi-chip"><div class="kpi-lbl">产出指数</div><div class="kpi-val green" id="k-ou">1.00×</div></div>
        <div class="kpi-chip"><div class="kpi-lbl">AI 成本指数</div><div class="kpi-val cyan" id="k-co">1.00</div></div>
        <div class="kpi-chip"><div class="kpi-lbl">劳动守恒</div><div class="kpi-val green" id="k-re">0 ✓</div></div>
      </div>
    </div>

    <div id="hud-right">
      <div class="btn-group glass">
        <button class="hud-btn active" id="m-squeeze">⚡ 就业冲击</button>
        <button class="hud-btn" id="m-adopt">🤖 AI 渗透</button>
        <button class="hud-btn" id="m-anx">😰 国民焦虑</button>
      </div>
      <div class="btn-group glass">
        <button class="hud-btn active" id="btn-arcs">🕸 贸易传导弧</button>
        <button class="hud-btn active" id="btn-spin">🌐 自转</button>
        <button class="hud-btn" id="btn-usa">🇺🇸 美国</button>
        <button class="hud-btn" id="btn-asia">🌏 亚太</button>
        <button class="hud-btn" id="btn-eu">🇪🇺 欧洲</button>
      </div>
    </div>
  </div>

  <div id="inspector" class="glass">
    <div class="insp-head">
      <span class="insp-title" id="insp-title">国家详情</span>
      <button class="insp-close" id="insp-close">✕</button>
    </div>
    <div id="insp-body"></div>
  </div>

  <div id="hud-bottom" class="glass">
    <div class="tl-row">
      <button id="btn-play">▶ 播放</button>
      <input type="range" id="scrubber" min="0" max="1" value="0" step="1" />
    </div>
    <div class="leg-row">
      <div>
        <span class="lg"><i class="dot" style="background:#22d3ee"></i>低冲击 / 早期</span>
        <span class="lg"><i class="dot" style="background:#facc15"></i>中度渗透 / 传导中</span>
        <span class="lg"><i class="dot" style="background:#f97316"></i>较高结构冲击</span>
        <span class="lg"><i class="dot" style="background:#ef4444"></i>高冲击热区</span>
        <span class="lg"><i class="dot" style="background:#38bdf8"></i>OECD ICIO 贸易链弧</span>
      </div>
      <div class="meta-txt" id="ui-meta">点击任意国家立柱或标签查看 8 行业详情 · 非美国家标注低可信度</div>
    </div>
  </div>
</div>

<script id="wl-globe-data" type="application/json">__GLOBE_JSON__</script>
<script>__THREE_JS__</script>
<script>__ORBIT_JS__</script>
<script>
(function () {
  "use strict";
  const stage = document.getElementById("stage");
  const DATA = JSON.parse(document.getElementById("wl-globe-data").textContent);
  const COUNTRIES = DATA.countries;
  const SECTORS = DATA.sectors;
  const FRAMES = DATA.frames;
  const TRADE = DATA.trade_links;
  const START_Y = DATA.start_year;
  const S = SECTORS.length;
  const C = COUNTRIES.length;
  const R = 30.0;

  document.getElementById("ui-meta").textContent =
    `cfg=${DATA.cfg_hash.slice(0, 8)} · seed=${DATA.seed} · self_iter=${DATA.self_iter} · 点击任意国家立柱查看 8 行业`;

  // ---------- Procedural Offline World Map Canvas Texture ----------
  function makeEarthTexture() {
    const cv = document.createElement("canvas");
    cv.width = 2048; cv.height = 1024;
    const ctx = cv.getContext("2d");

    // Deep stylized ocean gradient
    const grad = ctx.createLinearGradient(0, 0, 0, cv.height);
    grad.addColorStop(0, "#0b1c36");
    grad.addColorStop(0.5, "#0d2748");
    grad.addColorStop(1, "#09172e");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, cv.width, cv.height);

    // Subtle lat/lon graticule
    ctx.strokeStyle = "rgba(56, 189, 248, 0.11)";
    ctx.lineWidth = 1;
    for (let lon = -180; lon <= 180; lon += 15) {
      const x = ((lon + 180) / 360) * cv.width;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cv.height); ctx.stroke();
    }
    for (let lat = -75; lat <= 75; lat += 15) {
      const y = ((90 - lat) / 180) * cv.height;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cv.width, y); ctx.stroke();
    }

    // Simplified vector continent polygons [lon, lat]
    const polys = [
      // North America
      [[-168,66],[-140,70],[-95,70],[-64,60],[-55,52],[-66,44],[-76,35],[-81,25],[-90,29],[-97,26],[-96,19],[-84,10],[-78,8],[-88,14],[-105,20],[-112,24],[-117,32],[-124,41],[-132,54],[-152,60]],
      // Greenland
      [[-52,60],[-42,60],[-20,70],[-22,82],[-55,81],[-60,72]],
      // South America
      [[-78,9],[-62,11],[-50,2],[-35,-6],[-39,-18],[-48,-28],[-58,-38],[-67,-54],[-74,-48],[-71,-30],[-71,-18],[-81,-5]],
      // Europe
      [[-10,36],[-9,43],[-2,43],[2,51],[8,54],[10,58],[5,61],[18,69],[30,70],[42,66],[48,52],[40,45],[28,41],[22,37],[16,38],[12,44],[4,43],[-5,36]],
      // UK & Ireland
      [[-6,50],[2,51],[0,56],[-5,58],[-7,54]],
      // Africa
      [[-17,15],[-6,35],[11,37],[25,32],[33,31],[43,12],[51,11],[41,-2],[40,-15],[33,-26],[20,-35],[15,-26],[12,-6],[8,4],[-8,5],[-16,12]],
      // Asia
      [[27,41],[40,44],[50,40],[55,25],[60,25],[68,24],[77,8],[85,20],[92,22],[99,13],[104,2],[109,12],[108,21],[121,24],[122,31],[120,38],[127,35],[129,40],[135,44],[142,54],[162,60],[178,66],[140,72],[100,74],[68,70],[55,66],[44,58],[38,48]],
      // Japan
      [[130,32],[136,34],[141,38],[144,44],[140,42],[135,36]],
      // Indonesia / Maritime SE Asia
      [[96,5],[105,-6],[115,-8],[118,2],[109,2],[100,-1]],
      // Australia
      [[114,-22],[122,-17],[131,-12],[136,-12],[142,-11],[146,-18],[153,-28],[150,-37],[141,-38],[135,-34],[125,-33],[115,-34],[113,-26]],
      // New Zealand
      [[167,-46],[172,-43],[178,-37],[174,-36],[170,-42]]
    ];

    ctx.fillStyle = "#193850";
    ctx.strokeStyle = "rgba(56, 189, 248, 0.58)";
    ctx.lineWidth = 2.2;
    for (const poly of polys) {
      ctx.beginPath();
      poly.forEach(([lon, lat], idx) => {
        const x = ((lon + 180) / 360) * cv.width;
        const y = ((90 - lat) / 180) * cv.height;
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    const tex = new THREE.CanvasTexture(cv);
    tex.anisotropy = 8;
    tex.encoding = THREE.sRGBEncoding;
    return tex;
  }

  function latLonToVec3(lat, lon, radius) {
    const phi = (90 - lat) * (Math.PI / 180);
    const theta = (lon + 180) * (Math.PI / 180);
    return new THREE.Vector3(
      -radius * Math.sin(phi) * Math.cos(theta),
      radius * Math.cos(phi),
      radius * Math.sin(phi) * Math.sin(theta)
    );
  }

  // ---------- Scene, Renderer, Camera ----------
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(stage.clientWidth, stage.clientHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  renderer.outputEncoding = THREE.sRGBEncoding;
  stage.insertBefore(renderer.domElement, stage.firstChild);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x050a18);

  const camera = new THREE.PerspectiveCamera(42, stage.clientWidth / Math.max(1, stage.clientHeight), 0.5, 600);
  camera.position.set(10, 38, 86);

  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.minDistance = 42;
  controls.maxDistance = 165;
  controls.enablePan = false;

  // Lights
  scene.add(new THREE.AmbientLight(0x88b4e6, 0.95));
  const dirLight = new THREE.DirectionalLight(0xffffff, 1.15);
  dirLight.position.set(90, 65, 80);
  scene.add(dirLight);
  const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.55);
  rimLight.position.set(-80, -30, -70);
  scene.add(rimLight);

  // Starfield
  const starGeo = new THREE.BufferGeometry();
  const sPos = new Float32Array(1000 * 3);
  let seedS = 1337;
  const sRng = () => { seedS = (Math.imul(1664525, seedS) + 1013904223) >>> 0; return seedS / 4294967296; };
  for (let i = 0; i < 1000; i++) {
    const th = sRng() * Math.PI * 2;
    const ph = Math.acos(2 * sRng() - 1);
    const rr = 190 + sRng() * 140;
    sPos[i * 3] = rr * Math.sin(ph) * Math.cos(th);
    sPos[i * 3 + 1] = rr * Math.cos(ph);
    sPos[i * 3 + 2] = rr * Math.sin(ph) * Math.sin(th);
  }
  starGeo.setAttribute("position", new THREE.BufferAttribute(sPos, 3));
  scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({ color: 0xcbd5e1, size: 1.1, transparent: true, opacity: 0.72 })));

  // Earth Group (rotates smoothly when auto-spin enabled)
  const earthGrp = new THREE.Group();
  scene.add(earthGrp);

  const earthMesh = new THREE.Mesh(
    new THREE.SphereGeometry(R, 64, 48),
    new THREE.MeshStandardMaterial({ map: makeEarthTexture(), roughness: 0.65, metalness: 0.12 })
  );
  earthGrp.add(earthMesh);

  // Atmospheric outer glow shell
  const atmoMesh = new THREE.Mesh(
    new THREE.SphereGeometry(R * 1.032, 48, 36),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.11, side: THREE.BackSide })
  );
  earthGrp.add(atmoMesh);

  // ---------- 13 Country 3D Heatmap Pillars + Base Rings ----------
  const pillars = [];
  const pillarPickMeshes = [];
  const labelsLayer = document.getElementById("labels-layer");
  const upVec = new THREE.Vector3(0, 1, 0);

  COUNTRIES.forEach((c, idx) => {
    const surf = latLonToVec3(c.lat, c.lon, R);
    const norm = surf.clone().normalize();
    const quat = new THREE.Quaternion().setFromUnitVectors(upVec, norm);

    // Base glow ring flush on Earth surface
    const rSize = Math.max(0.95, Math.min(2.6, Math.sqrt(c.gdp_bn_usd / 1500)));
    const ringMat = new THREE.MeshBasicMaterial({
      color: c.exposure_confidence === "high" ? 0x38bdf8 : 0xfbbf24,
      transparent: true, opacity: 0.72, side: THREE.DoubleSide
    });
    const ring = new THREE.Mesh(new THREE.RingGeometry(rSize * 0.78, rSize * 1.15, 24), ringMat);
    ring.position.copy(surf).addScaledVector(norm, 0.18);
    ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), norm);
    earthGrp.add(ring);

    // 3D Pillar oriented along surface normal (unit height, scaled dynamically)
    const pGeo = new THREE.CylinderGeometry(rSize * 0.36, rSize * 0.52, 1.0, 12);
    pGeo.translate(0, 0.5, 0);
    const pMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8, emissive: 0x0284c7, emissiveIntensity: 0.55, roughness: 0.3, metalness: 0.25
    });
    const mesh = new THREE.Mesh(pGeo, pMat);
    mesh.position.copy(surf);
    mesh.quaternion.copy(quat);
    mesh.userData = { countryIdx: idx };
    earthGrp.add(mesh);
    pillarPickMeshes.push(mesh);

    // Floating clickable HTML country tag
    const el = document.createElement("div");
    el.className = "c-pin";
    el.onclick = () => selectCountry(idx);
    labelsLayer.appendChild(el);

    pillars.push({ idx, c, surf, norm, mesh, pMat, ring, el });
  });

  // ---------- OECD ICIO Bilateral Trade Propagation Arcs ----------
  const arcsGrp = new THREE.Group();
  earthGrp.add(arcsGrp);
  const tradeArcs = [];
  const maxFlow = Math.max(1, ...TRADE.map((t) => t.flow));

  TRADE.forEach((tr, i) => {
    const ca = COUNTRIES[tr.a], cb = COUNTRIES[tr.b];
    const pA = latLonToVec3(ca.lat, ca.lon, R + 0.25);
    const pB = latLonToVec3(cb.lat, cb.lon, R + 0.25);
    const dist = pA.distanceTo(pB);
    const mid = pA.clone().add(pB).multiplyScalar(0.5).normalize().multiplyScalar(R + 3.5 + dist * 0.24);
    const curve = new THREE.QuadraticBezierCurve3(pA, mid, pB);
    const pts = curve.getPoints(36);
    const wNorm = Math.pow(tr.flow / maxFlow, 0.45);
    const lineMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8, transparent: true, opacity: 0.16 + 0.48 * wNorm
    });
    arcsGrp.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), lineMat));

    const orb = new THREE.Mesh(
      new THREE.SphereGeometry(0.28 + 0.24 * wNorm, 8, 8),
      new THREE.MeshBasicMaterial({ color: 0xfde047 })
    );
    arcsGrp.add(orb);
    tradeArcs.push({ curve, orb, offset: (i * 0.173) % 1.0, spd: 0.18 + 0.16 * wNorm });
  });

  // ---------- State, Heatmap Color & Frame Application ----------
  let curIdx = FRAMES.length - 1; // Default to latest 2026 frame for immediate impact
  let playing = false;
  let frameAccum = 0;
  let metric = "squeeze"; // "squeeze" | "adopt" | "anx"
  let autoSpin = true;
  let selectedIdx = 0; // Start with USA inspected or closed? Keep closed until click, or open USA? Keep clean until clicked!
  selectedIdx = -1;

  const scrubber = document.getElementById("scrubber");
  scrubber.max = String(Math.max(0, FRAMES.length - 1));
  scrubber.value = String(curIdx);

  function heatColor(norm01, out) {
    const v = Math.max(0, Math.min(1, norm01));
    if (v < 0.35) {
      out.setHex(0x22d3ee).lerp(new THREE.Color(0x34d399), v / 0.35);
    } else if (v < 0.68) {
      out.setHex(0xfacc15).lerp(new THREE.Color(0xf97316), (v - 0.35) / 0.33);
    } else {
      out.setHex(0xf97316).lerp(new THREE.Color(0xef4444), (v - 0.68) / 0.32);
    }
    return out;
  }

  function applyFrame(idx) {
    curIdx = Math.max(0, Math.min(FRAMES.length - 1, idx));
    scrubber.value = String(curIdx);
    const fr = FRAMES[curIdx];
    const yr = START_Y + (fr.m - 1) / 12.0;
    document.getElementById("ui-year").textContent = `${yr.toFixed(1)} 年 (M${fr.m})`;
    document.getElementById("k-ad").textContent = `${(fr.kpi.g_adopt * 100).toFixed(1)}%`;
    document.getElementById("k-un").textContent = `${(fr.kpi.g_unemp * 100).toFixed(1)}%`;
    document.getElementById("k-an").textContent = fr.kpi.g_anx.toFixed(2);
    document.getElementById("k-ou").textContent = `${fr.kpi.g_out.toFixed(2)}×`;
    document.getElementById("k-co").textContent = fr.kpi.cost_idx.toFixed(3);
    document.getElementById("k-re").textContent = fr.kpi.res === 0 ? "0 ✓" : `ERR ${fr.kpi.res}`;

    const col = new THREE.Color();
    pillars.forEach((p, i) => {
      const cm = fr.countries[i];
      let valNorm = 0.0, tagVal = "";
      if (metric === "squeeze") {
        valNorm = Math.min(1.0, cm.hiring_squeeze / 0.14);
        tagVal = `冲击 ${(cm.hiring_squeeze * 100).toFixed(1)}%`;
      } else if (metric === "adopt") {
        valNorm = Math.min(1.0, cm.adopt_firm / 0.42);
        tagVal = `AI ${(cm.adopt_firm * 100).toFixed(1)}%`;
      } else {
        valNorm = Math.min(1.0, (cm.anxiety - 0.14) / 0.32);
        tagVal = `焦虑 ${cm.anxiety.toFixed(2)}`;
      }
      const h = 1.4 + valNorm * 11.5;
      p.mesh.scale.set(1, h, 1);
      heatColor(valNorm, col);
      p.pMat.color.copy(col);
      p.pMat.emissive.copy(col);
      p.pMat.emissiveIntensity = 0.42 + 0.45 * valNorm;

      const confStar = p.c.exposure_confidence === "high" ? "" : `<span class="low">*</span>`;
      p.el.innerHTML = `<strong>${p.c.name_zh}${confStar}</strong> <span class="sub">${tagVal}</span>`;
    });

    if (selectedIdx >= 0) renderInspector(selectedIdx);
  }

  function selectCountry(idx) {
    selectedIdx = idx;
    autoSpin = false;
    document.getElementById("btn-spin").classList.remove("active");
    renderInspector(idx);
  }

  function renderInspector(idx) {
    const c = COUNTRIES[idx];
    const fr = FRAMES[curIdx];
    const cm = fr.countries[idx];
    document.getElementById("inspector").classList.add("open");
    document.getElementById("insp-title").textContent = `${c.name_zh} (${c.iso3}) · ${c.group}`;
    const confHtml = c.exposure_confidence === "high"
      ? `<span class="conf-badge conf-high">✅ 高可信度 · 美国 O*NET 原生任务映射</span>`
      : `<span class="conf-badge conf-low">⚠ 低可信度 · 由美国 O*NET 跨国映射</span>`;

    let secHtml = `<div style="font-size:11px;font-weight:700;color:#7dd3fc;margin-top:8px;margin-bottom:3px">8 大行业 AI 渗透与招聘挤压</div>`;
    for (let s = 0; s < S; s++) {
      const nid = idx * S + s;
      const ad = (fr.nodes_adopt[nid] || 0) * 100;
      const sq = (fr.nodes_squeeze[nid] || 0) * 100;
      const barCol = ad >= 35 ? "#ef4444" : (ad >= 18 ? "#f59e0b" : "#38bdf8");
      secHtml +=
        `<div class="sec-bar-row">` +
        `<div class="sec-bar-head"><span>${SECTORS[s].sector_name_zh}</span><span>AI ${ad.toFixed(0)}% · 挤压 ${sq.toFixed(0)}%</span></div>` +
        `<div class="bar-bg"><div class="bar-fg" style="width:${Math.min(100, ad)}%;background:${barCol}"></div></div>` +
        `</div>`;
    }

    document.getElementById("insp-body").innerHTML =
      confHtml +
      `<div class="insp-row"><span class="insp-k">2023 GDP / 劳动力</span><span class="insp-v">$${(c.gdp_bn_usd / 1000).toFixed(2)}T · ${c.labor_force_m.toFixed(0)}M</span></div>` +
      `<div class="insp-row"><span class="insp-k">企业 AI 渗透 / 员工使用</span><span class="insp-v">${(cm.adopt_firm * 100).toFixed(1)}% / ${(cm.worker_use * 100).toFixed(1)}%</span></div>` +
      `<div class="insp-row"><span class="insp-k">失业率 / 招聘挤压</span><span class="insp-v">${(cm.unemp_rate * 100).toFixed(1)}% / ${(cm.hiring_squeeze * 100).toFixed(1)}%</span></div>` +
      `<div class="insp-row"><span class="insp-k">平均焦虑 / 互联网普及</span><span class="insp-v">${cm.anxiety.toFixed(2)} / ${(c.internet_reach * 100).toFixed(0)}%</span></div>` +
      secHtml;
  }

  document.getElementById("insp-close").onclick = () => {
    selectedIdx = -1;
    document.getElementById("inspector").classList.remove("open");
  };

  // ---------- Controls & Presets ----------
  function setMetric(m, activeId) {
    metric = m;
    ["m-squeeze", "m-adopt", "m-anx"].forEach((id) => document.getElementById(id).classList.toggle("active", id === activeId));
    applyFrame(curIdx);
  }
  document.getElementById("m-squeeze").onclick = () => setMetric("squeeze", "m-squeeze");
  document.getElementById("m-adopt").onclick = () => setMetric("adopt", "m-adopt");
  document.getElementById("m-anx").onclick = () => setMetric("anx", "m-anx");

  document.getElementById("btn-arcs").onclick = (e) => {
    arcsGrp.visible = !arcsGrp.visible;
    e.currentTarget.classList.toggle("active", arcsGrp.visible);
  };
  document.getElementById("btn-spin").onclick = (e) => {
    autoSpin = !autoSpin;
    e.currentTarget.classList.toggle("active", autoSpin);
  };

  function focusLatLon(lat, lon) {
    autoSpin = false;
    document.getElementById("btn-spin").classList.remove("active");
    earthGrp.rotation.y = 0;
    const p = latLonToVec3(lat, lon, 84);
    camera.position.copy(p);
    controls.target.set(0, 0, 0);
    controls.update();
  }
  document.getElementById("btn-usa").onclick = () => { focusLatLon(39.5, -98.3); selectCountry(0); };
  document.getElementById("btn-asia").onclick = () => { focusLatLon(31.0, 112.0); selectCountry(1); };
  document.getElementById("btn-eu").onclick = () => { focusLatLon(50.0, 8.0); selectCountry(2); };

  const btnPlay = document.getElementById("btn-play");
  btnPlay.onclick = () => {
    playing = !playing;
    if (playing && curIdx >= FRAMES.length - 1) curIdx = 0;
    btnPlay.textContent = playing ? "⏸ 暂停" : "▶ 播放";
  };
  scrubber.oninput = () => {
    playing = false; btnPlay.textContent = "▶ 播放";
    applyFrame(parseInt(scrubber.value, 10));
  };

  // Raycast click on 3D pillars
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let dx0 = 0, dy0 = 0;
  renderer.domElement.addEventListener("pointerdown", (e) => { dx0 = e.clientX; dy0 = e.clientY; });
  renderer.domElement.addEventListener("pointerup", (e) => {
    if (Math.hypot(e.clientX - dx0, e.clientY - dy0) > 6) return;
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(pillarPickMeshes, false);
    if (hits.length > 0 && hits[0].object.userData.countryIdx !== undefined) {
      selectCountry(hits[0].object.userData.countryIdx);
    }
  });

  // Start facing Atlantic/Americas-Europe-Asia view cleanly
  focusLatLon(28.0, 15.0);
  autoSpin = true;
  document.getElementById("btn-spin").classList.add("active");
  applyFrame(curIdx);

  // ---------- Animation Loop ----------
  const clock = new THREE.Clock();
  const wPos = new THREE.Vector3();
  const wNorm = new THREE.Vector3();
  const camDir = new THREE.Vector3();
  let elapsed = 0;

  function animate() {
    requestAnimationFrame(animate);
    const dt = Math.min(clock.getDelta(), 0.08);
    elapsed += dt;

    if (autoSpin) earthGrp.rotation.y += dt * 0.095;
    if (playing && FRAMES.length > 1) {
      frameAccum += dt * 7.0;
      if (frameAccum >= 1.0) {
        const adv = Math.floor(frameAccum);
        frameAccum -= adv;
        applyFrame((curIdx + adv) % FRAMES.length);
      }
    }

    // Animate OECD ICIO trade pulse orbs along great-circle arcs
    if (arcsGrp.visible) {
      for (const a of tradeArcs) {
        const u = (elapsed * a.spd + a.offset) % 1.0;
        a.curve.getPoint(u, a.orb.position);
      }
    }

    controls.update();

    // Project 2D labels only for front-facing hemisphere countries
    const w = stage.clientWidth, h = stage.clientHeight;
    earthGrp.updateMatrixWorld();
    for (const p of pillars) {
      wPos.copy(p.surf).addScaledVector(p.norm, p.mesh.scale.y + 1.1).applyMatrix4(earthGrp.matrixWorld);
      wNorm.copy(p.norm).transformDirection(earthGrp.matrixWorld);
      camDir.copy(camera.position).sub(wPos).normalize();
      if (wNorm.dot(camDir) < 0.08) {
        p.el.style.display = "none";
      } else {
        wPos.project(camera);
        const sx = (wPos.x * 0.5 + 0.5) * w;
        const sy = (-wPos.y * 0.5 + 0.5) * h;
        if (sx > 25 && sx < w - 25 && sy > 50 && sy < h - 60) {
          p.el.style.display = "block";
          p.el.style.left = `${sx}px`;
          p.el.style.top = `${sy}px`;
        } else {
          p.el.style.display = "none";
        }
      }
    }

    renderer.render(scene, camera);
  }

  window.addEventListener("resize", () => {
    const w = stage.clientWidth, h = Math.max(1, stage.clientHeight);
    camera.aspect = w / h; camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  });

  animate();
})();
</script>
</body>
</html>
"""


def render_3d_globe(gw, height: int = 640) -> None:
    """Embed interactive Three.js 3D Planet Earth heatmap & trade-propagation sandbox."""
    three_js, orbit_js = _three_bundle()
    payload = {
        "start_year": float(gw.cfg.get("meta", {}).get("start_year", 2022.9)),
        "cfg_hash": gw.cfg_hash,
        "seed": gw.seed,
        "self_iter": float(gw.self_iter),
        "countries": gw.countries,
        "sectors": gw.sectors,
        "frames": gw.frames,
        "trade_links": _extract_top_trade_links(gw.table, top_k=26),
    }
    globe_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = (
        _GLOBE_HTML
        .replace("__GLOBE_JSON__", globe_json)
        .replace("__THREE_JS__", three_js)
        .replace("__ORBIT_JS__", orbit_js)
    )
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height, scrolling=False)
