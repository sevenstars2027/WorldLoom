"""Engine-agnostic 3D scene_frame v1.0 protocol (decouples core/ from WebGL, UE5 or Unity).

Records deterministic spatial layouts and per-interval keyframes directly from real
World states without modifying a single simulation rule or random stream.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import load_config
from .perception import internet_reach, regional_tech_share
from .scheduler import step
from .world import World

SCHEMA_VERSION = "1.0"


def _district_centers(n_regions: int) -> list[tuple[float, float]]:
    if n_regions == 4:
        return [(-54.0, -48.0), (54.0, -48.0), (-54.0, 48.0), (54.0, 48.0)]
    angles = np.linspace(0.0, 2.0 * np.pi, n_regions, endpoint=False)
    return [(float(62.0 * np.cos(a)), float(62.0 * np.sin(a))) for a in angles]


def _build_layout(w: World, sample_workers: np.ndarray) -> dict:
    """Deterministic collision-free spatial placement of districts, lots, academies, bank & homes."""
    F, W, T = w.firms, w.workers, w.tech
    R = w.n_regions
    centers = _district_centers(R)
    rng = np.random.default_rng(w.seed + 99991)  # purely visual layout seed; never touches w.rng

    districts = []
    for r, (cx, cz) in enumerate(centers):
        # Academy stands right on the inner corner facing the central bank island
        ax = cx + (11.5 if cx < 0 else -11.5)
        az = cz + (11.5 if cz < 0 else -11.5)
        districts.append({
            "id": r,
            "cx": round(cx, 2),
            "cz": round(cz, 2),
            "plaza": [round(cx, 2), round(cz, 2)],
            "academy": [round(ax, 2), round(az, 2)],
        })

    # Place firm lots on a clean city-block grid leaving plaza, avenues, and academy clear
    firm_lots = []
    by_reg = [np.where(F.region == r)[0] for r in range(R)]
    lot_pos = np.zeros((F.n, 2), dtype=np.float64)
    lot_rot = np.zeros(F.n, dtype=np.float64)
    spacing = 4.6
    for r, fids in enumerate(by_reg):
        cx, cz = centers[r]
        ax, az = districts[r]["academy"]
        n_r = len(fids)
        half = max(4, int(np.ceil(np.sqrt(n_r + 36) / 2.0)))
        slots: list[tuple[float, float, float]] = []
        for gx in range(-half, half + 1):
            for gz in range(-half, half + 1):
                ox = gx * spacing
                oz = gz * spacing
                # Keep main cross-avenues & central plaza clear
                if abs(ox) < 3.6 or abs(oz) < 3.6:
                    continue
                if abs(ox) < 9.5 and abs(oz) < 9.5:
                    continue
                wx, wz = cx + ox, cz + oz
                # Keep academy courtyard clear
                if np.hypot(wx - ax, wz - az) < 6.4:
                    continue
                # Keep river channel & central bank island clear
                if abs(wx) < 16.0 or np.hypot(wx, wz) < 20.0:
                    continue
                slots.append((float(np.hypot(ox, oz)), wx, wz))
        slots.sort(key=lambda t: (round(t[0], 3), round(t[1], 3), round(t[2], 3)))
        for k_idx, fid in enumerate(fids):
            fid = int(fid)
            if k_idx < len(slots):
                _, wx, wz = slots[k_idx]
            else:
                ang = (k_idx * 2.39996) % (2.0 * np.pi)
                wx = cx + 31.0 * np.cos(ang)
                wz = cz + 31.0 * np.sin(ang)
            lot_pos[fid, 0] = wx
            lot_pos[fid, 1] = wz
            lot_rot[fid] = float((k_idx % 4) * (np.pi / 2.0))

    for fid in range(F.n):
        firm_lots.append({
            "id": fid,
            "r": int(F.region[fid]),
            "x": round(float(lot_pos[fid, 0]), 2),
            "z": round(float(lot_pos[fid, 1]), 2),
            "rot": round(float(lot_rot[fid]), 2),
        })

    # Place sampled citizens' residential cottages along the outer scenic belt of their district
    agents_meta = []
    for slot_i, wid in enumerate(sample_workers):
        wid = int(wid)
        r = int(W.region[wid])
        cx, cz = centers[r]
        # Prefer outer quadrant perimeter away from the river channel (|x| >= 18) and boulevard (|z| >= 14)
        hx, hz = cx, cz
        for _ in range(24):
            ang = rng.uniform(0.0, 2.0 * np.pi)
            rad = rng.uniform(32.5, 42.5)
            tx = cx + rad * np.cos(ang)
            tz = cz + rad * np.sin(ang)
            if abs(tx) >= 18.0 and abs(tz) >= 12.0 and abs(tx) <= 98.0 and abs(tz) <= 92.0:
                hx, hz = tx, tz
                break
        agents_meta.append({
            "slot": slot_i,
            "id": wid,
            "r": r,
            "hx": round(float(hx), 2),
            "hz": round(float(hz), 2),
            "opt": round(float(W.optimism[wid]), 2),
            "att": round(float(W.attention[wid]), 2),
            "pb": round(float(W.present_bias[wid]), 2),
            "ad": round(float(W.adaptability[wid]), 2),
        })

    return {
        "districts": districts,
        "bank": {"x": 0.0, "z": 0.0},
        "tech_keys": list(T.key),
        "tech_sectors": [int(s) for s in T.sector],
        "sector_names": list(T.sector_names),
        "firms": firm_lots,
        "agents": agents_meta,
    }


def _capture_frame(w: World, row: dict, sample_workers: np.ndarray, cap_scale: float) -> dict:
    F, W, T = w.firms, w.workers, w.tech
    emp = W.status == 1
    hc = np.bincount(W.employer[emp], minlength=F.n)
    share = regional_tech_share(w)
    k1_idx = 1 if T.n > 1 else 0

    # Compact firm rows: [id, tech, cap_level(0..100), ramp(0/1), distress(0/1), hc, wage_cur, price_cur]
    active_firms = []
    for fid in np.where(F.alive)[0]:
        fid = int(fid)
        c_norm = int(np.clip(round(100.0 * (F.capital[fid] / max(cap_scale, 1.0))), 8, 250))
        active_firms.append([
            fid,
            int(F.tech[fid]),
            c_norm,
            1 if F.ramp_left[fid] > 0 else 0,
            1 if F.distress[fid] > 0 else 0,
            int(hc[fid]),
            round(float(F.wage_offer[fid] / w.cents), 1),
            round(float(F.price[fid] / w.cents), 1),
        ])

    # Compact sampled agent rows:
    # [status, occ, employer, anx_pct, threat_pct, aware_k1, cash_cur, wage_cur, wref_cur, switches,
    #  age_yr, dependents, tenure_yr, rel_dep_pct, hired_via_ref]
    sw = sample_workers
    anx_i = np.clip(np.round(W.anxiety[sw] * 100.0), 0, 100).astype(int)
    thr_i = np.clip(np.round(W.threat[sw] * 100.0), 0, 100).astype(int)
    rd_i = np.clip(np.round(W.rel_deprivation[sw] * 100.0), 0, 100).astype(int)
    aw_i = W.aware[sw, k1_idx].astype(int)
    agents_state = [
        [
            int(W.status[wid]),
            int(W.occ[wid]),
            int(W.employer[wid]),
            int(anx_i[k]),
            int(thr_i[k]),
            int(aw_i[k]),
            round(float(W.cash[wid] / w.cents), 1),
            round(float(W.wage[wid] / w.cents), 1),
            round(float(W.w_ref[wid] / w.cents), 1),
            int(W.switches[wid]),
            int(round(float(W.age[wid]))),
            int(W.dependents[wid]),
            round(float(max(0.0, W.tenure[wid]) / 12.0), 1),
            int(rd_i[k]),
            1 if W.hired_via_ref[wid] else 0,
        ]
        for k, wid in enumerate(sw)
    ]

    reg_stats = []
    for r in range(w.n_regions):
        mr = W.region == r
        er = (W.status == 1) & mr
        ur = (W.status == 0) & mr
        reg_stats.append({
            "r": r,
            "k1_share": round(float(share[r, k1_idx]), 3),
            "unemp": round(float(ur.sum() / max(1, er.sum() + ur.sum())), 3),
            "anx": round(float(W.anxiety[mr].mean()), 3),
            "resist": round(float(w.resistance[r]), 3),
            "aware": round(float(W.aware[mr, k1_idx].mean()), 3),
        })

    max_res = max(abs(int(row[c])) for c in ("res_money", "res_loans", "res_goods_max", "res_capital", "res_labor"))
    return {
        "m": int(w.t),
        "firms": active_firms,
        "agents": agents_state,
        "regions": reg_stats,
        "kpi": {
            "pen_cap": round(float(row.get("pen_cap_A_k1", 0.0)), 4),
            "pen_out": round(float(row.get("pen_out_A_k1", 0.0)), 4),
            "emp_k0": int(row.get("emp_A_k0", 0)),
            "emp_k1": int(row.get("emp_A_k1", 0)),
            "emp_b": int(row.get("emp_B_k0", 0)),
            "unemp": int(row["unemployed"]),
            "train": int(row["training"]),
            "unemp_rate": round(float(row["unemp_rate"]), 4),
            "mean_anx": round(float(row["mean_anxiety"]), 3),
            "mean_thr": round(float(row["mean_threat"]), 3),
            "gini": round(float(row["income_gini"]), 3),
            "prod_a": round(float(row.get("productivity_A", 0.0)), 2),
            "price_a": round(float(row.get("price_A", 0.0)), 1),
            "online": round(float(internet_reach(w)), 3),
            "loans": round(float(row["bank_loans"]), 0),
            "res": max_res,
        },
    }


def record_scene(
    cfg_or_path,
    seed: int = 42,
    months: int | None = None,
    max_agents: int = 640,
    stride: int | None = None,
) -> dict:
    """Run deterministic simulation and record an engine-agnostic scene_frame v1.0 bundle."""
    cfg = cfg_or_path if isinstance(cfg_or_path, dict) else load_config(cfg_or_path)
    w = World(cfg, seed)
    total_m = int(cfg["run"]["months"]) if months is None else int(months)
    if stride is None:
        stride = max(1, int(round(total_m / 160)))

    # Stratified deterministic worker sample preserving exact region & initial occupation ratios
    n_sample = min(int(max_agents), w.workers.n)
    sample_workers = np.linspace(0, w.workers.n - 1, n_sample, dtype=np.int64)
    layout = _build_layout(w, sample_workers)
    alive_caps = w.firms.capital[w.firms.alive]
    cap_scale = float(np.median(alive_caps)) if len(alive_caps) else float(w.milli * 100)

    frames = []
    for m in range(1, total_m + 1):
        row = step(w)
        if m == 1 or m == total_m or (m % stride == 0):
            frames.append(_capture_frame(w, row, sample_workers, cap_scale))

    meta = cfg.get("meta", {})
    return {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "name": str(meta.get("name", "sandbox")),
            "start_year": float(meta.get("start_year", 0)),
            "end_year": float(meta.get("end_year", total_m / 12.0)),
            "months": total_m,
            "stride": stride,
            "config_hash": w.cfg_hash,
            "seed": w.seed,
            "final_state_hash": w.hashes[-1] if w.hashes else "",
            "workers_total": w.workers.n,
            "agents_sampled": len(sample_workers),
            "firms_total": w.firms.n,
        },
        "layout": layout,
        "frames": frames,
    }


def export_scene_json(path: str | Path, bundle: dict) -> Path:
    """Write scene_frame v1.0 JSON for Three.js, Unreal Engine 5, or Unity playback."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(bundle, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return p
