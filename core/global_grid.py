"""Global coarse-grid (economy x industry) macroeconomic & IO/trade propagation engine.

Strictly era-, economy-, and industry-agnostic: reads all structure, input-output
coefficients, trade linkages, and task exposures from data/config files.
Guarantees bit-exact determinism and exact integer labor conservation per economy,
and provides on-demand drill-down into the full micro-agent World simulator.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from .config import config_hash


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def load_global_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for req in ("run", "tech_wave", "global_rules"):
        if req not in cfg:
            raise ValueError(f"Global config missing required section: {req}")
    return cfg


def load_global_table(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class GlobalWorld:
    """Aggregate multi-economy, multi-industry sandbox with Leontief IO/trade propagation."""

    def __init__(self, cfg: dict, table: dict, seed: int = 42):
        self.cfg = cfg
        self.table = table
        self.seed = int(seed)
        self.cfg_hash = config_hash(cfg)
        self.rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(self.seed)))
        self.t = 0

        self.countries = table["countries"]
        self.sectors = table["sectors"]
        self.nodes_meta = table["nodes"]
        self.C = int(table["n_countries"])
        self.S = int(table["n_sectors"])
        self.N = int(table["n_nodes"])

        self.A_io = np.asarray(table["A_io"], dtype=np.float64)
        self.trade_bn = np.asarray(table["country_trade_bn"], dtype=np.float64)

        # Node base attributes from data (never hardcoded)
        self.node_country = np.array([i // self.S for i in range(self.N)], dtype=np.int64)
        self.node_sector = np.array([i % self.S for i in range(self.N)], dtype=np.int64)
        self.x0 = np.array([float(n["gross_output_bn"]) for n in self.nodes_meta], dtype=np.float64)
        self.va0 = np.array([float(n["va_bn"]) for n in self.nodes_meta], dtype=np.float64)
        self.fd0 = np.array([float(n["final_demand_bn"]) for n in self.nodes_meta], dtype=np.float64)
        self.wage0 = np.array([max(1.0, float(n["wage_proxy_k_usd"])) for n in self.nodes_meta], dtype=np.float64)
        self.theta = np.array([float(n["theta_ai"]) for n in self.nodes_meta], dtype=np.float64)
        self.complement = np.array([float(n.get("complement_share", 0.45)) for n in self.nodes_meta], dtype=np.float64)
        self.q_mult = np.array([float(n["q_ai"]) for n in self.nodes_meta], dtype=np.float64)
        self.demand_elast = np.array([float(n.get("demand_elast", 0.85)) for n in self.nodes_meta], dtype=np.float64)
        self.kappa = np.array([float(n["kappa_ai"]) for n in self.nodes_meta], dtype=np.float64)
        self.org_months = np.array([max(1, int(n["org_months"])) for n in self.nodes_meta], dtype=np.float64)
        self.train_months = np.array([max(1, int(n["train_months"])) for n in self.nodes_meta], dtype=np.float64)
        self.tradable = np.array([float(n["tradable_weight"]) for n in self.nodes_meta], dtype=np.float64)

        self.r_loan = np.array([float(c["r_loan"]) for c in self.countries], dtype=np.float64)
        self.net_reach = np.array([float(c["internet_reach"]) for c in self.countries], dtype=np.float64)
        self.gdp_bn0 = np.array([float(c["gdp_bn_usd"]) for c in self.countries], dtype=np.float64)

        # Exact integer labor accounting in units of 1,000 workers (k-workers) per economy
        emp_k0 = np.maximum(1, np.round(np.array([float(n["emp_m"]) * 1000.0 for n in self.nodes_meta])).astype(np.int64))
        u_init = float(cfg.get("global_rules", {}).get("init_unemp_rate", 0.045))
        self.emp_old = np.floor(emp_k0 * (1.0 - u_init)).astype(np.int64)
        self.emp_new = np.zeros(self.N, dtype=np.int64)
        self.retrain = np.zeros(self.N, dtype=np.int64)
        self.emp_init_node = self.emp_old.copy()
        self.unemp_c = np.zeros(self.C, dtype=np.int64)
        self.labor_force_c = np.zeros(self.C, dtype=np.int64)
        for c in range(self.C):
            sl = slice(c * self.S, (c + 1) * self.S)
            tot_c = int(emp_k0[sl].sum())
            emp_c = int(self.emp_old[sl].sum())
            self.unemp_c[c] = tot_c - emp_c
            self.labor_force_c[c] = tot_c

        # Dynamic state per node
        self.adopt_started = np.zeros(self.N, dtype=np.float64)  # firms initiated adoption (incl. ramp-up)
        self.adopt_active = np.zeros(self.N, dtype=np.float64)   # fully ramped productive capacity share
        self.worker_use = np.zeros(self.N, dtype=np.float64)     # workers using new tool at work
        self.output = self.x0.copy()
        self.price = np.ones(self.N, dtype=np.float64)
        self.wage = self.wage0.copy()
        self.anxiety = np.full(self.N, 0.16, dtype=np.float64)
        self.hiring_squeeze = np.zeros(self.N, dtype=np.float64) # entry-level hiring slowdown signal
        self.io_cost_shock = np.zeros(self.N, dtype=np.float64)
        self.io_demand_shock = np.zeros(self.N, dtype=np.float64)

        # Global technology frontier state (shared universal law with core/tech.py)
        tc = cfg["tech_wave"]
        self.perf_idx = 1.0
        self.cost_idx = 1.0
        self.cum_adopt_scale = 0.0
        self.self_iter = float(tc.get("self_iter", 0.0))

        # Precompute normalized Leontief inverse (I - damp * A_io)^-1 for bounded monthly propagation
        damp = float(cfg.get("global_rules", {}).get("io_damping", 0.72))
        self.L_mat = np.linalg.inv(np.eye(self.N) - damp * self.A_io)

        # History & provenance logs
        self.history: list[dict] = []
        self.frames: list[dict] = []
        self.hashes: list[str] = []

    def state_hash(self) -> str:
        h = hashlib.sha256()
        for arr in (
            self.emp_old, self.emp_new, self.retrain, self.unemp_c,
            self.adopt_started, self.adopt_active, self.worker_use,
            self.output, self.price, self.wage, self.anxiety,
        ):
            h.update(np.ascontiguousarray(arr).tobytes())
        h.update(np.array([self.t, self.perf_idx, self.cost_idx], dtype=np.float64).tobytes())
        return h.hexdigest()

    def labor_conservation_residual(self) -> int:
        max_res = 0
        for c in range(self.C):
            sl = slice(c * self.S, (c + 1) * self.S)
            tot = int(self.emp_old[sl].sum() + self.emp_new[sl].sum() + self.retrain[sl].sum() + self.unemp_c[c])
            max_res = max(max_res, abs(tot - int(self.labor_force_c[c])))
        neg = int(
            (self.emp_old < 0).any()
            or (self.emp_new < 0).any()
            or (self.retrain < 0).any()
            or (self.unemp_c < 0).any()
        )
        return max_res + neg

    def top_propagation_sources(self, node_idx: int, k: int = 5) -> list[dict]:
        """Identify top upstream & downstream IO/trade transmission sources into `node_idx`."""
        # Upstream cost pass-through: A_io[j, node_idx] * |price[j] - 1|
        cost_contrib = self.A_io[:, node_idx] * np.abs(1.0 - self.price)
        # Downstream demand pull: A_io[node_idx, j] * |output[j]/x0[j] - 1|
        dem_contrib = self.A_io[node_idx, :] * np.abs(self.output / np.maximum(self.x0, 1e-9) - 1.0)
        tot_score = cost_contrib + dem_contrib
        tot_score[node_idx] = -1.0
        top_idx = np.argsort(-tot_score)[:k]
        out = []
        for src in top_idx:
            if tot_score[src] <= 1e-8:
                continue
            sm = self.nodes_meta[int(src)]
            kind = "上游成本传导" if cost_contrib[src] >= dem_contrib[src] else "下游需求/贸易拉动"
            out.append({
                "source_key": sm["key"],
                "country": sm["country"],
                "sector_zh": sm["sector_zh"],
                "channel": kind,
                "io_weight": round(float(max(self.A_io[src, node_idx], self.A_io[node_idx, src])), 4),
                "intensity": round(float(tot_score[src] * 100.0), 3),
            })
        return out


def step_global(gw: GlobalWorld, lean: bool = False) -> dict:
    """Advance global coarse grid by 1 month with exact labor conservation & IO propagation."""
    gw.t += 1
    tc = gw.cfg["tech_wave"]
    gr = gw.cfg["global_rules"]
    avail_m = int(tc.get("available_from", 1))

    # 1. Technology frontier evolution (same universal log-recursive law as core/tech.py, bounded by physical ceiling)
    if gw.t >= avail_m:
        # Adoption-weighted global knowledge accumulation
        w_adopt = float(np.sum(gw.adopt_active * gw.va0) / max(gw.va0.sum(), 1e-9))
        gw.cum_adopt_scale += w_adopt
        perf_log = float(np.log(max(gw.perf_idx, 1.0)))
        g_perf_base = float(tc["g_perf"])
        g_perf = min(0.12, g_perf_base + gw.self_iter * perf_log)
        accel = g_perf / max(g_perf_base, 1e-6)
        g_cost = min(0.15, float(tc["g_cost"]) * (1.0 + 0.35 * max(0.0, accel - 1.0)))
        perf_cap = float(tc.get("perf_max", 250.0))
        gw.perf_idx = min(perf_cap, gw.perf_idx * (1.0 + g_perf))
        gw.cost_idx *= max(0.01, 1.0 - g_cost)
        learn_b = float(tc.get("b_learn", 0.06))
        learn_c0 = float(tc.get("learn_c0", 1.5))
        eff_cost = gw.cost_idx * ((1.0 + gw.cum_adopt_scale / max(learn_c0, 1e-6)) ** (-learn_b))
    else:
        eff_cost = 1.0

    # 2. Node-level firm adoption (payback + credit cost + peer/trade imitation + ramp-up)
    if gw.t >= avail_m:
        # Distinguish task exposure vs feasible automation vs high-complementarity augmentation
        # (Cazzaniga et al. 2024 IMF; Acemoglu 2024; Acemoglu & Restrepo 2019 bounded task reinstatement)
        perf_gain = float(np.log(max(gw.perf_idx, 1.0)))
        eff_theta = np.clip(gw.theta * (1.0 + 0.24 * perf_gain), 0.0, 0.92)
        eff_q = gw.q_mult * (1.0 + 0.28 * perf_gain)
        auto_feas = float(gr.get("auto_feasible_share", 0.55))
        eff_sub = eff_theta * (1.0 - gw.complement) * auto_feas
        eff_aug = 1.0 + (eff_q - 1.0) * (0.45 + 0.55 * gw.complement)
        reinst = float(gr.get("reinstatement_rate", 0.22)) * (1.0 - np.exp(-0.55 * perf_gain)) * gw.adopt_active
        labor_ratio_new = np.clip((1.0 - eff_sub) / np.maximum(eff_aug, 1.0) + reinst, 0.18, 1.05)
        # Cost-saving attractiveness includes both direct substitution and augmentation productivity gain
        labor_saving = np.clip(1.0 - (1.0 - eff_theta * 0.72) / np.maximum(eff_q, 1.0), 0.0, 0.90)

        # Annualized wage savings vs annualized fixed + running adoption cost (in normalized economy units)
        r_dep = gw.r_loan[gw.node_country] + float(gr.get("depreciation", 0.005))
        # Normalize local wage relative to reference high-wage benchmark so payback reflects real capital/labor trade-off
        w_ref_scale = float(gr.get("wage_scale_ref_k_usd", 55.0))
        rel_wage = np.power(np.clip(gw.wage / max(w_ref_scale, 1.0), 0.12, 2.5), float(gr.get("wage_payback_elast", 0.45)))
        cap_cost_eff = gw.kappa * eff_cost * (1.0 + float(gr.get("org_cost_weight", 0.025)) * gw.org_months)
        monthly_save = labor_saving * rel_wage
        payback_m = cap_cost_eff / np.maximum(monthly_save - r_dep * cap_cost_eff * 0.15, 1e-4)
        payback_target = float(gr.get("payback_median", 36.0))
        eco_attr = _sigmoid(float(gr.get("adopt_slope", 2.4)) * (payback_target / np.maximum(payback_m, 1.0) - 0.85))

        # Peer & cross-border supply-chain imitation (via IO linkage + domestic internet/media visibility)
        io_peer = gw.A_io.T @ gw.adopt_started / np.maximum(gw.A_io.sum(axis=0), 1e-6)
        dom_c = np.array([
            float(np.average(gw.adopt_started[c * gw.S:(c + 1) * gw.S], weights=gw.va0[c * gw.S:(c + 1) * gw.S]))
            for c in range(gw.C)
        ])[gw.node_country]
        net_vis = gw.net_reach[gw.node_country]
        peer_signal = 0.45 * gw.adopt_started + 0.30 * dom_c + 0.25 * io_peer
        peer_w = float(gr.get("peer_weight", 0.45))

        # Tiny deterministic idiosyncratic node noise (zero-mean)
        eps = gw.rng.normal(0.0, float(gr.get("adopt_noise", 0.002)), gw.N)
        p_rev = float(gr.get("p_review", 0.018))
        adopt_rate = np.clip(
            p_rev * (0.45 + 0.55 * net_vis) * eco_attr * (0.35 + (1.0 + peer_w * 3.0) * peer_signal) + eps,
            0.0, 0.12,
        )
        # Only exposed/viable fraction of firms can profitably adopt
        ceiling = np.clip(0.10 + 1.15 * eff_theta, 0.08, 0.96)
        delta_start = np.maximum(0.0, (ceiling - gw.adopt_started) * adopt_rate)
        gw.adopt_started = np.clip(gw.adopt_started + delta_start, 0.0, ceiling)

        # Organizational ramp-up lag (`org_months`) separates firm initiation from full productive output
        org_spd_mult = float(gr.get("org_speed_mult", 1.0))
        ramp_speed = np.clip(org_spd_mult / np.maximum(gw.org_months, 1.0), 0.02, 0.50)
        gw.adopt_active = np.clip(gw.adopt_active + (gw.adopt_started - gw.adopt_active) * ramp_speed, 0.0, gw.adopt_started)

        # Individual worker tool adoption (moves faster than organizational firm integration in low-capital tools)
        w_ceil = np.clip(0.08 + 1.10 * eff_theta, 0.05, 0.92)
        w_spd = float(gr.get("worker_tool_speed", 0.045)) * (0.4 + 0.6 * net_vis) * (0.4 + 0.6 * eco_attr)
        gw.worker_use = np.clip(gw.worker_use + (w_ceil - gw.worker_use) * w_spd, gw.adopt_started, w_ceil)
    else:
        eff_theta = gw.theta
        labor_ratio_new = np.ones(gw.N)

    # 3. Direct unit-cost reduction + Leontief Input-Output Price & Trade/Demand Propagation
    direct_cost_ratio = (1.0 - gw.adopt_active) + gw.adopt_active * (
        0.55 * labor_ratio_new + 0.45 * np.minimum(1.0, 0.7 + 0.3 * eff_cost)
    )
    direct_dp = direct_cost_ratio - 1.0  # negative when technology cuts unit cost
    # Upstream cost pass-through along IO matrix: P_new = 1 + (L_mat.T @ direct_dp) * pass_through
    pt = float(gr.get("io_price_passthrough", 0.45))
    propagated_dp = np.clip(pt * (gw.L_mat.T @ direct_dp) + (1.0 - pt) * direct_dp, -0.65, 0.35)
    gw.io_cost_shock = propagated_dp - direct_dp
    gw.price = 0.85 * gw.price + 0.15 * (1.0 + propagated_dp)

    # Demand expansion from lower prices (sector-specific demand elasticity from data) + trade shift
    eps_d = gw.demand_elast * float(gr.get("demand_elast_scale", 1.0))
    trade_elast = float(gr.get("trade_competitiveness_elast", 0.65))
    sector_world_p = np.zeros(gw.S, dtype=np.float64)
    for s in range(gw.S):
        idx_s = np.arange(s, gw.N, gw.S)
        sector_world_p[s] = float(np.average(gw.price[idx_s], weights=gw.x0[idx_s]))
    rel_p = gw.price / np.maximum(sector_world_p[gw.node_sector], 1e-6)
    trade_gain = gw.tradable * (-trade_elast * (rel_p - 1.0))
    fd_mult = np.clip((gw.price ** (-eps_d)) * (1.0 + trade_gain), 0.55, 2.20)
    fd_cur = gw.fd0 * fd_mult
    # Exact Leontief output pull normalized around baseline x0 (guarantees fd_cur == fd0 => x_target == x0)
    base_lfd = np.maximum(gw.L_mat @ gw.fd0, 1e-6)
    x_target = np.clip(gw.x0 * (gw.L_mat @ fd_cur) / base_lfd, 0.40 * gw.x0, 2.60 * gw.x0)
    gw.io_demand_shock = (x_target / np.maximum(gw.x0, 1e-6)) - fd_mult
    gw.output = 0.88 * gw.output + 0.12 * x_target

    # 4. Exact-Integer Labor Dynamics, Anxiety & Retraining per Economy
    out_ratio = gw.output / np.maximum(gw.x0, 1e-6)
    # Effective labor demand per node splits between old-method jobs and new-tech jobs
    old_share_q = 1.0 - gw.adopt_active
    new_share_q = gw.adopt_active
    l_old_des = np.round(gw.emp_init_node * out_ratio * old_share_q).astype(np.int64)
    l_new_des = np.round(gw.emp_init_node * out_ratio * new_share_q * labor_ratio_new).astype(np.int64)

    fire_cap = float(gr.get("fire_cap", 0.04))
    hire_speed = float(gr.get("hire_speed", 0.22))
    rt_rate = float(gr.get("retrain_rate", 0.12))

    for c in range(gw.C):
        sl = slice(c * gw.S, (c + 1) * gw.S)
        eo = gw.emp_old[sl]
        en = gw.emp_new[sl]
        rt = gw.retrain[sl]
        u = int(gw.unemp_c[c])

        # (a) Gradual separations from shrinking old-tech positions (capped by fire_cap; hiring freezes come first!)
        excess_o = np.maximum(0, eo - l_old_des[sl])
        sep_o = np.minimum(excess_o, np.ceil(eo * fire_cap).astype(np.int64))
        eo -= sep_o
        u += int(sep_o.sum())

        excess_n = np.maximum(0, en - l_new_des[sl])
        sep_n = np.minimum(excess_n, np.ceil(en * fire_cap).astype(np.int64))
        en -= sep_n
        u += int(sep_n.sum())

        # Entry-level hiring squeeze signal (slowdown in new hiring before layoffs spike)
        tot_init_s = np.maximum(1, gw.emp_init_node[sl])
        gw.hiring_squeeze[sl] = np.clip(
            (gw.adopt_started[sl] * eff_theta[sl] * 0.55) + (excess_o / tot_init_s) * 0.85,
            0.0, 1.0,
        )

        # (b) Complete ongoing retraining -> returns trained pool into unemployed/hiring queue
        rt_done = np.minimum(rt, np.ceil(rt / np.maximum(gw.train_months[sl], 1.0)).astype(np.int64))
        rt -= rt_done
        u += int(rt_done.sum())

        # (c) Hire into expanding new-tech and old-tech vacancies from unemployed pool u
        vac_n = np.maximum(0, l_new_des[sl] - en)
        vac_o = np.maximum(0, l_old_des[sl] - eo)
        tot_vac = int(vac_n.sum() + vac_o.sum())
        if u > 0 and tot_vac > 0:
            hire_budget = min(u, int(np.floor(min(u, tot_vac) * hire_speed)) + (1 if min(u, tot_vac) > 0 else 0))
            hire_budget = min(hire_budget, u, tot_vac)
            if hire_budget > 0:
                w_all = np.concatenate([vac_n, vac_o]).astype(np.float64)
                alloc = np.floor(hire_budget * w_all / max(w_all.sum(), 1.0)).astype(np.int64)
                alloc = np.minimum(alloc, np.concatenate([vac_n, vac_o]))
                rem = hire_budget - int(alloc.sum())
                if rem > 0:
                    room = np.concatenate([vac_n, vac_o]) - alloc
                    for j in np.argsort(-room):
                        if rem <= 0:
                            break
                        add = min(rem, int(room[j]))
                        alloc[j] += add
                        rem -= add
                en += alloc[:gw.S]
                eo += alloc[gw.S:]
                u -= int(alloc.sum())

        # (d) Unemployed workers enter retraining toward high-vacancy expanding sectors
        if u > 0 and vac_n.sum() > 0:
            enter_rt = min(u, int(np.floor(u * rt_rate)))
            if enter_rt > 0:
                r_alloc = np.floor(enter_rt * vac_n / max(float(vac_n.sum()), 1.0)).astype(np.int64)
                rem = enter_rt - int(r_alloc.sum())
                if rem > 0:
                    r_alloc[int(np.argmax(vac_n))] += rem
                rt += r_alloc
                u -= int(r_alloc.sum())

        gw.emp_old[sl] = eo
        gw.emp_new[sl] = en
        gw.retrain[sl] = rt
        gw.unemp_c[c] = u

        # (e) Wage & anxiety update per node (reflecting tightness, exposure threat & online contagion)
        u_rate_c = u / max(1, int(gw.labor_force_c[c]))
        node_disp = np.clip(1.0 - (eo + en) / np.maximum(1, gw.emp_init_node[sl]), -0.3, 0.8)
        w_adj = 1.0 + 0.012 * ((vac_n + vac_o) / tot_init_s - u_rate_c) - 0.008 * np.maximum(0.0, node_disp)
        gw.wage[sl] = np.clip(gw.wage[sl] * w_adj, 0.45 * gw.wage0[sl], 2.2 * gw.wage0[sl])

        net_c = gw.net_reach[c]
        anx_amp = float(gr.get("internet_anx_amp", 1.0))
        anx_drive = (
            2.2 * u_rate_c
            + 1.6 * np.maximum(0.0, node_disp)
            + 1.3 * gw.adopt_started[sl] * eff_theta[sl] * (0.5 + 0.5 * net_c) * anx_amp
            + 0.8 * gw.hiring_squeeze[sl] * (0.5 + 0.5 * anx_amp)
            - 1.65
        )
        gw.anxiety[sl] = 0.82 * gw.anxiety[sl] + 0.18 * _sigmoid(anx_drive)

    # 5. Conservation check & metrics collection
    res_labor = gw.labor_conservation_residual()
    if res_labor != 0:
        raise RuntimeError(f"Global labor conservation violated at month {gw.t}: residual={res_labor}")

    if lean:
        # Lean mode skips intermediate SHA-256 & nested per-country dicts while executing 100% identical physics
        g_adopt = float(np.average(gw.adopt_started, weights=gw.va0))
        g_active = float(np.average(gw.adopt_active, weights=gw.va0))
        g_unemp = float(gw.unemp_c.sum() / max(1, gw.labor_force_c.sum()))
        g_anx = float(np.average(gw.anxiety, weights=np.maximum(1, gw.emp_init_node)))
        g_out = float(gw.output.sum() / max(gw.x0.sum(), 1e-6))
        c_u = gw.unemp_c / np.maximum(1, gw.labor_force_c)
        c_ad = np.array([
            float(np.average(gw.adopt_started[c * gw.S:(c + 1) * gw.S], weights=gw.va0[c * gw.S:(c + 1) * gw.S]))
            for c in range(gw.C)
        ])
        row = {
            "month": gw.t,
            "global_adopt_firm": g_adopt,
            "global_adopt_active": g_active,
            "global_unemp_rate": g_unemp,
            "global_anxiety": g_anx,
            "global_output_idx": g_out,
            "perf_idx": float(gw.perf_idx),
            "res_labor": res_labor,
            "c_u": c_u,
            "c_ad": c_ad,
        }
        gw.history.append(row)
        return row

    s_hash = gw.state_hash()
    gw.hashes.append(s_hash)

    # Aggregate global & per-economy metrics
    c_metrics = []
    for c in range(gw.C):
        sl = slice(c * gw.S, (c + 1) * gw.S)
        va_w = gw.va0[sl]
        emp_tot = int(gw.emp_old[sl].sum() + gw.emp_new[sl].sum())
        emp_init_c = int(gw.emp_init_node[sl].sum())
        u_rate_c = int(gw.unemp_c[c]) / max(1, int(gw.labor_force_c[c]))
        adopt_c = float(np.average(gw.adopt_started[sl], weights=va_w))
        active_c = float(np.average(gw.adopt_active[sl], weights=va_w))
        wuse_c = float(np.average(gw.worker_use[sl], weights=np.maximum(1, gw.emp_init_node[sl])))
        anx_c = float(np.average(gw.anxiety[sl], weights=np.maximum(1, gw.emp_init_node[sl])))
        sq_c = float(np.average(gw.hiring_squeeze[sl], weights=np.maximum(1, gw.emp_init_node[sl])))
        emp_chg_pct = 100.0 * (emp_tot - emp_init_c) / max(1, emp_init_c)
        c_metrics.append({
            "iso3": gw.countries[c]["iso3"],
            "adopt_firm": round(adopt_c, 4),
            "adopt_active": round(active_c, 4),
            "worker_use": round(wuse_c, 4),
            "unemp_rate": round(u_rate_c, 4),
            "emp_chg_pct": round(emp_chg_pct, 2),
            "anxiety": round(anx_c, 3),
            "hiring_squeeze": round(sq_c, 3),
            "retrain_k": int(gw.retrain[sl].sum()),
            "output_idx": round(float(gw.output[sl].sum() / max(gw.x0[sl].sum(), 1e-6)), 4),
        })

    g_adopt = float(np.average(gw.adopt_started, weights=gw.va0))
    g_active = float(np.average(gw.adopt_active, weights=gw.va0))
    g_unemp = float(gw.unemp_c.sum() / max(1, gw.labor_force_c.sum()))
    g_anx = float(np.average(gw.anxiety, weights=np.maximum(1, gw.emp_init_node)))
    g_out = float(gw.output.sum() / max(gw.x0.sum(), 1e-6))

    row = {
        "month": gw.t,
        "state_hash": s_hash,
        "global_adopt_firm": round(g_adopt, 4),
        "global_adopt_active": round(g_active, 4),
        "global_unemp_rate": round(g_unemp, 4),
        "global_anxiety": round(g_anx, 3),
        "global_output_idx": round(g_out, 4),
        "cost_idx": round(float(eff_cost), 5),
        "perf_idx": round(float(gw.perf_idx), 4),
        "res_labor": res_labor,
        "countries": c_metrics,
    }
    gw.history.append(row)
    return row


def run_global(
    cfg_or_path, table_or_path, seed: int = 42, months: int | None = None, record_frames: bool = True, lean: bool = False
) -> GlobalWorld:
    cfg = cfg_or_path if isinstance(cfg_or_path, dict) else load_global_config(cfg_or_path)
    table = table_or_path if isinstance(table_or_path, dict) else load_global_table(table_or_path)
    gw = GlobalWorld(cfg, table, seed=seed)
    n_m = int(cfg["run"]["months"]) if months is None else int(months)
    stride = max(1, int(round(n_m / 60)))
    for m in range(1, n_m + 1):
        row = step_global(gw, lean=lean)
        if (not lean) and record_frames and (m == 1 or m == n_m or (m % stride == 0)):
            gw.frames.append({
                "m": m,
                "countries": row["countries"],
                "nodes_adopt": [round(float(v), 3) for v in gw.adopt_started],
                "nodes_anx": [round(float(v), 3) for v in gw.anxiety],
                "nodes_squeeze": [round(float(v), 3) for v in gw.hiring_squeeze],
                "nodes_emp_chg": [
                    round(100.0 * (int(gw.emp_old[i] + gw.emp_new[i]) - int(gw.emp_init_node[i])) / max(1, int(gw.emp_init_node[i])), 2)
                    for i in range(gw.N)
                ],
                "kpi": {
                    "g_adopt": row["global_adopt_firm"],
                    "g_unemp": row["global_unemp_rate"],
                    "g_anx": row["global_anxiety"],
                    "g_out": row["global_output_idx"],
                    "cost_idx": row["cost_idx"],
                    "res": row["res_labor"],
                },
            })
    return gw


def build_drilldown_micro_config(
    base_micro_cfg: dict,
    global_cfg: dict,
    table: dict,
    node_idx: int,
    workers: int = 1600,
    months: int = 120,
) -> dict:
    """Create a full micro-agent World config for on-demand drill-down of any country x industry node.

    Preserves 100% of the frozen v0.4 universal human & firm rules; injects only the node's
    empirical exposure, sector share, interest rate, internet reach, and tech wave attributes.
    """
    cfg = copy.deepcopy(base_micro_cfg)
    node = table["nodes"][node_idx]
    c_idx = node_idx // int(table["n_sectors"])
    country = table["countries"][c_idx]
    tc = global_cfg["tech_wave"]

    sec_va_share = float(np.clip(float(node["va_bn"]) / max(float(country["gdp_bn_usd"]), 1e-6), 0.06, 0.55))
    sec_emp_share = float(np.clip(float(node["emp_m"]) / max(float(country["labor_force_m"]), 1e-6), 0.06, 0.55))
    rem_b = 1.0 - sec_va_share

    cfg["meta"] = {
        "name": f"drilldown_{node['country']}_{node['sector']}",
        "era": f"Global Drill-Down: {country['name_zh']} ({node['country']}) × {node['sector_zh']} ({node['sector']})",
        "start_year": float(global_cfg.get("meta", {}).get("start_year", 0)),
        "end_year": float(global_cfg.get("meta", {}).get("start_year", 0)) + months / 12.0,
        "exposure_confidence": node["exposure_confidence"],
        "exposure_note": node["exposure_note"],
    }
    cfg["run"]["months"] = int(months)
    scale_f = workers / 8000.0
    cfg["scale"] = {
        "workers": int(workers),
        "owners": max(120, int(round(600 * scale_f))),
        "regions": 4,
    }
    cfg["sectors"]["A"]["pref_weight"] = round(sec_va_share, 4)
    cfg["sectors"]["B"]["pref_weight"] = round(rem_b, 4)
    cfg["consumption_basket"] = {
        "kind": "table",
        "brackets": [
            {"max_income_ratio": 0.8, "shares": {"A": round(max(0.05, sec_va_share * 0.90), 4), "B": round(min(0.95, 1.0 - max(0.05, sec_va_share * 0.90)), 4)}},
            {"max_income_ratio": 1.4, "shares": {"A": round(sec_va_share, 4), "B": round(rem_b, 4)}},
            {"max_income_ratio": None, "shares": {"A": round(min(0.65, sec_va_share * 1.12), 4), "B": round(max(0.35, 1.0 - min(0.65, sec_va_share * 1.12)), 4)}},
        ],
    }

    n_firms_tot = max(80, int(round(450 * scale_f)))
    fa = max(20, int(round(n_firms_tot * sec_va_share)))
    fb = max(40, n_firms_tot - fa)
    cfg["initial"]["firms"] = {"A.k0": fa, "B.k0": fb}
    cfg["initial"]["occupation_shares"] = {
        "A.k0": round(sec_emp_share * 0.95, 4),
        "B.k0": round((1.0 - sec_emp_share) * 0.95, 4),
    }

    for t in cfg["technologies"]:
        if t["sector"] == "A" and t["key"] == "k1":
            t["available_from"] = int(tc.get("available_from", 1))
            t["theta"] = float(node["theta_ai"])
            t["q"] = float(node["q_ai"])
            t["kappa"] = float(node["kappa_ai"])
            t["g_perf"] = float(tc["g_perf"])
            t["g_cost"] = float(tc["g_cost"])
            t["b_learn"] = float(tc.get("b_learn", 0.08))
            t["learn_c0"] = float(tc.get("micro_learn_c0", 4.0e5)) * scale_f
            t["self_iter"] = float(tc.get("self_iter", 0.0))
            t["train_months"] = int(node["train_months"])
            t["org_months"] = int(node["org_months"])
            t["entry_skill"] = float(node["entry_skill"])

    cfg["bank"]["r_loan"] = float(country["r_loan"])
    net_r = float(country["internet_reach"])
    cfg["channels"]["mass_media"]["reach"] = 0.75
    cfg["channels"]["internet"] = {
        "enabled": True,
        "available_from": 0,
        "ramp_months": 0,
        "reach_start": net_r,
        "reach_end": net_r,
        "p_fact": 0.14,
        "w_emotion": 0.55,
        "algo_amp": 1.60,
        "echo_strength": 0.55,
        "distortion": 0.30,
    }
    return cfg
