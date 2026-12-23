"""Firm decisions: technology adoption, investment, planning, pricing, wages, production."""
from __future__ import annotations

import numpy as np

from . import credit, markets
from .policy import investment_tax_rate


def occupation_wages(w) -> np.ndarray:
    """Average gross wage per occupation (fallback: offers of firms using it, then economy mean)."""
    W, F, T = w.workers, w.firms, w.tech
    emp = W.status == 1
    tot = np.bincount(W.occ[emp], weights=W.wage[emp].astype(float), minlength=T.n)
    cnt = np.bincount(W.occ[emp], minlength=T.n)
    mean_all = tot.sum() / max(1, cnt.sum()) if cnt.sum() else float(w.wage0)
    out = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    for k in range(T.n):
        if np.isnan(out[k]):
            fk = F.alive & (F.tech == k)
            out[k] = F.wage_offer[fk].mean() if fk.any() else mean_all
    return out


def expected_skill(w) -> np.ndarray:
    """Typical skill available in the labour market for each occupation."""
    W, T = w.workers, w.tech
    h_min = float(w.cfg["labor"]["h_min"])
    h_new = np.maximum(T.entry_skill, h_min)
    emp = W.status == 1
    out = h_new.copy()
    for k in range(T.n):
        emp_k = emp & (W.occ == k)
        if emp_k.any():
            out[k] = float(W.skill[emp_k, k].mean())
        else:
            unemp_k = (W.status == 0) & (W.skill[:, k] >= h_min)
            if unemp_k.any():
                out[k] = float(W.skill[unemp_k, k].mean())
    return out


def projected_skill(w) -> np.ndarray:
    """Expected skill over a multi-year investment horizon (accounts for on-the-job learning)."""
    W, T = w.workers, w.tech
    h_min = float(w.cfg["labor"]["h_min"])
    h_new = np.maximum(T.entry_skill, h_min)
    eta = float(w.cfg["households"]["eta_learn"])
    emp = W.status == 1
    out = np.empty(T.n)
    for k in range(T.n):
        emp_k = emp & (W.occ == k)
        if emp_k.any():
            out[k] = float(W.skill[emp_k, k].mean())
        else:
            out[k] = 1.0 - (1.0 - h_new[k]) * ((1.0 - eta) ** 12)
    return out


def firm_skill(w):
    """(effective labour, headcount, mean skill) per firm slot."""
    W, F = w.workers, w.firms
    emp = np.where(W.status == 1)[0]
    eff = np.bincount(W.employer[emp], weights=W.skill[emp, W.occ[emp]], minlength=F.n)
    hc = np.bincount(W.employer[emp], minlength=F.n)
    h_exp = expected_skill(w)
    hbar = np.where(hc > 0, eff / np.maximum(hc, 1), h_exp[F.tech])
    return eff, hc, hbar


def firm_ell(w, firm_ids: np.ndarray, tech: np.ndarray) -> np.ndarray:
    """Suri (2011, Econometrica) firm-specific comparative-advantage realization of productivity gain.

    When a technology offers positive productivity gain G = ell_base / ell > 1, firm f realizes
    eff_gain = 1 + tech_compat[f, tech] * (G - 1). Zero effect on baseline or zero-gain technologies.
    """
    T, F = w.tech, w.firms
    ell_t = T.ell[tech]
    ell_b = T.ell_base[tech]
    gain = np.maximum(0.0, ell_b / np.maximum(ell_t, 1e-12) - 1.0)
    z = F.tech_compat[firm_ids, tech]
    eff_g = 1.0 + z * gain
    return np.where(gain > 0.0, ell_b / np.maximum(eff_g, 1e-12), ell_t)


def unit_cost(
    w, tech: np.ndarray, wage: np.ndarray, hbar: np.ndarray, firm_ids: np.ndarray | None = None
) -> np.ndarray:
    """Cents per unit of output at full utilisation."""
    T = w.tech
    r_dep = float(w.cfg["bank"]["r_loan"]) + float(w.cfg["firm"]["depreciation"])
    p_cap = w.price_index[w.cap_sector]
    p_int = w.price_index[w.int_sector]
    ell_v = firm_ell(w, firm_ids, tech) if firm_ids is not None else T.ell[tech]
    return wage * ell_v / hbar + p_int * T.m[tech] + r_dep * p_cap * T.kappa[tech]


def capacity(w) -> np.ndarray:
    F, T = w.firms, w.tech
    ramp = np.where(F.ramp_left > 0, float(w.cfg["firm"]["ramp_eff"]), 1.0)
    return np.where(F.alive, F.capital / np.maximum(T.kappa[F.tech], 1e-12) * ramp, 0.0)


def _finance_and_buy(w, firm_ids, budgets, tax_rates, extra_capital):
    """Use spare cash, then loans; pay investment tax; buy capital goods. Returns units bought."""
    F = w.firms
    if len(firm_ids) == 0:
        return np.zeros(0, np.int64)
    fc = w.cfg["firm"]
    _, hc, _ = firm_skill(w)
    buffer = (F.wage_offer[firm_ids] * hc[firm_ids] * float(fc["cash_buffer_months"])).astype(np.int64)
    tax = (budgets * tax_rates).astype(np.int64)
    need = budgets + tax - np.maximum(0, F.cash[firm_ids] - buffer)
    credit.grant_loans(w, firm_ids, np.maximum(0, need), extra_capital)
    tax_paid = np.minimum(tax, F.cash[firm_ids])
    F.cash[firm_ids] -= tax_paid
    w.gov.cash += int(tax_paid.sum())
    units = markets.firms_buy(w, firm_ids, budgets, w.cap_sector, "invest")
    F.capital[firm_ids] += units
    w.flows["invested"] += int(units.sum())
    return units


def adopt_and_invest(w, pol: dict) -> None:
    F, T, O = w.firms, w.tech, w.owners
    fc, bc = w.cfg["firm"], w.cfg["behavior"]
    rng = w.rng["adoption"]
    avail = T.available(w.t)
    occ_w = occupation_wages(w)
    _, hc, hbar = firm_skill(w)
    p_cap = w.price_index[w.cap_sector]
    h_proj = projected_skill(w)
    r_boost = float(fc.get("rival_review_boost", 0.0)) if bc.get("enabled", True) else 0.0
    p_boost = float(fc.get("peer_review_boost", 0.0))
    if r_boost > 0.0 or p_boost > 0.0:
        # Mansfield (1961) imitation & competitive-threat alertness: firms review upgrades faster
        # once regional rivals undercut prices or peers demonstrate another technology
        p_al = F.alive[F.peers]
        same_s = p_al & (T.sector[F.tech[F.peers]] == T.sector[F.tech][:, None])
        diff_t = same_s & (F.tech[F.peers] != F.tech[:, None])
        peer_diff = diff_t.sum(axis=1) / np.maximum(1, same_s.sum(axis=1))
        p_rev_eff = np.minimum(
            float(fc.get("p_review_max", 0.06)),
            float(fc["p_review"]) * (1.0 + r_boost * F.rival + p_boost * peer_diff),
        )
    else:
        p_rev_eff = float(fc["p_review"])
    review = F.alive & (rng.random(F.n) < p_rev_eff) & (F.ramp_left == 0)
    inv_t = float(fc["inv_target"])
    phi = float(fc["peer_weight"])
    chi_r = float(fc["rival_weight"]) if bc.get("enabled", True) else 0.0
    retain = float(fc.get("capital_retain", 0.5))
    res_cfg = w.cfg["resistance"]
    adopters, budgets, taxes, new_tech, extra = [], [], [], [], []
    for f in np.where(review)[0]:
        k = F.tech[f]
        s = T.sector[k]
        qbar = max(F.sales_ewma[f] * (1 + inv_t), 1.0) / w.milli          # units / month
        c_now = unit_cost(w, np.array([k]), np.array([F.wage_offer[f]]), np.array([hbar[f]]), np.array([f]))[0]
        kept_cap_units = retain * F.capital[f] / w.milli                  # reusable existing plant capital (B-units)
        best, best_pb = -1, np.inf
        eta = float(w.cfg["households"]["eta_learn"])
        for k2 in range(T.n):
            if k2 == k or T.sector[k2] != s or not avail[k2] or not F.aware[f, k2]:
                continue
            tau_k = float(markets.task_transfer_rate(w, np.array([k]), np.array([k2]))[0])
            h_trans = tau_k * hbar[f] + (1.0 - tau_k) * T.entry_skill[k2]
            h_eval = max(h_proj[k2], 1.0 - (1.0 - h_trans) * ((1.0 - eta) ** 12))
            c_new = unit_cost(w, np.array([k2]), np.array([occ_w[k2]]), np.array([h_eval]), np.array([f]))[0]
            gain = (c_now - c_new) * qbar
            if gain <= 0:
                continue
            net_cap_need = max(0.0, T.kappa[k2] * qbar - kept_cap_units)
            invest = p_cap * net_cap_need
            if res_cfg.get("enabled"):
                invest *= 1.0 + float(res_cfg["cost_per_level"]) * w.resistance[F.region[f]]
            pb = invest * (1 + investment_tax_rate(pol, T.key[k2])) / gain
            peers = F.peers[f]
            same_sec = F.alive[peers] & (T.sector[F.tech[peers]] == s)
            pshare = (same_sec & (F.tech[peers] == k2)).sum() / max(1, same_sec.sum())
            pb_eff = pb * (1 - phi * pshare)
            if pb_eff < best_pb:
                best, best_pb = k2, pb_eff
        if best < 0:
            continue
        threshold = O.payback_max[f] * (1 + chi_r * F.rival[f]) * (0.5 + F.outlook[f])
        if best_pb > threshold:
            continue
        qbar_milli = qbar * w.milli
        kept_milli = int(F.capital[f] * retain)
        net_milli = max(0.0, T.kappa[best] * qbar_milli - kept_milli)
        budget = int(p_cap * net_milli / w.milli)
        adopters.append(f)
        budgets.append(budget)
        taxes.append(investment_tax_rate(pol, T.key[best]))
        new_tech.append(best)
        extra.append(kept_milli + net_milli)
    if adopters:
        ids = np.array(adopters, np.int64)
        budgets_a = np.array(budgets, np.int64)
        tx_all = np.array(taxes)
        ex_all = np.array(extra)
        # feasibility check: firm spare cash + owner equity injection (up to 50%) + bank loan
        room = credit.loan_room(w, ids, ex_all - F.capital[ids])
        buffer = (F.wage_offer[ids] * hc[ids] * float(fc["cash_buffer_months"])).astype(np.int64)
        outlay = budgets_a + (budgets_a * tx_all).astype(np.int64)
        spare = np.maximum(0, F.cash[ids] - buffer)
        avail_o = (O.cash[ids] * 0.5).astype(np.int64)
        need = np.maximum(0, outlay - spare - avail_o)
        cap_rem = credit.bank_capacity(w)
        feasible = np.zeros(len(ids), bool)
        for idx_i in np.argsort(ids, kind="stable"):
            if need[idx_i] <= room[idx_i] and need[idx_i] <= cap_rem:
                feasible[idx_i] = True
                cap_rem -= int(need[idx_i])
        ids, budgets_a = ids[feasible], budgets_a[feasible]
        new_t = np.array(new_tech, np.int64)[feasible]
        tx = tx_all[feasible]
        ex = ex_all[feasible]
        if len(ids):
            inject = np.minimum(avail_o[feasible], np.maximum(0, outlay[feasible] - spare[feasible]))
            O.cash[ids] -= inject
            F.cash[ids] += inject
            # retain reusable plant capital, write off obsolete remainder, switch tech, buy incremental capital
            kept = np.floor(F.capital[ids] * retain).astype(np.int64)
            w.flows["capital_writeoff"] += int((F.capital[ids] - kept).sum())
            F.capital[ids] = kept
            F.tech[ids] = new_t
            F.ramp_left[ids] = T.org_months[new_t]
            F.loss_streak[ids] = 0
            units = _finance_and_buy(w, ids, budgets_a, tx, np.maximum(0.0, ex - kept))
            np.add.at(T.cum_install, new_t, F.capital[ids] / np.maximum(T.kappa[new_t], 1e-12))
            # keep workers able to operate new tech OR high-attention incumbents upskilled on the job during rollout
            W = w.workers
            h_min = float(w.cfg["labor"]["h_min"])
            upskill_bar = float(w.cfg["labor"].get("upskill_attention_bar", 0.78))
            emp = np.where((W.status == 1) & np.isin(W.employer, ids))[0]
            emp_f = W.employer[emp]
            occ_old = W.occ[emp]
            occ_new = F.tech[emp_f]
            tau_inc = markets.task_transfer_rate(w, occ_old, occ_new)
            trans_inc = tau_inc * W.skill[emp, occ_old] + (1.0 - tau_inc) * T.entry_skill[occ_new]
            ok = markets.eligible(w, emp, occ_new) | (trans_inc >= h_min)
            on_job_up = (~ok) & (T.org_months[occ_new] > 0) & (W.attention[emp] >= upskill_bar)
            keep_mask = ok | on_job_up
            keep = emp[keep_mask]
            W.switches[keep] += 1
            W.occ[keep] = F.tech[W.employer[keep]]
            base_sk = np.where(
                on_job_up[keep_mask],
                h_min,
                np.maximum(T.entry_skill[W.occ[keep]], trans_inc[keep_mask]),
            )
            W.skill[keep, W.occ[keep]] = np.maximum(W.skill[keep, W.occ[keep]], base_sk)
            markets.separate(w, emp[~keep_mask])
            w.flows["adoptions"] += len(ids)

    # expansion / replacement investment for firms short of capacity
    cap = capacity(w)
    target = F.sales_ewma * (1 + inv_t) * (1 + float(w.cfg["initial"]["capacity_slack"]))
    short = F.alive & (F.ramp_left == 0) & (cap < target * (1 - float(fc["invest_gap"]))) & (F.outlook >= 0.4)
    ids = np.where(short)[0]
    if len(ids):
        gap_milli = target[ids] - cap[ids]
        max_exp = fc.get("max_expand_rate")
        if max_exp is not None:
            rate = float(max_exp)
            cap_base = np.maximum(cap[ids], target[ids] * rate)
            gap_milli = np.minimum(gap_milli, cap_base * rate)
        budgets_e = (p_cap * T.kappa[F.tech[ids]] * gap_milli / w.milli).astype(np.int64)
        tx = np.array([investment_tax_rate(pol, T.key[k]) for k in F.tech[ids]])
        units = _finance_and_buy(w, ids, budgets_e, tx, T.kappa[F.tech[ids]] * gap_milli)
        np.add.at(T.cum_install, F.tech[ids], units / np.maximum(T.kappa[F.tech[ids]], 1e-12))


def plan(w, pol: dict) -> None:
    F, T = w.firms, w.tech
    fc = w.cfg["firm"]
    _, hc, hbar = firm_skill(w)
    inv_t = float(fc["inv_target"])
    cap = capacity(w)
    target = F.sales_ewma * (1 + inv_t)
    q = np.clip(target - F.inventory, 0.0, cap)
    F.q_plan[:] = np.where(F.alive, np.floor(q), 0).astype(np.int64)
    all_f = np.arange(F.n)
    ell_f = firm_ell(w, all_f, F.tech)
    F.l_plan[:] = np.where(F.alive, np.ceil(F.q_plan * ell_f / (w.milli * hbar)), 0).astype(np.int64)
    # markup reacts to inventory pressure
    inv_ratio = F.inventory / np.maximum(F.sales_ewma, 1.0)
    step = float(fc["markup_step"])
    F.markup[:] = np.clip(F.markup + np.where(inv_ratio < 0.5 * inv_t, step, 0.0)
                          - np.where(inv_ratio > 1.5 * inv_t, step, 0.0),
                          float(fc["markup_min"]), float(fc["markup_max"]))
    c = unit_cost(w, F.tech, F.wage_offer.astype(float), hbar, all_f)
    F.price[:] = np.where(F.alive, np.maximum(1, np.round((1 + F.markup) * c)), 0).astype(np.int64)
    update_price_index(w)


def update_price_index(w) -> None:
    F, T = w.firms, w.tech
    for s in range(w.n_sectors):
        ms = F.alive & (T.sector[F.tech] == s)
        if ms.any():
            w.price_index[s] = np.average(F.price[ms], weights=np.maximum(1.0, F.sales_ewma[ms]))


def adjust_wages(w, pol: dict) -> None:
    F = w.firms
    fc = w.cfg["firm"]
    step = float(fc["wage_step"])
    up = F.unfilled > 0
    down = (~up) & ((F.fired > 0) | ((F.rejected > 0) & (F.profit_ewma < 0)))
    new = F.wage_offer * (1 + step * up - step * down)
    floor = float(pol["min_wage"]) * w.cents
    F.wage_offer[:] = np.where(F.alive, np.maximum(np.maximum(floor, 1.0), np.round(new)), 0).astype(np.int64)


def produce(w) -> None:
    F, T = w.firms, w.tech
    eff, hc, hbar = firm_skill(w)
    cap = capacity(w)
    m = T.m[F.tech]
    need = np.where(F.alive, np.ceil(F.q_plan * m) - F.input_stock, 0).astype(np.int64)
    ids = np.where(need > 0)[0]
    if len(ids):
        p_int = w.price_index[w.int_sector]
        budgets = np.ceil(need[ids] * p_int * 1.1 / w.milli).astype(np.int64)
        short = budgets - F.cash[ids]
        credit.grant_loans(w, ids[short > 0], short[short > 0])
        units = markets.firms_buy(w, ids, budgets, w.int_sector, "intermediate")
        F.input_stock[ids] += units
    ell_f = firm_ell(w, np.arange(F.n), F.tech)
    labour_cap = eff * w.milli / ell_f
    input_cap = np.where(m > 0, F.input_stock / np.maximum(m, 1e-12), np.inf)
    q = np.minimum.reduce([F.q_plan.astype(float), labour_cap, cap, input_cap])
    q = np.where(F.alive, np.floor(np.maximum(q, 0.0)), 0).astype(np.int64)
    used = np.minimum(F.input_stock, np.ceil(q * m).astype(np.int64))
    F.input_stock -= used
    w.flows["input_used"] += int(used.sum())
    F.inventory += q
    F.prod_month[:] = q
    for s in range(w.n_sectors):
        w.flows["produced"][s] += int(q[T.sector[F.tech] == s].sum())


def update_expectations(w) -> None:
    F = w.firms
    om = float(w.cfg["firm"]["ewma"])
    F.sales_ewma[:] = np.where(F.alive, (1 - om) * F.sales_ewma + om * F.sales_month, 0.0)
    F.ramp_left[:] = np.maximum(0, F.ramp_left - 1)
