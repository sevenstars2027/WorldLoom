"""Household decisions: consumption basket, skill dynamics, retraining, resistance."""
from __future__ import annotations

import numpy as np

from . import firms, markets


def basket_shares(w, incomes: np.ndarray, prices: np.ndarray) -> np.ndarray:
    """Return [n_buyers, n_sectors] budget shares summing to 1.

    Pluggable interface: M1 uses CES; future milestones plug in empirical
    country x income-bracket x category expenditure share tables.
    """
    cb = w.cfg["consumption_basket"]
    kind = cb["kind"]
    names = w.tech.sector_names
    n = len(incomes)
    if kind == "ces":
        weights = np.array([float(w.cfg["sectors"][s]["pref_weight"]) for s in names])
        sigma = float(cb["elasticity"])
        raw = weights * np.maximum(prices, 1.0) ** (1.0 - sigma)
        sh = raw / raw.sum()
        return np.broadcast_to(sh, (n, w.n_sectors)).copy()
    if kind == "table":
        # brackets: [{max_income_ratio: float|null, shares: {sector: float}}]
        mean_inc = max(float(incomes.mean()), 1.0)
        ratio = incomes / mean_inc
        out = np.zeros((n, w.n_sectors))
        assigned = np.zeros(n, bool)
        for br in cb["brackets"]:
            cap = br.get("max_income_ratio")
            mask = (~assigned) if cap is None else ((~assigned) & (ratio <= float(cap)))
            if mask.any():
                sh = np.array([float(br["shares"][s]) for s in names])
                out[mask] = sh / sh.sum()
                assigned |= mask
        if (~assigned).any():
            last = cb["brackets"][-1]["shares"]
            sh = np.array([float(last[s]) for s in names])
            out[~assigned] = sh / sh.sum()
        return out
    raise ValueError(f"unknown consumption_basket kind: {kind!r}")


def search_prob(w) -> np.ndarray:
    W = w.workers
    p0 = float(w.cfg["households"]["p_ojs"])
    bc = w.cfg["behavior"]
    if not bc.get("enabled", True):
        return np.full(W.n, p0)
    return np.clip(p0 * (1.0 + float(bc["chi_search"]) * W.anxiety), 0.0, 0.5)


def consume(w) -> None:
    W, O = w.workers, w.owners
    hc, bc = w.cfg["households"], w.cfg["behavior"]
    c_inc = float(hc["c_inc"])
    c_w = float(hc["c_wealth"])
    if bc.get("enabled", True):
        scale_anx = np.maximum(0.0, 1.0 - float(bc["chi_consume"]) * W.anxiety)
        c_inc_w = c_inc * scale_anx
        # Employed workers protect their precautionary cash buffer when anxious; unemployed draw down cash to live
        c_w_w = np.where(W.status == 1, c_w * scale_anx, c_w)
    else:
        c_inc_w = np.full(W.n, c_inc)
        c_w_w = np.full(W.n, c_w)
    bud_w = np.clip(np.floor(c_inc_w * W.income + c_w_w * W.cash).astype(np.int64), 0, W.cash)
    bud_o = np.clip(np.floor(c_inc * O.income + c_w * O.cash).astype(np.int64), 0, O.cash)
    bud = np.concatenate([bud_w, bud_o])
    inc = np.concatenate([W.income, O.income])
    reg = np.concatenate([W.region, O.region])
    gam = np.concatenate([W.price_sens, O.price_sens])
    shares = basket_shares(w, inc, w.price_index)
    sec_bud = np.zeros((len(bud), w.n_sectors), np.int64)
    rem = bud.copy()
    for s in range(w.n_sectors - 1):
        b_s = np.minimum(rem, np.floor(bud * shares[:, s]).astype(np.int64))
        sec_bud[:, s] = b_s
        rem -= b_s
    sec_bud[:, -1] = rem
    spent_w_tot = np.zeros(W.n, np.int64)
    for s in range(w.n_sectors):
        spent, units = markets.clear_goods(w, s, sec_bud[:, s], reg, gam, w.rng["goods"])
        W.cash -= spent[:W.n]
        O.cash -= spent[W.n:]
        spent_w_tot += spent[:W.n]
        w.flows["consumed"][s] += int(units.sum())
    w.flows["worker_spend"] = int(spent_w_tot.sum())
    w.flows["worker_income"] = int(W.income.sum())
    emp = W.status == 1
    hi = emp & (W.anxiety >= 0.5)
    lo = emp & (W.anxiety < 0.5)
    w.flows["spend_hi_anx"] = int(spent_w_tot[hi].sum())
    w.flows["inc_hi_anx"] = int(W.income[hi].sum())
    w.flows["spend_lo_anx"] = int(spent_w_tot[lo].sum())
    w.flows["inc_lo_anx"] = int(W.income[lo].sum())


def update_workers_post(w, pol: dict) -> None:
    W, T = w.workers, w.tech
    hc, bc = w.cfg["households"], w.cfg["behavior"]
    rng = w.rng["households"]
    beh = bool(bc.get("enabled", True))
    chi_w = float(bc["chi_reswage"]) if beh else 0.0

    # 1. skill learning on current job and decay of unused skills
    emp = np.where(W.status == 1)[0]
    cur_sk = W.skill[emp, W.occ[emp]].copy()
    W.skill *= 1.0 - float(hc["eta_decay"])
    if len(emp):
        W.skill[emp, W.occ[emp]] = cur_sk + float(hc["eta_learn"]) * (1.0 - cur_sk)

    # 2. unemployment duration and reservation wage
    unemp = W.status == 0
    W.unemp_dur[unemp] += 1
    floor = max(1, int(float(pol["min_wage"]) * w.cents))
    if len(emp):
        target_res = W.wage[emp] * float(hc["res_ratio"]) * (1.0 - chi_w * W.anxiety[emp])
        W.res_wage[emp] = np.maximum(floor, np.floor(target_res).astype(np.int64))
    if unemp.any():
        decay_eff = float(hc["res_decay"]) * (1.0 + chi_w * W.anxiety[unemp])
        W.res_wage[unemp] = np.maximum(floor, np.floor(W.res_wage[unemp] * (1.0 - decay_eff)).astype(np.int64))

    # 3. ongoing retraining progress and tuition
    mw = float(W.wage[emp].mean()) if len(emp) else float(w.wage0)
    tr = np.where(W.status == 2)[0]
    if len(tr):
        fee_rate = float(pol["retrain_fee"])
        if fee_rate > 0:
            dur = np.maximum(1, T.train_months[W.train_target[tr]])
            fee = np.minimum(W.cash[tr], np.floor(fee_rate * mw / dur).astype(np.int64))
            W.cash[tr] -= fee
            w.gov.cash += int(fee.sum())
        W.train_left[tr] -= 1
        done = tr[W.train_left[tr] <= 0]
        if len(done):
            tgt = W.train_target[done]
            W.occ[done] = tgt
            W.skill[done, tgt] = np.maximum(W.skill[done, tgt], float(hc["h0_after_training"]))
            W.status[done] = 0
            W.train_target[done] = -1
            W.train_left[done] = 0
            W.unemp_dur[done] = 0
            W.switches[done] += 1
            w.flows["retrain_done"] += len(done)

    # 4. new retraining choices
    rt = hc["retrain"]
    if not rt.get("enabled", True):
        return
    emp_m = W.status == 1
    unemp_m = W.status == 0
    emp_cnt = np.bincount(W.occ[emp_m], minlength=T.n)
    unemp_cnt = np.bincount(W.occ[unemp_m], minlength=T.n)
    lf = emp_cnt + unemp_cnt
    alive_occ = np.bincount(w.firms.tech[w.firms.alive], minlength=T.n) > 0
    u_occ = np.where(~alive_occ, 1.0, np.where(lf > 0, unemp_cnt / np.maximum(lf, 1), 0.0))
    sk_sum = np.bincount(W.occ[emp_m], weights=W.skill[emp_m, W.occ[emp_m]], minlength=T.n)
    hbar_occ = np.where(emp_cnt > 0, sk_sum / np.maximum(emp_cnt, 1), 0.5)
    occ_w = firms.occupation_wages(w)
    avail = T.available(w.t)
    emp_trig = emp_m & ((u_occ[W.occ] > float(rt["u_trigger"]))
                        | (beh & (W.anxiety > float(rt["anxiety_trigger"]))))
    consider = (unemp_m | emp_trig) & (rng.random(W.n) < float(rt["p_consider"]))
    c_idx = np.where(consider)[0]
    if len(c_idx) == 0:
        return
    cur_occ = W.occ[c_idx]
    sk_ratio = np.clip(W.skill[c_idx, cur_occ] / np.maximum(hbar_occ[cur_occ], 0.1), 0.2, 1.5)
    cur_ev = occ_w[cur_occ] * (1.0 - u_occ[cur_occ]) * sk_ratio
    tgt_ev = occ_w[None, :] * (1.0 - u_occ[None, :])
    gain = tgt_ev - cur_ev[:, None]
    frictionless = bool(rt.get("frictionless", False))
    tau = np.zeros(T.n) if frictionless else T.train_months.astype(float)
    fee_tot = 0.0 if frictionless else float(pol["retrain_fee"]) * mw
    anx_mod = (1.0 - float(bc["chi_train"]) * W.anxiety[c_idx]) if beh else np.ones(len(c_idx))
    cost = ((cur_ev[:, None] * tau[None, :] + fee_tot)
            * (1.0 + float(rt["risk_weight"]) * W.risk_aversion[c_idx, None])
            * anx_mod[:, None])
    h0 = float(hc["h0_after_training"])
    valid = (avail[None, :]
             & alive_occ[None, :]
             & (np.arange(T.n)[None, :] != cur_occ[:, None])
             & W.aware[c_idx]
             & (W.skill[c_idx] < h0)
             & (gain > 0)
             & (gain * float(rt["horizon_months"]) > cost))
    if fee_tot > 0:
        valid &= W.cash[c_idx, None] >= (fee_tot / np.maximum(1.0, tau[None, :]))
    score = np.where(valid, gain, -1.0)
    best = np.argmax(score, axis=1)
    go = score[np.arange(len(c_idx)), best] > 0
    sel, tgt = c_idx[go], best[go]
    if len(sel) == 0:
        return
    inst = tau[tgt] <= 0
    if inst.any():
        s_i, t_i = sel[inst], tgt[inst]
        markets.separate(w, s_i[W.status[s_i] == 1])
        W.occ[s_i] = t_i
        W.skill[s_i, t_i] = np.maximum(W.skill[s_i, t_i], h0)
        W.switches[s_i] += 1
        w.flows["retrain_starts"] += len(s_i)
        w.flows["retrain_done"] += len(s_i)
    if (~inst).any():
        s_d, t_d = sel[~inst], tgt[~inst]
        W.status[s_d] = 2
        W.employer[s_d] = -1
        W.train_target[s_d] = t_d
        W.train_left[s_d] = T.train_months[t_d]
        W.unemp_dur[s_d] = 0
        w.flows["retrain_starts"] += len(s_d)


def update_resistance(w) -> None:
    rc = w.cfg["resistance"]
    if not rc.get("enabled", False):
        w.resistance[:] = 0.0
        return
    W = w.workers
    rng = w.rng["resistance"]
    decay = float(rc["decay"])
    a_th = float(rc["anxiety_threshold"])
    s_th = float(rc["share_threshold"])
    p_ev = float(rc["p_event"])
    for r in range(w.n_regions):
        w.resistance[r] *= decay
        draw = rng.random()
        mr = W.region == r
        if mr.any() and (W.anxiety[mr] >= a_th).mean() >= s_th and draw < p_ev:
            w.resistance[r] += 1.0
