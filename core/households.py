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
    age_mult = np.clip(1.35 - 0.015 * (W.age - 20.0), 0.50, 1.35)
    ten_drag = 1.0 / (1.0 + float(bc.get("tenure_ojs_drag", 0.35)) * np.minimum(W.tenure / 120.0, 2.0))
    rel_push = 1.0 + float(bc.get("chi_rel_search", 1.8)) * W.rel_deprivation
    anx_push = 1.0 + float(bc["chi_search"]) * W.anxiety
    return np.clip(p0 * anx_push * rel_push * age_mult * ten_drag, 0.0, 0.55)


def _worker_budget(w, inc: np.ndarray, cash: np.ndarray, need_w: np.ndarray,
                   target_buf: np.ndarray, scale_anx: np.ndarray) -> np.ndarray:
    """Buffer-stock household consumption budget (Carroll 1997 / Kaplan-Violante-Weidner 2014)."""
    W = w.workers
    hc = w.cfg["households"]
    c_inc = float(hc["c_inc"])
    c_w = float(hc["c_wealth"])
    emp = W.status == 1

    w_ratio = cash / np.maximum(target_buf, 1.0)
    mpc_slope = float(hc.get("mpc_wealth_slope", 0.32))
    mpc_min = float(hc.get("mpc_min", 0.50))
    mpc_poor = float(hc.get("mpc_poor_cap", 0.96))
    mpc_w = np.clip(mpc_poor / (1.0 + mpc_slope * np.maximum(0.0, w_ratio - 0.45)), mpc_min, mpc_poor)

    disp_inc = np.maximum(0.0, inc - need_w)
    inc_spend = np.minimum(inc, need_w) + mpc_w * scale_anx * disp_inc
    # Wealth drawdown sustains macro circular flow while tapering gently at high wealth
    taper = float(hc.get("cw_wealth_taper", 0.12))
    c_w_emp = c_w * np.where(w_ratio > 1.0, 1.0 / (1.0 + taper * (w_ratio - 1.0)), 1.0) * scale_anx
    bud_emp = np.floor(inc_spend + c_w_emp * cash).astype(np.int64)
    bud_nonemp = np.floor(np.maximum(need_w, c_inc * inc + c_w * cash)).astype(np.int64)
    return np.clip(np.where(emp, bud_emp, bud_nonemp), 0, cash.astype(np.int64))


def consume(w) -> None:
    W, O = w.workers, w.owners
    hc, bc = w.cfg["households"], w.cfg["behavior"]
    c_inc = float(hc["c_inc"])
    c_w = float(hc["c_wealth"])
    beh = bool(bc.get("enabled", True))
    emp = W.status == 1
    ref_p = float(W.wage[emp].mean()) if emp.any() else float(w.wage0)
    subs_ratio = float(hc.get("subsistence_ratio", 0.30))
    subs_dep = float(hc.get("subs_dep_weight", 0.15))
    need_w = ref_p * subs_ratio * (1.0 + subs_dep * W.dependents)
    dep_buf = float(bc.get("dep_buffer_weight", 0.35))
    target_buf = float(bc["buffer_months"]) * (1.0 + dep_buf * W.dependents) * np.maximum(W.w_ref, 1.0)
    scale_anx = np.maximum(0.40, 1.0 - float(bc["chi_consume"]) * W.anxiety) if beh else np.ones(W.n)

    inc_f = W.income.astype(np.float64)
    cash_f = W.cash.astype(np.float64)
    bud_w = _worker_budget(w, inc_f, cash_f, need_w, target_buf, scale_anx)

    # Exact counterfactual windfall MPC (dC/dY for an unexpected +10% income windfall; Carroll et al. 2017)
    emp_pos = emp & (W.income > 0)
    if emp_pos.sum() >= 20:
        dy = np.maximum(100.0, 0.10 * np.maximum(W.w_ref, 1.0))
        bud_plus = _worker_budget(w, inc_f + dy, cash_f + dy, need_w, target_buf, scale_anx)
        mpc_indiv = np.clip((bud_plus - bud_w) / dy, 0.0, 1.0)
        q25, q75 = np.percentile(W.cash[emp_pos], [25, 75])
        m_q1 = emp_pos & (W.cash <= q25)
        m_q4 = emp_pos & (W.cash >= q75)
        w.flows["spend_q1"] = int(round(10000.0 * float(mpc_indiv[m_q1].mean()))) if m_q1.any() else 0
        w.flows["inc_q1"] = 10000 if m_q1.any() else 0
        w.flows["spend_q4"] = int(round(10000.0 * float(mpc_indiv[m_q4].mean()))) if m_q4.any() else 0
        w.flows["inc_q4"] = 10000 if m_q4.any() else 0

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
    W.last_spend[:] = spent_w_tot
    w.flows["worker_spend"] = int(spent_w_tot.sum())
    w.flows["worker_income"] = int(W.income.sum())

    # Precautionary saving micro telemetry (employed workers with positive income)
    hi = emp_pos & (W.anxiety >= 0.5)
    lo = emp_pos & (W.anxiety < 0.5)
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

    # 1. age- & adaptability-modulated skill learning on current job, tenure accrual, unused skill decay
    emp = np.where(W.status == 1)[0]
    cur_sk = W.skill[emp, W.occ[emp]].copy()
    W.skill *= 1.0 - float(hc["eta_decay"])
    if len(emp):
        age_lrn = np.clip(1.30 - 0.014 * (W.age[emp] - 20.0), 0.55, 1.30)
        eta_eff = float(hc["eta_learn"]) * age_lrn * (0.65 + 0.70 * W.adaptability[emp])
        W.skill[emp, W.occ[emp]] = cur_sk + eta_eff * (1.0 - cur_sk)
        W.tenure[emp] += 1.0

    # 2. unemployment duration and reservation wage (smooth gradual adjustment)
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
            old_ten = W.tenure[done].copy()
            W.occ[done] = tgt
            W.skill[done, tgt] = np.maximum(W.skill[done, tgt], float(hc["h0_after_training"]))
            W.status[done] = 0
            W.train_target[done] = -1
            W.train_left[done] = 0
            W.unemp_dur[done] = 0
            W.tenure[done] = 0.0
            W.switches[done] += 1
            w.flows["retrain_done"] += len(done)
            w.flows["switches_young"] += int((W.age[done] < 35.0).sum())
            w.flows["switches_old"] += int((W.age[done] >= 45.0).sum())
            w.flows["switches_low_ten"] += int((old_ten < 36.0).sum())
            w.flows["switches_high_ten"] += int((old_ten >= 96.0).sum())

    # 4. new retraining choices (life-cycle horizon, present bias, tenure status-quo & social proof)
    rt = hc["retrain"]
    if rt.get("enabled", True):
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

        # Localized regional beliefs (workers observe own region strongly + economy-wide faintly)
        R = w.n_regions
        reg_emp = np.bincount(W.region[emp_m] * T.n + W.occ[emp_m], minlength=R * T.n).reshape(R, T.n)
        reg_unemp = np.bincount(W.region[unemp_m] * T.n + W.occ[unemp_m], minlength=R * T.n).reshape(R, T.n)
        reg_wsum = np.bincount(
            W.region[emp_m] * T.n + W.occ[emp_m],
            weights=W.wage[emp_m].astype(np.float64),
            minlength=R * T.n,
        ).reshape(R, T.n)
        reg_lf = reg_emp + reg_unemp
        u_reg = np.where(reg_lf >= 3, reg_unemp / np.maximum(reg_lf, 1), u_occ[None, :])
        w_reg = np.where(reg_emp >= 2, reg_wsum / np.maximum(reg_emp, 1), occ_w[None, :])
        loc_w = float(rt.get("local_belief_weight", 0.65))
        u_bel = loc_w * u_reg + (1.0 - loc_w) * u_occ[None, :]
        w_bel = loc_w * w_reg + (1.0 - loc_w) * occ_w[None, :]

        avail = T.available(w.t)
        emp_trig = emp_m & (
            (u_bel[W.region, W.occ] > float(rt["u_trigger"]))
            | (beh & (W.anxiety > float(rt["anxiety_trigger"])))
            | (beh & (W.rel_deprivation > float(rt.get("rel_dep_trigger", 0.28))) & (W.age < 40.0))
        )
        p_cons_age = float(rt["p_consider"]) * np.clip(1.45 - 0.022 * (W.age - 20.0), 0.35, 1.45)
        consider = (unemp_m | emp_trig) & (rng.random(W.n) < p_cons_age)
        c_idx = np.where(consider)[0]
        if len(c_idx) > 0:
            cur_occ = W.occ[c_idx]
            c_reg = W.region[c_idx]
            sk_ratio = np.clip(W.skill[c_idx, cur_occ] / np.maximum(hbar_occ[cur_occ], 0.1), 0.2, 1.5)
            cur_ev = w_bel[c_reg, cur_occ] * (1.0 - u_bel[c_reg, cur_occ]) * sk_ratio
            tgt_ev = w_bel[c_reg] * (1.0 - u_bel[c_reg])
            gain = tgt_ev - cur_ev[:, None]
            frictionless = bool(rt.get("frictionless", False))
            tau = np.zeros(T.n) if frictionless else T.train_months.astype(float)
            fee_tot = 0.0 if frictionless else float(pol["retrain_fee"]) * mw
            anx_mod = (1.0 - float(bc["chi_train"]) * W.anxiety[c_idx]) if beh else np.ones(len(c_idx))

            # Life-cycle remaining horizon, present bias (beta), tenure status-quo & social proof
            retire_age = float(hc.get("retire_age", 65.0))
            rem_m = np.maximum(12.0, (retire_age - W.age[c_idx]) * 12.0)
            eff_h = np.minimum(float(rt["horizon_months"]), rem_m)
            pb_disc = W.present_bias[c_idx] if beh else np.ones(len(c_idx))
            ten_mult = (
                np.ones(len(c_idx))
                if frictionless
                else 1.0 + float(rt.get("tenure_cost", 0.55)) * np.minimum(W.tenure[c_idx] / 120.0, 1.5)
            )
            adapt_mult = 1.25 - 0.50 * W.adaptability[c_idx] if not frictionless else np.ones(len(c_idx))
            # Social proof: friends already employed in target technology cut perceived uncertainty
            fr = W.friends[c_idx]
            fr_emp_m = W.status[fr] == 1
            fr_occ_m = W.occ[fr]
            sp_w = float(rt.get("social_proof_weight", 1.2)) if beh else 0.0
            sp_disc = np.ones((len(c_idx), T.n))
            if sp_w > 0.0:
                for k in range(T.n):
                    fr_sh = (fr_emp_m & (fr_occ_m == k)).mean(axis=1)
                    sp_disc[:, k] = np.maximum(0.35, 1.0 - sp_w * fr_sh)

            dep_risk = 1.0 + 0.25 * W.dependents[c_idx]
            cost = ((cur_ev[:, None] * tau[None, :] + fee_tot)
                    * (1.0 + float(rt["risk_weight"]) * W.risk_aversion[c_idx, None] * dep_risk[:, None] * sp_disc)
                    * anx_mod[:, None]
                    * ten_mult[:, None]
                    * adapt_mult[:, None])
            h0 = float(hc["h0_after_training"])
            valid = (avail[None, :]
                     & alive_occ[None, :]
                     & (np.arange(T.n)[None, :] != cur_occ[:, None])
                     & W.aware[c_idx]
                     & (W.skill[c_idx] < h0)
                     & (gain > 0)
                     & (pb_disc[:, None] * gain * eff_h[:, None] > cost))
            if fee_tot > 0:
                valid &= W.cash[c_idx, None] >= (fee_tot / np.maximum(1.0, tau[None, :]))
            score = np.where(valid, gain, -1.0)
            best = np.argmax(score, axis=1)
            go = score[np.arange(len(c_idx)), best] > 0
            sel, tgt = c_idx[go], best[go]
            if len(sel) > 0:
                inst = tau[tgt] <= 0
                if inst.any():
                    s_i, t_i = sel[inst], tgt[inst]
                    old_ten = W.tenure[s_i].copy()
                    markets.separate(w, s_i[W.status[s_i] == 1])
                    W.occ[s_i] = t_i
                    W.skill[s_i, t_i] = np.maximum(W.skill[s_i, t_i], h0)
                    W.tenure[s_i] = 0.0
                    W.switches[s_i] += 1
                    w.flows["retrain_starts"] += len(s_i)
                    w.flows["retrain_done"] += len(s_i)
                    w.flows["switches_young"] += int((W.age[s_i] < 35.0).sum())
                    w.flows["switches_old"] += int((W.age[s_i] >= 45.0).sum())
                    w.flows["switches_low_ten"] += int((old_ten < 36.0).sum())
                    w.flows["switches_high_ten"] += int((old_ten >= 96.0).sum())
                if (~inst).any():
                    s_d, t_d = sel[~inst], tgt[~inst]
                    W.status[s_d] = 2
                    W.employer[s_d] = -1
                    W.train_target[s_d] = t_d
                    W.train_left[s_d] = T.train_months[t_d]
                    W.unemp_dur[s_d] = 0
                    w.flows["retrain_starts"] += len(s_d)

    # 5. generational aging & retirement replacement (preserves household cash exactly -> 0 conservation residual)
    if hc.get("demographics_enabled", False):
        retire_age = float(hc.get("retire_age", 65.0))
        W.age += 1.0 / 12.0
        ret = np.where((W.age >= retire_age) & (W.status != 2))[0]
        if len(ret) > 0:
            markets.separate(w, ret, displaced=False)
            n_ret = len(ret)
            W.age[ret] = rng.uniform(18.0, 23.0, n_ret)
            W.dependents[ret] = 0
            W.tenure[ret] = -1.0  # first-time labor-force entrant (first hire is not a career switch)
            W.switches[ret] = 0
            W.displaced[ret] = False
            W.pre_disp_wage[ret] = 0
            W.hired_via_ref[ret] = False
            W.discouraged[ret] = 0.0
            W.anxiety[ret] = 0.15
            W.risk_job[ret] = 0.10
            W.threat[ret] = 0.0
            pb_ab = bc.get("present_bias_beta", [4.0, 3.5])
            W.present_bias[ret] = np.clip(0.55 + 0.43 * rng.beta(float(pb_ab[0]), float(pb_ab[1]), n_ret), 0.55, 0.98)
            ad_ab = bc.get("adaptability_beta", [3.0, 3.0])
            W.adaptability[ret] = np.clip(0.15 + 0.85 * rng.beta(float(ad_ab[0]), float(ad_ab[1]), n_ret), 0.15, 1.0)
            W.skill[ret, :] = 0.0
            # Young cohort picks entry occupation weighted by alive firm hiring capacity in region
            F = w.firms
            alive_f = F.alive
            occ_counts = np.bincount(F.tech[alive_f], minlength=T.n).astype(np.float64)
            if occ_counts.sum() > 0:
                p_occ = occ_counts / occ_counts.sum()
            else:
                p_occ = np.full(T.n, 1.0 / T.n)
            new_occ = rng.choice(T.n, size=n_ret, p=p_occ)
            W.occ[ret] = new_occ
            h_min = float(w.cfg["labor"]["h_min"])
            W.skill[ret, new_occ] = np.maximum(T.entry_skill[new_occ], h_min)
            W.aware[ret, new_occ] = True
            W.w_ref[ret] = mw
            W.res_wage[ret] = max(floor, int(mw * float(hc["res_ratio"]) * 0.85))
            W.habit_cons[ret] = mw * float(hc["c_inc"]) * 0.85
            W.last_spend[ret] = int(mw * float(hc["c_inc"]) * 0.85)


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
