"""Goods-market and labour-market clearing (vectorised, integer-exact)."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- goods market
def clear_goods(w, sector: int, budgets: np.ndarray, buyer_region: np.ndarray, gamma: np.ndarray,
                rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Buyers spend integer budgets on sector output.

    Returns (spent_cents, units_milli) per buyer. Seller inventory, cash, sales and
    revenue are updated in place. Money moves buyer->seller exactly; the caller
    debits buyer cash by `spent`.
    """
    F, T = w.firms, w.tech
    hc = w.cfg["households"]
    nb = len(budgets)
    left = budgets.astype(np.int64).copy()
    spent = np.zeros(nb, np.int64)
    units = np.zeros(nb, np.int64)
    n_shop = int(hc["n_shop"])
    local_bonus = float(hc["local_bonus"])
    for _ in range(int(hc["shop_rounds"])):
        sellers = np.where(F.alive & (T.sector[F.tech] == sector) & (F.inventory > 0))[0]
        if len(sellers) == 0:
            break
        pmin = F.price[sellers].min()
        active = np.where(left * w.milli // pmin >= 1)[0]
        if len(active) == 0:
            break
        p_idx = np.average(F.price[sellers], weights=F.inventory[sellers].astype(float))
        cand = sellers[rng.integers(0, len(sellers), (len(active), n_shop))]
        util = (-gamma[active, None] * F.price[cand] / p_idx
                + local_bonus * (F.region[cand] == buyer_region[active, None])
                + rng.gumbel(size=cand.shape))
        choice = cand[np.arange(len(active)), np.argmax(util, axis=1)]
        price = F.price[choice]
        desired = np.minimum(left[active] * w.milli // price, F.inventory[choice])
        demand = np.zeros(F.n, np.int64)
        np.add.at(demand, choice, desired)
        inv = F.inventory[choice]
        dem = demand[choice]
        # safe integer rationing without int64 overflow
        fill = np.where(dem <= inv, desired,
                        np.floor(desired.astype(np.float64) * inv / np.maximum(dem, 1)).astype(np.int64))
        fill = np.minimum(fill, desired)
        # guard rare float rounding overshoot on a seller's inventory
        sold = np.zeros(F.n, np.int64)
        np.add.at(sold, choice, fill)
        over = sold > F.inventory
        if over.any():
            for f_ov in np.where(over)[0]:
                excess = int(sold[f_ov] - F.inventory[f_ov])
                buyers_f = np.where(choice == f_ov)[0]
                for bi in buyers_f:
                    if excess <= 0:
                        break
                    take = min(excess, int(fill[bi]))
                    fill[bi] -= take
                    excess -= take
            sold[:] = 0
            np.add.at(sold, choice, fill)
        pay = fill * price // w.milli
        units[active] += fill
        spent[active] += pay
        left[active] -= pay
        rev = np.zeros(F.n, np.int64)
        np.add.at(rev, choice, pay)
        F.inventory -= sold
        F.cash += rev
        F.sales_month += sold
        F.revenue_month += rev
    return spent, units


def firms_buy(w, buyer_ids: np.ndarray, budgets: np.ndarray, sector: int, kind: str) -> np.ndarray:
    """Firms purchase from `sector` (capital or intermediate goods). Returns milli-units bought."""
    F = w.firms
    buyer_ids = np.asarray(buyer_ids, np.int64)
    budgets = np.minimum(np.asarray(budgets, np.int64), F.cash[buyer_ids])
    budgets = np.maximum(budgets, 0)
    if len(buyer_ids) == 0 or budgets.sum() == 0:
        return np.zeros(len(buyer_ids), np.int64)
    gamma = np.full(len(buyer_ids), 8.0)   # firms are price-focused buyers
    spent, units = clear_goods(w, sector, budgets, F.region[buyer_ids], gamma, w.rng["goods"])
    np.subtract.at(F.cash, buyer_ids, spent)
    if kind != "invest":
        F.cost_month[buyer_ids] += spent
    w.flows[f"sold_{kind}"][sector] += int(units.sum())
    return units


# ---------------------------------------------------------------- labour market
def _rank_within(groups: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Rank (0-based) of each element inside its group, ascending by key, ties by index."""
    order = np.lexsort((np.arange(len(groups)), key, groups))
    g_sorted = groups[order]
    starts = np.r_[0, np.flatnonzero(g_sorted[1:] != g_sorted[:-1]) + 1]
    run_start = np.repeat(starts, np.diff(np.r_[starts, len(g_sorted)]))
    rank = np.empty(len(groups), np.int64)
    rank[order] = np.arange(len(groups)) - run_start
    return rank


def fire_excess(w) -> None:
    W, F = w.workers, w.firms
    fc = w.cfg["firm"]
    emp = np.where(W.status == 1)[0]
    F.fired[:] = 0
    if len(emp) == 0:
        return
    hc = np.bincount(W.employer[emp], minlength=F.n)
    excess = np.maximum(0, hc - F.l_plan)
    cap = np.ceil(float(fc["fire_cap"]) * hc).astype(np.int64)
    n_fire = np.where(F.alive, np.minimum(excess, np.maximum(cap, (F.l_plan == 0) * 1)), hc)
    skill = W.skill[emp, W.occ[emp]]
    rank = _rank_within(W.employer[emp], skill)
    fire = emp[rank < n_fire[W.employer[emp]]]
    np.add.at(F.fired, W.employer[fire], 1)
    separate(w, fire, displaced=True)
    F.layoff_rate[:] = np.where(hc > 0, F.fired / np.maximum(hc, 1), 0.0)


def separate(w, idx: np.ndarray, displaced: bool = False) -> None:
    W = w.workers
    if len(idx) == 0:
        return
    if displaced:
        W.pre_disp_wage[idx] = np.maximum(W.wage[idx], 1)
        W.displaced[idx] = True
        # Involuntary displacement destroys firm-specific human capital (Topel 1991; JLS 1993)
        loss = float(w.cfg["labor"].get("disp_skill_loss", 0.0))
        if loss > 0.0:
            occ_i = W.occ[idx]
            W.skill[idx, occ_i] = np.maximum(0.15, W.skill[idx, occ_i] * (1.0 - loss))
    W.status[idx] = 0
    W.employer[idx] = -1
    W.unemp_dur[idx] = 0
    W.hired_via_ref[idx] = False


def task_transfer_rate(w, k_from: np.ndarray, k_to: np.ndarray) -> np.ndarray:
    """Gathmann & Schönberg (2010, JOLE) within-sector task-specific human-capital transferability.

    Skills transfer partially between technologies in the same sector, decaying smoothly with
    task replacement (`theta`) and required formal training time (`train_months`).
    Zero transfer across distinct sectors; zero special cases.
    """
    T = w.tech
    tau_train = float(w.cfg["labor"].get("skill_transfer_tau", 0.0))
    if tau_train <= 0.0:
        return np.zeros(np.broadcast_shapes(np.shape(k_from), np.shape(k_to)), dtype=np.float64)
    same_sec = T.sector[k_from] == T.sector[k_to]
    dist_decay = np.exp(-T.train_months[k_to].astype(np.float64) / tau_train)
    return np.where(same_sec, np.clip((1.0 - T.theta[k_to]) * dist_decay, 0.0, 1.0), 0.0)


def eligible(w, workers_idx: np.ndarray, occ: np.ndarray) -> np.ndarray:
    W, T = w.workers, w.tech
    h_min = float(w.cfg["labor"]["h_min"])
    tau = task_transfer_rate(w, W.occ[workers_idx], occ)
    trans_sk = tau * W.skill[workers_idx, W.occ[workers_idx]] + (1.0 - tau) * T.entry_skill[occ]
    return (W.skill[workers_idx, occ] >= h_min) | (T.entry_skill[occ] >= h_min) | (trans_sk >= h_min)


def labor_market(w, p_ojs: np.ndarray) -> None:
    W, F, T = w.workers, w.firms, w.tech
    lc, bc = w.cfg["labor"], w.cfg["behavior"]
    rng = w.rng["labor"]
    beh = bool(bc.get("enabled", True))
    emp = W.status == 1
    hc = np.bincount(W.employer[emp], minlength=F.n)
    F.vacancies[:] = np.where(F.alive, np.maximum(0, F.l_plan - hc), 0)
    V = F.vacancies.copy()
    F.rejected[:] = 0

    # Track unemployed pools by duration at start of matching (for duration-dependence metric)
    u_short_mask = (W.status == 0) & (W.unemp_dur <= 3)
    u_long_mask = (W.status == 0) & (W.unemp_dur >= 6)
    w.flows["pool_short_u"] = int(u_short_mask.sum())
    w.flows["pool_long_u"] = int(u_long_mask.sum())

    ojs = emp & (rng.random(W.n) < p_ojs)
    # Discouraged long-term unemployed occasionally sit out search intensity
    disc_drag = float(lc.get("discourage_search_drag", 0.35)) if beh else 0.0
    active_u = (W.status == 0) & (rng.random(W.n) >= disc_drag * W.discouraged)
    seekers = np.where(active_u | ojs)[0]
    matched = np.zeros(W.n, bool)

    shortage_f = F.unfilled > 0
    h_min = float(lc["h_min"])
    upskill_bar = float(lc.get("upskill_attention_bar", 0.72))
    n_cand = int(lc["n_cand"])
    n_ref = min(n_cand, int(lc.get("n_referral_cand", 2))) if beh else 0
    p_ref = float(lc.get("p_referral", 0.22)) if beh else 0.0
    ref_bonus = float(lc.get("referral_bonus", 0.08))
    p_interview = float(lc.get("p_interview", 1.0))
    scar_rate = float(lc.get("duration_scar", 0.035)) if beh else 0.0
    mob_base = float(lc["mobility"])
    dep_mob_drag = float(lc.get("dep_mobility_drag", 0.38))
    anx_mob_push = float(lc.get("anx_mobility_push", 0.45)) if beh else 0.0

    # Youth & adaptability contribute alongside attention for on-the-job upskilling
    upskill_score = (0.55 * W.attention
                     + 0.30 * W.adaptability
                     + 0.15 * np.clip((55.0 - W.age) / 35.0, 0.0, 1.0))

    hires_ref = 0
    hires_short_u = 0
    hires_long_u = 0
    for _ in range(int(lc["n_rounds"])):
        open_f = np.where(V > 0)[0]
        S = seekers[~matched[seekers]]
        if len(open_f) == 0 or len(S) == 0:
            break
        p = V[open_f] / V[open_f].sum()
        cand = open_f[rng.choice(len(open_f), size=(len(S), n_cand), p=p)]
        is_ref = np.zeros_like(cand, dtype=bool)
        if n_ref > 0 and p_ref > 0.0:
            fr = W.friends[S]
            fr_emp = W.status[fr] == 1
            fr_firm = np.where(fr_emp, W.employer[fr], -1)
            fr_valid = (
                fr_emp
                & (V[np.maximum(fr_firm, 0)] > 0)
                & (fr_firm != W.employer[S][:, None])
                & (rng.random(fr.shape) < p_ref)
            )
            r_sc = np.where(fr_valid, rng.random(fr.shape) + 1.0, -1.0)
            cols = np.argsort(-r_sc, axis=1)[:, :n_ref]
            rv = np.take_along_axis(fr_valid, cols, axis=1)
            rf = np.take_along_axis(fr_firm, cols, axis=1)
            cand[:, :n_ref] = np.where(rv, rf, cand[:, :n_ref])
            is_ref[:, :n_ref] = rv

        occ = F.tech[cand]
        ok = eligible(w, np.repeat(S, cand.shape[1]), occ.ravel()).reshape(cand.shape)
        ojt = (~ok) & shortage_f[cand] & (upskill_score[S][:, None] >= upskill_bar)
        ok |= ojt
        wage = F.wage_offer[cand]
        is_emp = W.status[S] == 1
        base_floor = np.where(is_emp, W.wage[S] * (1.0 + float(lc["ojs_premium"])), W.res_wage[S])
        # Older / tenured employed workers require an extra wage premium to switch occupations voluntarily
        diff_occ = occ != W.occ[S][:, None]
        age_sw_prem = float(lc.get("age_switch_premium", 0.16)) * np.clip((W.age[S] - 28.0) / 34.0, 0.0, 1.0)
        floor = np.where(is_emp[:, None] & diff_occ, base_floor[:, None] * (1.0 + age_sw_prem[:, None]), base_floor[:, None])
        ok &= wage >= floor
        ok &= cand != W.employer[S][:, None]
        same = F.region[cand] == W.region[S][:, None]
        age_mob = np.clip(1.60 - 0.024 * (W.age[S] - 20.0), 0.35, 1.60)
        mob_i = np.clip(
            mob_base * age_mob / (1.0 + dep_mob_drag * W.dependents[S]) * (1.0 + anx_mob_push * W.anxiety[S]),
            0.02, 0.90,
        )
        ok &= same | (rng.random(cand.shape) < mob_i[:, None])
        # Workers slightly value referred firms (trusted information about workplace)
        pref_wage = wage.astype(np.float64) * np.where(is_ref, 1.0 + 0.04, 1.0)
        score = np.where(ok, pref_wage, -1.0)
        best = np.argmax(score, axis=1)
        has = score[np.arange(len(S)), best] >= 0
        app_w = S[has]
        app_f = cand[np.arange(len(S)), best][has]
        app_ref = is_ref[np.arange(len(S)), best][has]
        if len(app_w) == 0:
            continue
        tau_app = task_transfer_rate(w, W.occ[app_w], F.tech[app_f])
        trans_app = tau_app * W.skill[app_w, W.occ[app_w]] + (1.0 - tau_app) * T.entry_skill[F.tech[app_f]]
        base_sk = np.maximum(np.maximum(W.skill[app_w, F.tech[app_f]], T.entry_skill[F.tech[app_f]]), trans_app)
        # Bounded duration scarring (Kroft et al. 2013 QJE: callback drops in first 6-8m, then plateaus ~45%)
        scar_floor = float(lc.get("duration_scar_floor", 0.42))
        scar_mult = np.where(
            W.status[app_w] == 0,
            np.maximum(scar_floor, 1.0 / (1.0 + scar_rate * W.unemp_dur[app_w])),
            1.0,
        )
        scr_noise = float(lc.get("screen_noise", 0.0))
        eff_sk = base_sk * scar_mult + np.where(app_ref, ref_bonus, 0.0)
        if scr_noise > 0.0:
            eff_sk = eff_sk + rng.normal(0.0, scr_noise, len(app_w))
        rank = _rank_within(app_f, -eff_sk)
        acc = rank < V[app_f]
        if p_interview < 1.0:
            # Mortensen-Pissarides matching/screening latency; referrals & short spells screen faster
            p_pass = np.clip(p_interview * np.sqrt(scar_mult) * np.where(app_ref, 1.20, 1.0), 0.08, 0.98)
            acc &= rng.random(len(app_w)) < p_pass
        rej = ~acc
        np.add.at(F.rejected, app_f[rej], 1)
        hire_w, hire_f, hire_r = app_w[acc], app_f[acc], app_ref[acc]
        np.subtract.at(V, hire_f, 1)
        matched[hire_w] = True
        hires_ref += int(hire_r.sum())
        was_u = W.status[hire_w] == 0
        hires_short_u += int((was_u & (W.unemp_dur[hire_w] <= 3)).sum())
        hires_long_u += int((was_u & (W.unemp_dur[hire_w] >= 6)).sum())

        # Record displaced-worker reemployment starting wage ratio (Jacobson-LaLonde-Sullivan scarring)
        new_occ = F.tech[hire_f]
        reemp_disp = was_u & W.displaced[hire_w] & (W.pre_disp_wage[hire_w] > 0)
        if reemp_disp.any():
            dw = hire_w[reemp_disp]
            df = hire_f[reemp_disp]
            docc = new_occ[reemp_disp]
            sk_start = np.maximum(W.skill[dw, docc], np.maximum(T.entry_skill[docc], h_min))
            w_el = float(lc.get("wage_skill_elast", 0.0))
            if w_el > 0.0:
                start_w = F.wage_offer[df].astype(np.float64) * np.clip(np.power(sk_start / 0.85, w_el), 0.60, 1.35)
            else:
                start_w = F.wage_offer[df].astype(np.float64)
            ratios = np.clip(start_w / W.pre_disp_wage[dw], 0.1, 3.0)
            w.flows["disp_reemp_count"] += int(len(dw))
            w.flows["disp_wage_ratio_sum"] += float(ratios.sum())
            W.displaced[dw] = False

        first_job = W.tenure[hire_w] < 0.0
        switched = (new_occ != W.occ[hire_w]) & (~first_job)
        if switched.any():
            sw_w = hire_w[switched]
            w.flows["switches_young"] += int((W.age[sw_w] < 35.0).sum())
            w.flows["switches_old"] += int((W.age[sw_w] >= 45.0).sum())
            w.flows["switches_low_ten"] += int((W.tenure[sw_w] < 36.0).sum())
            w.flows["switches_high_ten"] += int((W.tenure[sw_w] >= 96.0).sum())
            W.tenure[sw_w] = 0.0
        if first_job.any():
            W.tenure[hire_w[first_job]] = 0.0
        tau_hire = task_transfer_rate(w, W.occ[hire_w], new_occ)
        trans_hire = tau_hire * W.skill[hire_w, W.occ[hire_w]] + (1.0 - tau_hire) * T.entry_skill[new_occ]
        W.switches[hire_w] += switched.astype(np.int64)
        W.skill[hire_w, new_occ] = np.maximum(
            W.skill[hire_w, new_occ],
            np.maximum(trans_hire, np.maximum(T.entry_skill[new_occ], h_min)),
        )
        W.status[hire_w] = 1
        W.employer[hire_w] = hire_f
        W.occ[hire_w] = new_occ
        W.unemp_dur[hire_w] = 0
        W.hired_via_ref[hire_w] = hire_r
    F.unfilled[:] = V
    w.flows["hires"] = int(matched.sum())
    w.flows["hires_referral"] = hires_ref
    w.flows["hires_short_u"] = hires_short_u
    w.flows["hires_long_u"] = hires_long_u
