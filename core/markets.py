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
    separate(w, fire)
    F.layoff_rate[:] = np.where(hc > 0, F.fired / np.maximum(hc, 1), 0.0)


def separate(w, idx: np.ndarray) -> None:
    W = w.workers
    W.status[idx] = 0
    W.employer[idx] = -1
    W.unemp_dur[idx] = 0


def eligible(w, workers_idx: np.ndarray, occ: np.ndarray) -> np.ndarray:
    W, T = w.workers, w.tech
    h_min = float(w.cfg["labor"]["h_min"])
    return (W.skill[workers_idx, occ] >= h_min) | (T.entry_skill[occ] >= h_min)


def labor_market(w, p_ojs: np.ndarray) -> None:
    W, F, T = w.workers, w.firms, w.tech
    lc = w.cfg["labor"]
    rng = w.rng["labor"]
    emp = W.status == 1
    hc = np.bincount(W.employer[emp], minlength=F.n)
    F.vacancies[:] = np.where(F.alive, np.maximum(0, F.l_plan - hc), 0)
    V = F.vacancies.copy()
    F.rejected[:] = 0
    ojs = emp & (rng.random(W.n) < p_ojs)
    seekers = np.where((W.status == 0) | ojs)[0]
    matched = np.zeros(W.n, bool)
    # Firms facing persistent hiring shortages (prior unfilled vacancies) offer on-the-job training
    shortage_f = F.unfilled > 0
    h_min = float(lc["h_min"])
    upskill_bar = float(lc.get("upskill_attention_bar", 0.78))
    for _ in range(int(lc["n_rounds"])):
        open_f = np.where(V > 0)[0]
        S = seekers[~matched[seekers]]
        if len(open_f) == 0 or len(S) == 0:
            break
        p = V[open_f] / V[open_f].sum()
        cand = open_f[rng.choice(len(open_f), size=(len(S), int(lc["n_cand"])), p=p)]
        occ = F.tech[cand]
        ok = eligible(w, np.repeat(S, cand.shape[1]), occ.ravel()).reshape(cand.shape)
        # Allow on-the-job training hire when firm has unfilled shortage and worker has high learning attention
        ojt = (~ok) & shortage_f[cand] & (W.attention[S][:, None] >= upskill_bar)
        ok |= ojt
        wage = F.wage_offer[cand]
        is_emp = W.status[S] == 1
        floor = np.where(is_emp, W.wage[S] * (1 + float(lc["ojs_premium"])), W.res_wage[S])
        ok &= wage >= floor[:, None]
        ok &= cand != W.employer[S][:, None]
        same = F.region[cand] == W.region[S][:, None]
        ok &= same | (rng.random(cand.shape) < float(lc["mobility"]))
        score = np.where(ok, wage, -1)
        best = np.argmax(score, axis=1)
        has = score[np.arange(len(S)), best] >= 0
        app_w = S[has]
        app_f = cand[np.arange(len(S)), best][has]
        if len(app_w) == 0:
            continue
        sk = np.maximum(W.skill[app_w, F.tech[app_f]], T.entry_skill[F.tech[app_f]])
        rank = _rank_within(app_f, -sk)
        acc = rank < V[app_f]
        rej = ~acc
        np.add.at(F.rejected, app_f[rej], 1)
        hire_w, hire_f = app_w[acc], app_f[acc]
        np.subtract.at(V, hire_f, 1)
        matched[hire_w] = True
        new_occ = F.tech[hire_f]
        W.switches[hire_w] += (new_occ != W.occ[hire_w]).astype(np.int64)
        W.skill[hire_w, new_occ] = np.maximum(W.skill[hire_w, new_occ], np.maximum(T.entry_skill[new_occ], h_min))
        W.status[hire_w] = 1
        W.employer[hire_w] = hire_f
        W.occ[hire_w] = new_occ
        W.unemp_dur[hire_w] = 0
    F.unfilled[:] = V
    w.flows["hires"] = int(matched.sum())
