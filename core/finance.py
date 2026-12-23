"""Payments, bank, dividends, depreciation, bankruptcy and entry."""
from __future__ import annotations

import numpy as np

from . import credit, markets
from .firms import firm_skill, occupation_wages, projected_skill, unit_cost, update_price_index


def mean_wage(w) -> float:
    W = w.workers
    emp = W.status == 1
    return float(W.wage[emp].mean()) if emp.any() else float(w.wage0)


def _gov_pay(w, recipients: np.ndarray, amount_each: int, target: np.ndarray) -> np.ndarray:
    """Government pays up to its cash; pro-rata if short. Returns paid per recipient."""
    n = len(recipients)
    paid = np.zeros(n, np.int64)
    if n == 0 or amount_each <= 0 or w.gov.cash <= 0:
        return paid
    total = amount_each * n
    each = amount_each if total <= w.gov.cash else w.gov.cash // n
    paid[:] = each
    target[recipients] += paid
    w.gov.cash -= int(paid.sum())
    return paid


def pay_wages_and_transfers(w, pol: dict) -> None:
    W, F = w.workers, w.firms
    emp = np.where(W.status == 1)[0]
    hc = np.bincount(W.employer[emp], minlength=F.n)
    emp_f = W.employer[emp]
    w_el = float(w.cfg["labor"].get("wage_skill_elast", 0.0))
    if len(emp) > 0 and w_el > 0.0:
        sk_i = np.maximum(W.skill[emp, W.occ[emp]], 0.15)
        raw_f = np.power(sk_i, w_el)
        f_sum = np.bincount(emp_f, weights=raw_f, minlength=F.n)
        f_mean = np.where(hc > 0, f_sum / np.maximum(hc, 1), 1.0)
        w_mult = np.clip(raw_f / np.maximum(f_mean[emp_f], 0.15), 0.60, 1.40)
        full = np.maximum(1, np.floor(F.wage_offer[emp_f] * w_mult).astype(np.int64))
    else:
        full = F.wage_offer[emp_f].astype(np.int64)
    bill = np.zeros(F.n, np.int64)
    if len(emp) > 0:
        np.add.at(bill, emp_f, full)
    short = np.where(F.alive & (bill > F.cash))[0]
    credit.grant_loans(w, short, bill[short] - F.cash[short])
    F.short_pay[:] = F.alive & (bill > F.cash)
    if len(emp) > 0:
        pay = np.where(
            F.short_pay[emp_f],
            np.floor(full.astype(np.float64) * F.cash[emp_f] / np.maximum(bill[emp_f], 1)).astype(np.int64),
            full,
        )
    else:
        pay = full
    paid_f = np.zeros(F.n, np.int64)
    np.add.at(paid_f, emp_f, pay)
    F.cash -= paid_f
    F.cost_month += paid_f
    tax = (pay * float(pol["tax_wage"])).astype(np.int64)
    w.gov.cash += int(tax.sum())
    W.wage[:] = 0
    W.income[:] = 0
    W.wage[emp] = pay
    W.income[emp] = pay - tax
    W.cash[emp] += pay - tax
    mw = mean_wage(w)
    ben = np.where(W.status == 0)[0]
    paid_ben = _gov_pay(w, ben, int(float(pol["benefit_replacement"]) * mw), W.cash)
    W.income[ben] += paid_ben
    tr = np.where(W.status == 2)[0]
    paid_tr = _gov_pay(w, tr, int(float(pol["retrain_stipend"]) * mw), W.cash)
    W.income[tr] += paid_tr
    paid_ubi = _gov_pay(w, np.arange(W.n), int(float(pol["ubi"]) * mw), W.cash)
    W.income += paid_ubi


def bank_and_dividends(w, pol: dict) -> None:
    F, O, b = w.firms, w.owners, w.bank
    bc, fc = w.cfg["bank"], w.cfg["firm"]
    alive = F.alive
    # interest: unpaid part is capitalised
    interest = (F.debt * float(bc["r_loan"])).astype(np.int64)
    paid = np.minimum(interest, np.maximum(F.cash, 0))
    unpaid = interest - paid
    F.cash -= paid
    F.cost_month += paid
    F.debt += unpaid
    b.loans += int(unpaid.sum())
    b.equity += int(interest.sum())
    # amortisation
    repay = np.minimum((F.debt * float(bc["amortization"])).astype(np.int64), np.maximum(F.cash, 0))
    F.cash -= repay
    F.debt -= repay
    b.loans -= int(repay.sum())
    # profit & dividends
    rev = F.revenue_month
    dep_val = (F.capital * float(fc["depreciation"]) * w.price_index[w.cap_sector] / w.milli).astype(np.int64)
    F.profit_month[:] = np.where(alive, rev - F.cost_month - dep_val, 0)
    F.profit_ewma[:] = 0.9 * F.profit_ewma + 0.1 * F.profit_month
    _, hc, _ = firm_skill(w)
    buffer = (F.wage_offer * hc * float(fc["cash_buffer_months"]) * 3).astype(np.int64)
    excess_cash = np.maximum(0, F.cash - buffer)
    pay_div = alive & (excess_cash > 0) & ((F.profit_month > 0) | (F.cash > 2 * buffer))
    div = np.where(pay_div, (excess_cash * float(fc["dividend_rate"])).astype(np.int64), 0)
    F.cash -= div
    tax = (div * float(pol["tax_profit"])).astype(np.int64)
    w.gov.cash += int(tax.sum())
    O.income[:] = div - tax
    O.cash += div - tax
    # bank dividends, equal shares to all owners (retain paid-in capital floor)
    floor_eq = max(b.min_equity, int(float(bc["car_target"]) * b.loans))
    excess = b.equity - floor_eq
    if excess > 0:
        per = int(excess * float(bc["dividend_rate"])) // O.n
        if per > 0:
            O.cash += per
            O.income += per
            b.equity -= per * O.n
    # distress bookkeeping (firms actively in planned org ramp-up get a transitional grace period)
    equity_val = F.cash + credit.collateral_value(w, np.arange(F.n)) - F.debt
    in_ramp = F.ramp_left > 0
    bad = alive & (~in_ramp) & (F.short_pay | (unpaid > 0) | ((F.profit_month < 0) & (equity_val < 0)))
    F.distress[:] = np.where(bad, F.distress + 1, np.maximum(0, F.distress - 1))
    F.loss_streak[:] = np.where(alive & (~in_ramp) & (F.profit_ewma < 0), F.loss_streak + 1, 0)


def depreciate(w) -> None:
    F = w.firms
    dep = (F.capital * float(w.cfg["firm"]["depreciation"])).astype(np.int64)
    F.capital -= dep
    w.flows["depreciated"] += int(dep.sum())


def bankruptcy(w) -> None:
    F, O, W, T, b = w.firms, w.owners, w.workers, w.tech, w.bank
    fc = w.cfg["firm"]
    exit_ = F.alive & ((F.distress >= int(fc["bankrupt_months"])) | (F.loss_streak >= int(fc["loss_exit_months"])))
    ids = np.where(exit_)[0]
    w.flows["exits"] = len(ids)
    if len(ids) == 0:
        b.default_ewma *= 0.95
        return
    emp = np.where((W.status == 1) & np.isin(W.employer, ids))[0]
    markets.separate(w, emp, displaced=True)
    for s in range(w.n_sectors):
        sel = ids[T.sector[F.tech[ids]] == s]
        w.flows["goods_writeoff"][s] += int(F.inventory[sel].sum())
    w.flows["goods_writeoff"][w.int_sector] += int(F.input_stock[ids].sum())
    w.flows["capital_writeoff"] += int(F.capital[ids].sum())
    F.inventory[ids] = 0
    F.input_stock[ids] = 0
    F.capital[ids] = 0
    repay = np.minimum(F.cash[ids], F.debt[ids])
    F.cash[ids] -= repay
    F.debt[ids] -= repay
    b.loans -= int(repay.sum())
    bad = int(F.debt[ids].sum())
    F.debt[ids] = 0
    b.loans -= bad
    b.equity -= bad
    b.bad_debt_month = bad
    O.cash[ids] += F.cash[ids]
    F.cash[ids] = 0
    F.alive[ids] = False
    F.wage_offer[ids] = 0
    F.price[ids] = 0
    F.sales_ewma[ids] = 0
    b.default_ewma = 0.95 * b.default_ewma + 0.05 * (bad / max(1, b.loans + bad))


def entry(w, pol: dict) -> None:
    F, O, T = w.firms, w.owners, w.tech
    fc = w.cfg["firm"]
    rng = w.rng["finance"]
    avail = T.available(w.t)
    p_cap = w.price_index[w.cap_sector]
    mw = mean_wage(w)
    occ_w = occupation_wages(w)
    # sector attractiveness from profit rates of incumbents
    rates = np.zeros(w.n_sectors)
    med_size = np.zeros(w.n_sectors)
    for s in range(w.n_sectors):
        ms = F.alive & (T.sector[F.tech] == s)
        if ms.any():
            cap_val = F.capital[ms] * p_cap / w.milli + 1.0
            rates[s] = float(np.median(F.profit_ewma[ms] / cap_val))
            med_size[s] = float(np.median(F.sales_ewma[ms]))
        else:
            rates[s] = float(fc["entry_profit_ref"])
            med_size[s] = 0.0
    p_sector = np.clip(rates / float(fc["entry_profit_ref"]), 0.0, 1.0)
    cand = np.where(~F.alive & (O.cash >= float(fc["entry_min_months"]) * mw))[0]
    draws = rng.random(len(cand))
    sec_draw = rng.random(len(cand))
    if p_sector.sum() <= 0 or len(cand) == 0:
        w.flows["entries"] = 0
        return
    weights = p_sector / p_sector.sum()
    sec_choice = np.searchsorted(np.cumsum(weights), sec_draw, side="right").clip(0, w.n_sectors - 1)
    go = draws < float(fc["entry_prob"]) * p_sector[sec_choice]
    entrants = cand[go]
    sec_e = sec_choice[go]
    h_proj = projected_skill(w)
    ids, budgets, extra = [], [], []
    for o, s in zip(entrants, sec_e):
        options = [k for k in range(T.n) if T.sector[k] == s and avail[k] and F.aware[o, k]]
        if not options:
            continue
        costs = [unit_cost(w, np.array([k]), np.array([occ_w[k]]), np.array([h_proj[k]]), np.array([o]))[0] for k in options]
        k = options[int(np.argmin(costs))]
        size = max(med_size[s] * 0.5, w.milli * 2.0)
        budget = int(p_cap * T.kappa[k] * size * (1 + float(fc["inv_target"])) / w.milli)
        equity_in = min(int(O.cash[o] * 0.5), budget * 2)
        O.cash[o] -= equity_in
        F.cash[o] = equity_in
        F.alive[o] = True
        F.tech[o] = k
        F.debt[o] = 0
        F.capital[o] = 0
        F.inventory[o] = 0
        F.input_stock[o] = 0
        F.markup[o] = float(w.cfg["initial"]["markup"])
        F.wage_offer[o] = int(occ_w[k])
        F.sales_ewma[o] = size
        F.ramp_left[o] = 0
        F.distress[o] = 0
        F.loss_streak[o] = 0
        F.profit_ewma[o] = 0.0
        F.outlook[o] = 0.6
        ids.append(o)
        budgets.append(budget)
        extra.append(T.kappa[k] * size)
    w.flows["entries"] = len(ids)
    if ids:
        from .firms import _finance_and_buy
        ids_a = np.array(ids, np.int64)
        tx = np.array([float(pol.get("investment_tax", {}).get(T.key[k], 0.0)) for k in F.tech[ids_a]])
        units = _finance_and_buy(w, ids_a, np.array(budgets, np.int64), tx, np.array(extra))
        np.add.at(T.cum_install, F.tech[ids_a], units / np.maximum(T.kappa[F.tech[ids_a]], 1e-12))
        _, hc, hbar = firm_skill(w)
        c = unit_cost(w, F.tech[ids_a], F.wage_offer[ids_a].astype(float), hbar[ids_a], ids_a)
        F.price[ids_a] = np.maximum(1, np.round((1 + F.markup[ids_a]) * c)).astype(np.int64)
        update_price_index(w)
