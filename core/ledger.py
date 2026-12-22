"""Exact integer conservation checks (money, loans, goods, capital, labour)."""
from __future__ import annotations

import numpy as np

from .world import snapshot_stocks, total_cash


class ConservationError(RuntimeError):
    def __init__(self, month: int, residuals: dict):
        self.month = month
        self.residuals = residuals
        super().__init__(f"Conservation violated at month {month}: {residuals}")


def check(w) -> dict[str, int]:
    W, O, F, T = w.workers, w.owners, w.firms, w.tech
    cur = snapshot_stocks(w)
    prev = w.prev
    fl = w.flows

    res_money = (total_cash(w) + w.bank.equity - w.bank.loans) - w.bank.base_money
    res_loans = w.bank.loans - int(F.debt.sum())

    res_goods = []
    for s in range(w.n_sectors):
        in_used = fl["input_used"] if s == w.int_sector else 0
        delta = int(cur["inventory"][s] - prev["inventory"][s])
        expected = int(fl["produced"][s] - fl["consumed"][s] - fl["sold_invest"][s]
                       - in_used - fl["goods_writeoff"][s])
        res_goods.append(delta - expected)
    res_goods_max = int(max(abs(x) for x in res_goods))

    res_cap_flow = int(fl["invested"] - fl["sold_invest"][w.cap_sector])
    res_capital = int((cur["capital"] - prev["capital"])
                      - (fl["invested"] - fl["depreciated"] - fl["capital_writeoff"]))
    res_capital_tot = abs(res_capital) + abs(res_cap_flow)

    emp = W.status == 1
    unemp = W.status == 0
    train = W.status == 2
    bad_labor = 0
    if int(emp.sum() + unemp.sum() + train.sum()) != W.n:
        bad_labor += 1
    if not np.array_equal(emp, W.employer >= 0):
        bad_labor += 1
    if emp.any():
        if not F.alive[W.employer[emp]].all():
            bad_labor += 1
        if not np.array_equal(W.occ[emp], F.tech[W.employer[emp]]):
            bad_labor += 1
    if train.any():
        if not (W.train_left[train] > 0).all():
            bad_labor += 1
        if not ((W.train_target[train] >= 0) & (W.train_target[train] < T.n)).all():
            bad_labor += 1

    neg = 0
    for arr in (W.cash, O.cash, F.cash, F.debt, F.inventory, F.input_stock, F.capital):
        if (arr < 0).any():
            neg += 1
    if w.gov.cash < 0:
        neg += 1
    dead = ~F.alive
    if dead.any():
        for arr in (F.cash, F.debt, F.inventory, F.input_stock, F.capital):
            if (arr[dead] != 0).any():
                neg += 1

    res = {
        "res_money": int(res_money),
        "res_loans": int(res_loans),
        "res_goods_max": res_goods_max,
        "res_capital": int(res_capital_tot),
        "res_labor": int(bad_labor + neg),
    }
    if w.cfg["run"].get("check_ledger", True) and any(v != 0 for v in res.values()):
        res["res_goods_by_sector"] = res_goods
        res["res_cap_flow"] = res_cap_flow
        res["neg_or_dead"] = neg
        res["bad_labor"] = bad_labor
        raise ConservationError(w.t, res)
    return res
