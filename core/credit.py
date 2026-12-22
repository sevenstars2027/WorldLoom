"""Bank credit: endogenous money (loans create deposits, repayments destroy them)."""
from __future__ import annotations

import numpy as np


def effective_ltv(w) -> float:
    bc = w.cfg["bank"]
    if bc.get("ltv_unconstrained"):
        return 1e9
    return float(bc["ltv"]) * max(0.2, 1.0 - float(bc["tighten"]) * w.bank.default_ewma)


def collateral_value(w, firm_ids: np.ndarray, extra_capital: np.ndarray | None = None) -> np.ndarray:
    F, T = w.firms, w.tech
    cap = F.capital[firm_ids].astype(float)
    if extra_capital is not None:
        cap = cap + extra_capital
    p_cap = w.price_index[w.cap_sector]
    inv_val = F.inventory[firm_ids] * w.price_index[T.sector[F.tech[firm_ids]]]
    return (cap * p_cap + inv_val) / w.milli


def loan_room(w, firm_ids: np.ndarray, extra_capital: np.ndarray | None = None) -> np.ndarray:
    room = effective_ltv(w) * collateral_value(w, firm_ids, extra_capital) - w.firms.debt[firm_ids]
    return np.maximum(0, np.floor(room)).astype(np.int64)


def bank_capacity(w) -> int:
    b = w.bank
    if b.equity <= 0:
        return 0
    if w.cfg["bank"].get("ltv_unconstrained"):
        return 10 ** 15
    return max(0, int(b.equity / float(w.cfg["bank"]["car_min"])) - b.loans)


def grant_loans(w, firm_ids: np.ndarray, amounts: np.ndarray, extra_capital: np.ndarray | None = None) -> np.ndarray:
    """Grant loans up to collateral room and bank capacity, in ascending firm-id order."""
    firm_ids = np.asarray(firm_ids, np.int64)
    amounts = np.maximum(0, np.asarray(amounts, np.int64))
    if len(firm_ids) == 0:
        return np.zeros(0, np.int64)
    want = np.minimum(amounts, loan_room(w, firm_ids, extra_capital))
    order = np.argsort(firm_ids, kind="stable")
    cum = np.cumsum(want[order])
    cap = bank_capacity(w)
    allowed = np.clip(cap - (cum - want[order]), 0, None)
    granted_sorted = np.minimum(want[order], allowed)
    granted = np.zeros_like(want)
    granted[order] = granted_sorted
    F = w.firms
    np.add.at(F.cash, firm_ids, granted)
    np.add.at(F.debt, firm_ids, granted)
    w.bank.loans += int(granted.sum())
    w.flows["new_loans"] = w.flows.get("new_loans", 0) + int(granted.sum())
    return granted
